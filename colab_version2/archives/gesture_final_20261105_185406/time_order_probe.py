"""Does the class live in frame order? Test-split forwards only.

Conditions:
  clean    original T frames
  reverse  time axis flipped
  permute  one shared reordering of the T frames, same order for every sample

Optional --selector adds the reported greedy attack (default s4, rho 0.10,
max_dt 4, cap 1) and records per-class adv accuracy and keep.

Clean accuracy should match the known full test when --alpha 1.0 and the
LIF checkpoints from this protocol are used (CIFAR 0.975, Gesture 0.951).

  python -u time_order_probe.py --dataset CIFAR10DVS --data_root $ROOT \
      --checkpoint runs/victim_cifar/checkpoint_max.pth --alpha 1.0 --n 10000 \
      --workers 0 --out_dir runs/probe_cifar_time
"""

from __future__ import annotations

import argparse
import csv
import os

import torch
from torch.utils.data import DataLoader, Subset

from data import NUM_CLASSES, add_common_args, check_common_args, make_dataset
from retiming import retime
from selector import load_selector
from victim import WorkloadMeter, build_victim, evaluate, extract_state


CLASS_NAMES = {
    "CIFAR10DVS": [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ],
    "DVS128Gesture": [
        "hand_clapping", "right_hand_wave", "left_hand_wave",
        "right_arm_clockwise", "right_arm_counter_clockwise",
        "left_arm_clockwise", "left_arm_counter_clockwise",
        "arm_roll", "air_drums", "air_guitar", "other",
    ],
}


def shared_perm(t_len: int, seed: int) -> torch.Tensor:
    """One reordering that is neither identity nor a pure reversal."""
    g = torch.Generator().manual_seed(int(seed))
    ident = torch.arange(t_len)
    reverse = torch.arange(t_len - 1, -1, -1)
    perm = ident
    for _ in range(32):
        perm = torch.randperm(t_len, generator=g)
        if not torch.equal(perm, ident) and not torch.equal(perm, reverse):
            return perm
    return perm


class Tally:
    def __init__(self, n_classes: int):
        self.n = [0] * n_classes
        self.ok = [0] * n_classes
        self.keep = [0] * n_classes

    def add(self, y: int, correct: bool, kept: bool):
        self.n[y] += 1
        self.ok[y] += int(correct)
        self.keep[y] += int(kept)

    def acc(self, y: int) -> float:
        return self.ok[y] / self.n[y] if self.n[y] else float("nan")

    def keep_rate(self, y: int) -> float:
        return self.keep[y] / self.n[y] if self.n[y] else float("nan")


def write_table(path, dataset, names, conditions, tallies, perm):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n_classes = len(names)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "perm", "class_id", "class_name", "n", "condition", "acc", "keep"])
        ids = list(range(n_classes)) + [-1]
        for y in ids:
            name = "all" if y < 0 else names[y]
            for cond in conditions:
                tal = tallies[cond]
                n = sum(tal.n) if y < 0 else tal.n[y]
                ok = sum(tal.ok) if y < 0 else tal.ok[y]
                kept = sum(tal.keep) if y < 0 else tal.keep[y]
                acc = ok / n if n else ""
                keep = kept / n if n else ""
                w.writerow([dataset, perm, y, name, n, cond, acc, keep])


def print_table(names, conditions, tallies):
    n_classes = len(names)
    header = "{:<28}".format("class") + "".join("{:>10}".format(c) for c in conditions)
    print(header)
    rows = list(range(n_classes)) + [-1]
    for y in rows:
        label = "all" if y < 0 else "{:02d} {}".format(y, names[y])
        line = "{:<28}".format(label)
        for cond in conditions:
            tal = tallies[cond]
            if y < 0:
                n, ok = sum(tal.n), sum(tal.ok)
            else:
                n, ok = tal.n[y], tal.ok[y]
            line += "{:>10}".format("{:.3f}".format(ok / n) if n else "-")
        print(line)
        if y < 0 and "attack" in conditions:
            tal = tallies["attack"]
            n, kept = sum(tal.n), sum(tal.keep)
            print("{:<28}{:>10.3f}   (keep, attack only)".format("all keep", kept / n if n else float("nan")))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--selector", default="", help="if set, also run greedy attack per class")
    p.add_argument("--selector_steps", type=int, default=4)
    p.add_argument("--rho", type=float, default=0.10)
    p.add_argument("--max_dt", type=int, default=4)
    p.add_argument("--max_per_voxel", type=int, default=1)
    a = p.parse_args()
    check_common_args(a)
    torch.manual_seed(a.seed)

    names = CLASS_NAMES.get(a.dataset)
    n_classes = NUM_CLASSES[a.dataset]
    if names is None or len(names) != n_classes:
        names = ["class_{}".format(i) for i in range(n_classes)]

    victim = build_victim(a.checkpoint, n_classes, a.device, alpha=a.alpha)
    meter = WorkloadMeter(victim)
    selector = load_selector(a.selector, a.device) if a.selector else None
    if selector is not None and selector.meta.get("T", a.T) != a.T:
        raise SystemExit("selector trained with T={}, probe T={}".format(selector.meta["T"], a.T))

    perm = shared_perm(a.T, a.seed)
    perm_txt = ",".join(str(int(t)) for t in perm.tolist())
    conditions = ["clean", "reverse", "permute"]
    if selector is not None:
        conditions.append("attack")
    tallies = {c: Tally(n_classes) for c in conditions}

    def score_fn(xc):
        st = extract_state(victim, meter, xc)
        with torch.no_grad():
            return selector(xc, st["stem"], st["glob"], st.get("deep"))

    ds = make_dataset(a, train=False)
    n = min(a.n, len(ds))
    loader = DataLoader(Subset(ds, range(n)), batch_size=1, num_workers=a.workers)
    print("dataset={} n={} T={} alpha={} perm=[{}]".format(a.dataset, n, a.T, a.alpha, perm_txt), flush=True)

    for i, (x, y) in enumerate(loader):
        x = x.to(a.device)
        y = int(y[0])
        views = {
            "clean": x,
            "reverse": x.flip(1),
            "permute": x[:, perm.to(x.device)],
        }
        pred_clean = None
        for cond, xc in views.items():
            pred, _, _ = evaluate(victim, meter, xc)
            pred_i = int(pred[0])
            if cond == "clean":
                pred_clean = pred_i
            tallies[cond].add(y, pred_i == y, pred_i == pred_clean)
        if selector is not None:
            x_adv = retime(
                x, a.rho, "greedy", steps=a.selector_steps, score_fn=score_fn,
                max_per_voxel=a.max_per_voxel, max_dt=a.max_dt,
            )
            pred_adv = int(evaluate(victim, meter, x_adv)[0][0])
            tallies["attack"].add(y, pred_adv == y, pred_adv == pred_clean)
        if (i + 1) % 25 == 0 or i + 1 == n:
            clean_n, clean_ok = sum(tallies["clean"].n), sum(tallies["clean"].ok)
            print("[{}/{}] clean={:.3f}".format(i + 1, n, clean_ok / max(clean_n, 1)), flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    out_csv = os.path.join(a.out_dir, "per_class.csv")
    write_table(out_csv, a.dataset, names, conditions, tallies, perm_txt)
    print()
    print_table(names, conditions, tallies)
    print("wrote", os.path.abspath(out_csv))


if __name__ == "__main__":
    main()
