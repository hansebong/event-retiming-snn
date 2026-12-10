"""Adaptive relocation smoke on Spike-Retiming LIF ResNet18 (CIFAR10-DVS, T=10).

20 correctly classified test samples, rho=0.05, Adaptive-10 (+ Random).
Upload this file AND lif_resnet18.py to the Drive spikeAttack folder.

  !python run_lif_resnet18_adaptive_smoke.py \
      --checkpoint /content/drive/MyDrive/spikeattack/spikeattack/spikeattack/resnet18/ResNet18_CIFAR10DVS.pth \
      --data_root "$DATA_ROOT" \
      --n 20 --reloc_ratio 0.05 --steps 10
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from attack_plif_temporal_sparse_cifar10dvs import (  # noqa: E402
    assert_adaptive_move_constraints,
    enforce_exact_k_relocations,
)
from eval_lif_resnet18_cifar10dvs import (  # noqa: E402
    DatasetSplitter,
    DatasetWrapper,
    DVStransform,
    _resolve_cifar10dvs_dir,
)
from train_lif_resnet18_dvs128gesture import _resolve_gesture_dir  # noqa: E402
from lif_resnet18 import ResNet18, load_resnet18_state  # noqa: E402
from lif_vggsnn import VGGSNN, load_vggsnn_state  # noqa: E402
from neuspike_objective import SpikeHookTracker, find_spiking_modules  # noqa: E402
from spikingjelly.activation_based import neuron as sj_neuron  # noqa: E402
from spikingjelly.activation_based import surrogate as sj_surrogate  # noqa: E402


def prepare_lif_for_attack(net: nn.Module) -> int:
    """Keep BN in eval; put LIF in train so fire uses surrogate (has grad_fn).

    SJ LIF eval() uses a jit hard threshold: spike = (v >= v_th).to(v), no backward.
    """
    n = 0
    for m in net.modules():
        if isinstance(m, sj_neuron.LIFNode) or m.__class__.__name__ == "LIFNode":
            m.surrogate_function = sj_surrogate.ATan()
            m.train()
            n += 1
    return n


class BTCHWVictim(nn.Module):
    """ResNet18 wants [T,B,C,H,W]; attack tensors stay [B,T,C,H,W]."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x_btchw: torch.Tensor) -> torch.Tensor:
        return self.net(x_btchw.transpose(0, 1)).mean(0)


def parse_args():
    p = argparse.ArgumentParser(description="LIF ResNet18 Adaptive relocation smoke")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument(
        "--dataset",
        choices=["CIFAR10DVS", "DVS128Gesture"],
        default="CIFAR10DVS",
    )
    p.add_argument(
        "--arch",
        choices=["resnet18", "vggsnn"],
        default="resnet18",
        help="resnet18=CIFAR official LIF; vggsnn=official Gesture LIF",
    )
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--n", type=int, default=20, help="Correctly classified test samples")
    p.add_argument("--reloc_ratio", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--epsilon", type=float, default=1.5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="")
    p.add_argument("--out_csv", default="results_lif_resnet18_adaptive_smoke.csv")
    p.add_argument("--no_random", action="store_true")
    return p.parse_args()


def make_test_loader(dataset: str, data_root: str, T: int, batch_size: int, workers: int):
    tfm = DVStransform(transform=transforms.Resize(size=(128, 128), antialias=True))
    if dataset == "DVS128Gesture":
        from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

        dataset_dir = _resolve_gesture_dir(data_root)
        raw = DVS128Gesture(
            dataset_dir, train=False, data_type="frame", frames_number=T, split_by="number"
        )
        test_set = DatasetWrapper(raw, tfm)
    else:
        from spikingjelly.datasets.cifar10_dvs import CIFAR10DVS

        dataset_dir = _resolve_cifar10dvs_dir(data_root)
        raw = CIFAR10DVS(dataset_dir, data_type="frame", frames_number=T, split_by="number")
        test_set = DatasetWrapper(DatasetSplitter(raw, 0.1, train=False), tfm)
    return DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=False,
    ), dataset_dir


def per_sample_spikes(tracker: SpikeHookTracker, batch: int, T: int, device) -> torch.Tensor:
    out = torch.zeros(batch, device=device)
    for spikes_t in tracker.layer_timestep_spikes.values():
        for spk in spikes_t:
            if spk.dim() >= 2 and spk.shape[0] == T and spk.shape[1] == batch:
                out = out + spk.reshape(T, batch, -1).sum(dim=(0, 2))
            elif spk.shape[0] == batch:
                out = out + spk.reshape(batch, -1).sum(dim=1)
            else:
                raise RuntimeError(
                    "unexpected hook shape {} (B={}, T={})".format(tuple(spk.shape), batch, T)
                )
    return out


def forward_logits_spikes(victim, x, tracker, T: int):
    tracker.start()
    try:
        logits = victim(x)
        spikes = per_sample_spikes(tracker, x.shape[0], T, x.device)
        score = tracker.total_spike_sum()
    finally:
        tracker.stop()
    return logits, spikes, score


@torch.no_grad()
def eval_spikes(victim, x, y, tracker, T: int):
    logits, spikes, _ = forward_logits_spikes(victim, x, tracker, T)
    pred = logits.argmax(1)
    return pred.eq(y), spikes


def relocate(
    victim,
    tracker,
    x0: torch.Tensor,
    dest_policy: str,
    reloc_ratio: float,
    steps: int,
    epsilon: float,
    T: int,
    selector=None,
    selector_enforce: str = "state_aware",
):
    bsz = int(x0.shape[0])
    thr = 1e-8
    active = (x0 > thr).reshape(bsz, -1).sum(dim=1)
    target_ks = [max(1, int(round(reloc_ratio * float(active[i].item())))) for i in range(bsz)]
    per_round = max(1, int(math.ceil(float(max(target_ks)) / max(int(steps), 1))))
    dest_t = torch.ones(T, device=x0.device, dtype=torch.bool)
    x_cur = x0.clone()
    total_reloc = [0] * bsz

    for _ in range(max(int(steps), 1)):
        remaining = [max(0, target_ks[i] - total_reloc[i]) for i in range(bsz)]
        if all(r <= 0 for r in remaining):
            break
        if dest_policy == "random":
            grad = torch.zeros_like(x_cur)
        elif dest_policy == "selector":
            if selector is None:
                raise ValueError("dest_policy=selector requires selector")
            from lif_dest_features import extract_lif_selector_features

            with torch.no_grad():
                feat = extract_lif_selector_features(victim.net, x_cur)
                grad = selector.dest_score(feat)
        else:
            x_var = x_cur.detach().requires_grad_(True)
            _logits, _spk, score = forward_logits_spikes(victim, x_var, tracker, T)
            if not score.requires_grad:
                raise RuntimeError(
                    "spike score has no grad_fn; LIF is still on the eval hard-threshold path"
                )
            grad = torch.autograd.grad(score, x_var, retain_graph=False, create_graph=False)[0]
            if grad is None or float(grad.abs().max().item()) <= 1e-12:
                grad = torch.zeros_like(x_var)
                for t in range(T):
                    grad[:, t] = float(T - t)
            else:
                grad = grad.detach()

        x_next = x_cur.clone()
        for i in range(bsz):
            ki = min(int(remaining[i]), per_round)
            if ki <= 0:
                continue
            xi, st = enforce_exact_k_relocations(
                x_cur[i : i + 1],
                grad[i : i + 1],
                dest_t,
                k=ki,
                epsilon=epsilon,
                clip_min=0.0,
                clip_max=None,
                reloc_mode="move",
                dest_policy=(
                    (
                        "adaptive"
                        if str(selector_enforce).lower() == "adaptive"
                        else "state_aware"
                    )
                    if dest_policy == "selector"
                    else dest_policy
                ),
            )
            x_next[i] = xi[0]
            total_reloc[i] += int(st["n_relocated"][0])
        x_cur = x_next.detach()

    assert_adaptive_move_constraints(x0, x_cur)
    return x_cur, target_ks, total_reloc


def collect_correct(victim, loader, tracker, T: int, n: int, device):
    xs, ys = [], []
    seen = 0
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            x = images.to(device).float()
            y = labels.to(device)
            ok, _ = eval_spikes(victim, x, y, tracker, T)
            seen += int(y.numel())
            correct += int(ok.sum().item())
            for i in range(int(y.numel())):
                if bool(ok[i].item()):
                    xs.append(x[i].cpu())
                    ys.append(int(y[i].item()))
                    if len(xs) >= n:
                        print(
                            "pool_clean_acc: {:.4f}  ({}/{})  kept={}".format(
                                correct / max(seen, 1), correct, seen, len(xs)
                            )
                        )
                        return xs, ys
    print(
        "pool_clean_acc: {:.4f}  ({}/{})  kept={}".format(
            correct / max(seen, 1), correct, seen, len(xs)
        )
    )
    return xs, ys


def run_policy(victim, tracker, xs, ys, policy, args, device, T, selector=None, steps=None):
    rows = []
    t0 = time.perf_counter()
    if steps is None:
        steps = args.steps if policy == "adaptive" else 1
    for i, (x_cpu, y_i) in enumerate(zip(xs, ys)):
        x = x_cpu.unsqueeze(0).to(device)
        y = torch.tensor([y_i], device=device)
        with torch.no_grad():
            ok0, spk0 = eval_spikes(victim, x, y, tracker, T)
        x_adv, target_ks, n_reloc = relocate(
            victim,
            tracker,
            x,
            dest_policy=policy,
            reloc_ratio=args.reloc_ratio,
            steps=steps,
            epsilon=args.epsilon,
            T=T,
            selector=selector,
            selector_enforce=str(getattr(args, "selector_enforce", "state_aware")),
        )
        with torch.no_grad():
            ok1, spk1 = eval_spikes(victim, x_adv, y, tracker, T)
        row = {
            "idx": i,
            "policy": policy,
            "y": y_i,
            "clean_ok": int(ok0.item()),
            "adv_ok": int(ok1.item()),
            "spk_clean": float(spk0.item()),
            "spk_adv": float(spk1.item()),
            "spk_gain": float(spk1.item() - spk0.item()),
            "spk_ratio": float(spk1.item() / max(float(spk0.item()), 1e-8)),
            "K": int(target_ks[0]),
            "n_reloc": int(n_reloc[0]),
            "nz": int((x > 1e-8).sum().item()),
        }
        rows.append(row)
        print(
            "[{}/{}] {} K={} reloc={} spike {:.1f}->{:.1f} ({:.3f}x) acc {}->{}".format(
                i + 1,
                len(xs),
                policy,
                row["K"],
                row["n_reloc"],
                row["spk_clean"],
                row["spk_adv"],
                row["spk_ratio"],
                row["clean_ok"],
                row["adv_ok"],
            )
        )
    dt = time.perf_counter() - t0
    n = max(len(rows), 1)
    summary = {
        "policy": policy,
        "n": len(rows),
        "clean_acc": sum(r["clean_ok"] for r in rows) / n,
        "adv_acc": sum(r["adv_ok"] for r in rows) / n,
        "spk_clean_mean": sum(r["spk_clean"] for r in rows) / n,
        "spk_adv_mean": sum(r["spk_adv"] for r in rows) / n,
        "spk_gain_mean": sum(r["spk_gain"] for r in rows) / n,
        "spk_ratio_mean": sum(r["spk_ratio"] for r in rows) / n,
        "K_mean": sum(r["K"] for r in rows) / n,
        "sec": dt,
    }
    print(
        "SUMMARY {} n={} clean_acc={:.3f} adv_acc={:.3f} "
        "spike {:.1f}->{:.1f} gain={:.1f} ratio={:.3f}x K={:.1f} ({:.1f}s)".format(
            policy,
            summary["n"],
            summary["clean_acc"],
            summary["adv_acc"],
            summary["spk_clean_mean"],
            summary["spk_adv_mean"],
            summary["spk_gain_mean"],
            summary["spk_ratio_mean"],
            summary["K_mean"],
            summary["sec"],
        )
    )
    return rows, summary


def main():
    args = parse_args()
    if args.T != 10:
        print("WARN: official Spike-Retiming ckpts are T=10; you passed T={}".format(args.T))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    print("device:", device)
    print("arch:", args.arch)
    print("ckpt:", os.path.abspath(args.checkpoint))

    n_cls = 11 if args.dataset == "DVS128Gesture" else 10
    if args.arch == "vggsnn":
        raw = VGGSNN(num_classes=n_cls, img_size=(2, 128, 128))
        load_vggsnn_state(raw, args.checkpoint, map_location="cpu")
    else:
        raw = ResNet18(num_classes=n_cls, img_size=(2, 128, 128))
        load_resnet18_state(raw, args.checkpoint, map_location="cpu")
    victim = BTCHWVictim(raw).to(device)
    victim.eval()
    n_lif = prepare_lif_for_attack(victim)
    print("dataset:", args.dataset, "classes:", n_cls)
    print("LIF surrogate=ATan train-mode (BN stays eval):", n_lif)
    modules = find_spiking_modules(victim)
    if not modules:
        raise SystemExit("no LIFNode hooks on {}".format(args.arch))
    print("hooked_neurons:", len(modules), "first=", modules[0][0])
    tracker = SpikeHookTracker(modules, detach=False)

    loader, dataset_dir = make_test_loader(
        args.dataset,
        args.data_root,
        args.T,
        batch_size=max(args.batch_size, 4),
        workers=args.workers,
    )
    print("data:", dataset_dir, "T=", args.T)
    xs, ys = collect_correct(victim, loader, tracker, args.T, args.n, device)
    if len(xs) < args.n:
        print("WARN: only {} correctly classified samples".format(len(xs)))
    if not xs:
        raise SystemExit("no correctly classified samples")

    all_rows = []
    summaries = []
    policies = ["adaptive"] if args.no_random else ["random", "adaptive"]
    for policy in policies:
        rows, summary = run_policy(victim, tracker, xs, ys, policy, args, device, args.T)
        all_rows.extend(rows)
        summaries.append(summary)

    out_csv = os.path.abspath(args.out_csv)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print("wrote", out_csv)
    for s in summaries:
        print(
            "ROW policy={} n={} clean_acc={:.3f} adv_acc={:.3f} "
            "spk_ratio={:.3f} gain={:.1f}".format(
                s["policy"],
                s["n"],
                s["clean_acc"],
                s["adv_acc"],
                s["spk_ratio_mean"],
                s["spk_gain_mean"],
            )
        )
    print("expect Adaptive spike ratio > Random; mass conservation printed as OK")


if __name__ == "__main__":
    main()
