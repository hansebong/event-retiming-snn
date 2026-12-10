"""Step 3. Attack evaluation on the TEST split (same samples, same K for every cell).

Cells: random | fixed_t{k} (static baseline, --fixed) | selector_s{S} (0 backward)
       | selector_v{S} (forward-only SynOps verify) | adaptive_s{S} (S BPTT steps)
       | ens_s{S} / ens_v{S} (--selector2: mean field / per-selector verify candidates).
Metrics: SynOps ratio (main), spike ratio, clean/adv acc, prediction keep rate,
         rho_eff, selection time (ms, cuda-synced), backward/forward passes.

  python attack_eval.py --dataset CIFAR10DVS --data_root $ROOT --checkpoint ResNet18_CIFAR10DVS.pth \
      --selector runs/cifar/selector.pt --n 200 --rho 0.05 --fixed --out_dir runs/cifar/attack
"""

from __future__ import annotations

import argparse
import collections
import csv
import os
import time

import torch
from torch.utils.data import DataLoader, Subset

from data import NUM_CLASSES, add_common_args, check_common_args, make_dataset, per_class_indices
from retiming import check_retiming, retime, retime_keep, retime_verified, rho_eff
from selector import load_selector, normalize_target
from victim import WorkloadMeter, build_victim, evaluate, extract_state, synops_grad


def sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def selector_score_fn(victim, meter, selector):
    def score_fn(xc):
        st = extract_state(victim, meter, xc)
        with torch.no_grad():
            return selector(xc, st["stem"], st["glob"], st.get("deep"))

    return score_fn


def ensemble_score_fn(victim, meter, selectors, mode):
    """One state forward, every selector. mode 'mean': averaged normalized field; 'all': tuple."""

    def score_fn(xc):
        st = extract_state(victim, meter, xc)
        with torch.no_grad():
            fields = [normalize_target(s(xc, st["stem"], st["glob"], st.get("deep")), xc) for s in selectors]
        return sum(fields) / len(fields) if mode == "mean" else tuple(fields)

    return score_fn


def run_cell(cell, x, a, victim, meter, selector, gen, selector2=None):
    """Returns (x_adv, n_backward, n_forward)."""

    def pred_fn(xc):
        with torch.no_grad():
            return evaluate(victim, meter, xc)[0]

    if cell == "random":
        return retime(x, a.rho, "random", gen=gen), 0, 0
    if cell.startswith("fixed_t"):
        return retime(x, a.rho, "fixed", t_star=int(cell[len("fixed_t"):]), gen=gen), 0, 0
    if cell == "selector" or cell.startswith("selector_s") or cell.startswith("ens_s"):
        if cell.startswith("ens_s"):
            steps = int(cell[len("ens_s"):])
            score_fn = ensemble_score_fn(victim, meter, (selector, selector2), "mean")
        else:
            steps = 1 if cell == "selector" else int(cell[len("selector_s"):])
            score_fn = selector_score_fn(victim, meter, selector)
        if a.keep_pred:
            x_adv, n_pred = retime_keep(
                x, a.rho, steps, score_fn, pred_fn, a.max_per_voxel, a.max_dt
            )
            return x_adv, 0, steps + n_pred
        x_adv = retime(
            x, a.rho, "greedy", steps=steps, score_fn=score_fn,
            max_per_voxel=a.max_per_voxel, max_dt=a.max_dt,
        )
        return x_adv, 0, steps
    if cell.startswith("selector_v") or cell.startswith("ens_v"):
        if cell.startswith("ens_v"):
            steps = int(cell[len("ens_v"):])
            score_fn = ensemble_score_fn(victim, meter, (selector, selector2), "all")
        else:
            steps = int(cell[len("selector_v"):])
            score_fn = selector_score_fn(victim, meter, selector)

        def synops_fn(xc):
            with meter.record():
                victim(xc)
            return meter.synops.detach()

        x_adv, n_fwd = retime_verified(
            x, a.rho, steps,
            score_fn=score_fn,
            synops_fn=synops_fn,
            max_per_voxel=a.max_per_voxel,
            carry=a.verify_carry,
            extra_cands=a.verify_extra,
            halve_on_reject=a.verify_halve,
        )
        return x_adv, 0, n_fwd
    steps = int(cell[len("adaptive_s"):])
    score_fn = lambda xc: synops_grad(victim, meter, xc)
    if a.keep_pred:
        x_adv, n_pred = retime_keep(
            x, a.rho, steps, score_fn, pred_fn, a.max_per_voxel, a.max_dt
        )
        return x_adv, steps, n_pred
    return retime(
        x, a.rho, "greedy", steps=steps, score_fn=score_fn,
        max_per_voxel=a.max_per_voxel, max_dt=a.max_dt,
    ), steps, steps


def summarize(rows, cells, tags=None):
    out = []
    for c in cells:
        r = [q for q in rows if q["cell"] == c]
        m = lambda k: sum(q[k] for q in r) / len(r)
        out.append({
            "cell": c,
            **(tags or {}),
            "n": len(r),
            "clean_acc": m("clean_ok"),
            "adv_acc": m("adv_ok"),
            "keep": m("keep"),
            "synops_ratio": m("synops_ratio"),
            "synops_ratio_agg": sum(q["synops_adv"] for q in r) / max(sum(q["synops_clean"] for q in r), 1e-8),
            "spike_ratio": m("spike_ratio"),
            "rho_eff": m("rho_eff"),
            "sel_ms": m("sel_ms"),
            "n_backward": m("n_backward"),
            "n_forward": m("n_forward"),
        })
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def parse_selector_cells(spec: str):
    cells = []
    for tok in spec.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok == "selector":
            cells.append("selector")
            continue
        prefix = "ens_" if tok.startswith("e") else "selector_"
        if prefix == "ens_":
            tok = tok[1:]
        if tok[0] not in ("s", "v") or not tok[1:].isdigit():
            raise SystemExit("selector cell must be s{{S}}, v{{S}}, es{{S}} or ev{{S}}, got {}".format(tok))
        cells.append("{}{}{}".format(prefix, tok[0], tok[1:]))
    return cells


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--selector", default="")
    p.add_argument("--selector_cells", default="s1", help="comma list: s1,s4,v4,v8; es4/ev4 need --selector2")
    p.add_argument("--selector2", default="", help="second selector for ensemble cells es{S} / ev{S}")
    p.add_argument("--verify_carry", action="store_true", help="v-cells: carry unspent chunk budget")
    p.add_argument("--verify_extra", action="store_true", help="v-cells: add dest_rank=2 and cap=2 candidates")
    p.add_argument("--verify_halve", action="store_true", help="v-cells: retry a rejected chunk at half size")
    p.add_argument("--n", type=int, default=200, help="first n test samples")
    p.add_argument("--per_class", type=int, default=0, help="if >0, this many test samples from each class")
    p.add_argument("--rho", type=float, default=0.05)
    p.add_argument("--alpha", type=float, default=2.0)
    p.add_argument("--adaptive_steps", default="1,10")
    p.add_argument("--fixed", action="store_true", help="add fixed_t baselines for every t")
    p.add_argument("--max_per_voxel", type=int, default=0, help="0 = no cap")
    p.add_argument("--max_dt", type=int, default=0, help="destination must stay within ± this many frames; 0 = any time")
    p.add_argument("--keep_pred", action="store_true", help="drop a chunk when the predicted class changes")
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    check_common_args(a)
    torch.manual_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    dev = a.device

    victim = build_victim(a.checkpoint, NUM_CLASSES[a.dataset], dev, alpha=a.alpha)
    meter = WorkloadMeter(victim)
    selector = load_selector(a.selector, dev) if a.selector else None
    selector2 = load_selector(a.selector2, dev) if a.selector2 else None
    for s in (selector, selector2):
        if s is not None and s.meta.get("T", a.T) != a.T:
            raise SystemExit("selector trained with T={}, attack T={}".format(s.meta["T"], a.T))

    cells = ["random"]
    if a.fixed:
        cells += ["fixed_t{}".format(t) for t in range(a.T)]
    if selector is not None:
        cells += parse_selector_cells(a.selector_cells)
        if selector2 is None and any(c.startswith("ens_") for c in cells):
            raise SystemExit("ensemble cells need --selector2")
    cells += ["adaptive_s{}".format(int(s)) for s in a.adaptive_steps.split(",") if s.strip()]

    ds = make_dataset(a, train=False)
    if a.per_class:
        picked = per_class_indices(ds.labels, a.per_class, a.seed)
    else:
        picked = range(min(a.n, len(ds)))
    loader = DataLoader(Subset(ds, picked), batch_size=1, num_workers=a.workers)
    rows = []
    for i, (x, y) in enumerate(loader):
        x = x.to(dev)
        y = int(y[0])
        p0, sp0, so0 = evaluate(victim, meter, x)
        for cell in cells:
            gen = torch.Generator(device=dev).manual_seed(a.seed + i)
            sync(dev)
            t0 = time.perf_counter()
            x_adv, n_bwd, n_fwd = run_cell(cell, x, a, victim, meter, selector, gen, selector2)
            sync(dev)
            ms = (time.perf_counter() - t0) * 1e3
            check_retiming(x, x_adv)
            p1, sp1, so1 = evaluate(victim, meter, x_adv)
            rows.append({
                "idx": i,
                "y": y,
                "cell": cell,
                "pred_clean": int(p0),
                "pred_adv": int(p1),
                "clean_ok": int(int(p0) == y),
                "adv_ok": int(int(p1) == y),
                "keep": int(int(p1) == int(p0)),
                "synops_clean": float(so0),
                "synops_adv": float(so1),
                "synops_ratio": float(so1 / so0.clamp_min(1e-8)),
                "spike_ratio": float(sp1 / sp0.clamp_min(1e-8)),
                "events": float(x.sum()),
                "rho_eff": float(rho_eff(x, x_adv)[0]),
                "sel_ms": ms,
                "n_backward": n_bwd,
                "n_forward": n_fwd,
            })
        last = {q["cell"]: q["synops_ratio"] for q in rows[-len(cells):]}
        print("[{}/{}] ".format(i + 1, len(loader)) + " ".join("{}={:.3f}".format(c, v) for c, v in last.items()), flush=True)

    tags = {
        "rho": a.rho,
        "selector": os.path.basename(a.selector),
        "selector2": os.path.basename(a.selector2),
        "max_per_voxel": a.max_per_voxel,
        "max_dt": a.max_dt,
        "keep_pred": int(a.keep_pred),
        "carry": int(a.verify_carry),
        "extra": int(a.verify_extra),
        "halve": int(a.verify_halve),
    }
    summary = summarize(rows, cells, tags)
    write_csv(os.path.join(a.out_dir, "rows.csv"), rows)
    write_csv(os.path.join(a.out_dir, "summary.csv"), summary)

    print("\nrho={} n={} alpha={}".format(a.rho, len(loader), a.alpha))
    print("{:<14}{:>9}{:>9}{:>7}{:>10}{:>10}{:>9}{:>8}{:>10}{:>5}{:>5}".format(
        "cell", "clean", "adv", "keep", "SynOps", "SynOpsAg", "spike", "rho", "ms", "bwd", "fwd"))
    for s in summary:
        print("{:<14}{:>9.3f}{:>9.3f}{:>7.3f}{:>10.4f}{:>10.4f}{:>9.4f}{:>8.4f}{:>10.1f}{:>5.0f}{:>5.0f}".format(
            s["cell"], s["clean_acc"], s["adv_acc"], s["keep"], s["synops_ratio"], s["synops_ratio_agg"],
            s["spike_ratio"], s["rho_eff"], s["sel_ms"], s["n_backward"], s["n_forward"]))

    fixed = [c for c in cells if c.startswith("fixed_t")]
    if fixed:
        by_idx = collections.defaultdict(dict)
        for q in rows:
            if q["cell"] in fixed:
                by_idx[q["idx"]][q["cell"]] = q["synops_ratio"]
        best_t = [max(d, key=d.get) for d in by_idx.values()]
        per_input = sum(max(d.values()) for d in by_idx.values()) / len(by_idx)
        glob_best = max((s for s in summary if s["cell"] in fixed), key=lambda s: s["synops_ratio"])
        hist = collections.Counter(best_t)
        print("\n[RQ1] global best fixed: {} SynOps={:.4f}".format(glob_best["cell"], glob_best["synops_ratio"]))
        print("[RQ1] per-input best fixed (hindsight) SynOps={:.4f}".format(per_input))
        print("[RQ1] per-input best t histogram: " + ", ".join("{}:{}".format(c, hist.get(c, 0)) for c in fixed))
    print("wrote", os.path.abspath(a.out_dir))


if __name__ == "__main__":
    main()
