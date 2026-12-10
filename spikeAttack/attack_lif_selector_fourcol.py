"""LIF CIFAR 4-col: Random / Selector-1 / Adaptive-1 / Adaptive-10.

Official Spike-Retiming CIFAR ckpt only. Same test pool for all four cells.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from dest_selector import load_selector  # noqa: E402
from lif_resnet18 import ResNet18, load_resnet18_state  # noqa: E402
from neuspike_objective import SpikeHookTracker, find_spiking_modules  # noqa: E402
from run_lif_resnet18_adaptive_smoke import (  # noqa: E402
    BTCHWVictim,
    collect_correct,
    make_test_loader,
    prepare_lif_for_attack,
    run_policy,
)


def parse_args():
    p = argparse.ArgumentParser(description="LIF ResNet18 selector four-col")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--selector_ckpt", required=True)
    p.add_argument("--dataset", default="CIFAR10DVS")
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--reloc_ratio", type=float, default=0.05)
    p.add_argument("--epsilon", type=float, default=1.5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="")
    p.add_argument("--out_csv", default="results_lif_cifar_selector/fourcol_smoke.csv")
    p.add_argument(
        "--selector_enforce",
        choices=["state_aware", "adaptive"],
        default="adaptive",
        help="Selector move rule. adaptive=pair top-k like Adaptive-1, no backward.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    print("device:", device)
    print("victim:", os.path.abspath(args.checkpoint))
    print("selector:", os.path.abspath(args.selector_ckpt))

    n_cls = 11 if args.dataset == "DVS128Gesture" else 10
    raw = ResNet18(num_classes=n_cls, img_size=(2, 128, 128))
    print("dataset:", args.dataset, "classes:", n_cls)
    load_resnet18_state(raw, args.checkpoint, map_location="cpu")
    victim = BTCHWVictim(raw).to(device)
    victim.eval()
    n_lif = prepare_lif_for_attack(victim)
    print("LIF surrogate=ATan train-mode (BN stays eval):", n_lif)
    tracker = SpikeHookTracker(find_spiking_modules(victim), detach=False)
    selector = load_selector(args.selector_ckpt, device)
    print("selector params={} T={}".format(
        sum(p.numel() for p in selector.parameters()), selector.T
    ))
    print("selector_enforce:", args.selector_enforce)

    loader, dataset_dir = make_test_loader(
        args.dataset, args.data_root, args.T, max(args.batch_size, 4), args.workers
    )
    print("data:", dataset_dir, "T=", args.T)
    xs, ys = collect_correct(victim, loader, tracker, args.T, args.n, device)
    if not xs:
        raise SystemExit("no correctly classified samples")

    cells = [
        ("random", "random", 1, None),
        ("selector_pair" if args.selector_enforce == "adaptive" else "selector", "selector", 1, selector),
        ("adaptive_s1", "adaptive", 1, None),
        ("adaptive_s10", "adaptive", 10, None),
    ]
    all_rows = []
    summaries = []
    for name, policy, steps, sel in cells:
        print("===== {} policy={} steps={} =====".format(name, policy, steps), flush=True)
        rows, summary = run_policy(
            victim, tracker, xs, ys, policy, args, device, args.T, selector=sel, steps=steps
        )
        for r in rows:
            r["cell"] = name
            r["steps"] = steps
        all_rows.extend(rows)
        summary["cell"] = name
        summary["steps"] = steps
        summaries.append(summary)

    out_csv = os.path.abspath(args.out_csv)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print("wrote", out_csv)
    print("FOURCOL n={} rho={}".format(len(xs), args.reloc_ratio))
    for s in summaries:
        print(
            "ROW cell={} steps={} clean_acc={:.3f} adv_acc={:.3f} "
            "spk_ratio={:.3f} gain={:.1f} ({:.1f}s)".format(
                s["cell"],
                s["steps"],
                s["clean_acc"],
                s["adv_acc"],
                s["spk_ratio_mean"],
                s["spk_gain_mean"],
                s["sec"],
            )
        )


if __name__ == "__main__":
    main()
