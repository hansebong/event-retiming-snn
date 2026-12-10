"""
DVS128 Gesture: Random vs State-aware S_t vs Gradient Adaptive (oracle).

Same mass-conserving move and active-voxel budget. Only dest selection changes.

  random      ? no victim forward/backward for dest
  state_aware ? one victim forward total, no backward (S_t dest)
  adaptive    ? victim forward+backward per attack step (oracle)

First run (smoke, ~20 samples, rho=5%):

  python run_gesture_state_aware.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --smoke --out_root results_gesture_state_aware_smoke

Then n~100:

  python run_gesture_state_aware.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --n100 --ratios 0.05 --out_root results_gesture_state_aware_n100
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(
        description="Gesture Random / State-aware / Gradient-oracle relocation"
    )
    p.add_argument("--plif_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--number_layer", type=int, default=5)
    p.add_argument("--init_tau", type=float, default=2.0)
    p.add_argument("--split_by", default="number")
    p.add_argument("--normalization", default="None")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--n100", action="store_true", help="num_batches=25 (~100 samples)")
    p.add_argument("--smoke", action="store_true", help="num_batches=5 (~20 samples)")
    p.add_argument(
        "--ratios",
        default="0.05",
        help="Active-voxel budgets, e.g. 0.05 or 0.04,0.05,0.06",
    )
    p.add_argument("--epsilon", type=float, default=1.5)
    p.add_argument("--step_size", type=float, default=0.35)
    p.add_argument("--oracle_steps", type=int, default=10)
    p.add_argument("--state_steps", type=int, default=1)
    p.add_argument("--random_steps", type=int, default=1)
    p.add_argument(
        "--methods",
        default="random,state_aware,adaptive",
        help="Comma list: random, state_aware, adaptive",
    )
    p.add_argument("--out_root", default="results_gesture_state_aware")
    p.add_argument("--skip_validate", action="store_true")
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def _parse_ratios(s: str):
    return [float(x.strip()) for x in str(s).split(",") if x.strip()]


def _run(cmd, cwd):
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(cwd))


def _agg(path: Path) -> dict:
    df = pd.read_csv(path)
    row = df[df["batch"].astype(str) == "AGG"].iloc[0]
    return {
        "dest_policy": str(row.get("dest_policy", "")),
        "spike_increase_percent": float(row["spike_increase_percent"]),
        "clean_accuracy": float(row["clean_accuracy"]),
        "adv_accuracy": float(row["adv_accuracy"]),
        "n_relocated_mean": float(row.get("n_relocated_mean", float("nan"))),
        "reloc_ratio": float(row.get("reloc_ratio", 0.0) or 0.0),
        "n_forward": float(row.get("n_forward", float("nan"))),
        "n_backward": float(row.get("n_backward", float("nan"))),
        "attack_ms": float(row.get("attack_ms", float("nan"))),
        "spike_delta": float(row.get("spike_delta", float("nan"))),
    }


def run_one(args, here: Path, out_dir: Path, *, dest_policy: str, rho: float) -> Path:
    steps = {
        "random": args.random_steps,
        "state_aware": args.state_steps,
        "adaptive": args.oracle_steps,
    }.get(dest_policy, args.state_steps)
    tag = dest_policy
    out_csv = out_dir / "rho{}_{}.csv".format(str(rho).replace(".", "p"), tag)
    if args.skip_existing and out_csv.is_file():
        print("SKIP", out_csv, flush=True)
        return out_csv
    cmd = [
        sys.executable,
        str(here / "attack_plif_temporal_sparse_cifar10dvs.py"),
        "--dataset",
        "DVS128Gesture",
        "--plif_root",
        args.plif_root,
        "--data_root",
        args.data_root,
        "--checkpoint",
        args.checkpoint,
        "--T",
        str(args.T),
        "--channels",
        str(args.channels),
        "--number_layer",
        str(args.number_layer),
        "--init_tau",
        str(args.init_tau),
        "--split_by",
        args.split_by,
        "--normalization",
        args.normalization,
        "--attack_mode",
        "relocation",
        "--reloc_mode",
        "move",
        "--dest_policy",
        dest_policy,
        "--temporal_mode",
        "all",
        "--budget_mode",
        "active_ratio",
        "--reloc_ratio",
        str(rho),
        "--epsilon",
        str(args.epsilon),
        "--step_size",
        str(args.step_size),
        "--steps",
        str(steps),
        "--batch_size",
        str(args.batch_size),
        "--num_batches",
        str(args.num_batches),
        "--seed",
        str(args.seed),
        "--clip_max",
        "data",
        "--objective",
        "spike_max",
        "--no_support_only",
        "--output_csv",
        str(out_csv),
    ]
    print(
        "===== rho={} dest_policy={} steps={} =====".format(rho, dest_policy, steps),
        flush=True,
    )
    _run(cmd, here)
    return out_csv


def main():
    args = parse_args()
    if args.n100:
        args.num_batches = 25
    if args.smoke:
        args.num_batches = 5

    here = Path(__file__).resolve().parent
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    methods = [m.strip() for m in str(args.methods).split(",") if m.strip()]
    ratios = _parse_ratios(args.ratios)

    print(
        "Gesture state-aware vs oracle: n_batches={} rho={} methods={}".format(
            args.num_batches, args.ratios, methods
        ),
        flush=True,
    )
    if args.num_batches <= 5:
        print(
            "NOTE: this is a smoke-scale run (~{} samples). "
            "Pass --n100 after it looks sane.".format(args.num_batches * args.batch_size),
            flush=True,
        )

    common = [
        "--dataset",
        "DVS128Gesture",
        "--plif_root",
        args.plif_root,
        "--data_root",
        args.data_root,
        "--checkpoint",
        args.checkpoint,
        "--T",
        str(args.T),
        "--channels",
        str(args.channels),
        "--number_layer",
        str(args.number_layer),
        "--init_tau",
        str(args.init_tau),
        "--split_by",
        args.split_by,
        "--normalization",
        args.normalization,
        "--batch_size",
        str(args.batch_size),
        "--num_batches",
        str(args.num_batches),
        "--seed",
        str(args.seed),
    ]

    if not args.skip_validate:
        cmd = [
            sys.executable,
            str(here / "attack_plif_temporal_sparse_cifar10dvs.py"),
            *common,
            "--validate_only",
            "--output_csv",
            str(out_root / "gesture_validate.csv"),
        ]
        print("===== validate_only (expect api:plif_oldsplit_swapp, acc~0.97) =====")
        _run(cmd, here)

    rows = []
    for rho in ratios:
        by_method = {}
        for method in methods:
            path = run_one(args, here, out_root, dest_policy=method, rho=rho)
            by_method[method] = _agg(path)
        rec = {"reloc_ratio": rho, "num_batches": args.num_batches}
        for method, stats in by_method.items():
            rec["{}_spike_inc_pct".format(method)] = stats["spike_increase_percent"]
            rec["{}_n_forward".format(method)] = stats["n_forward"]
            rec["{}_n_backward".format(method)] = stats["n_backward"]
            rec["{}_attack_ms".format(method)] = stats["attack_ms"]
            rec["{}_clean_acc".format(method)] = stats["clean_accuracy"]
        if "state_aware" in by_method and "adaptive" in by_method:
            rec["state_vs_oracle_spike_gap_pp"] = (
                by_method["state_aware"]["spike_increase_percent"]
                - by_method["adaptive"]["spike_increase_percent"]
            )
        rows.append(rec)

    summary = Path(out_root) / "state_aware_vs_oracle.csv"
    pd.DataFrame(rows).to_csv(summary, index=False)
    print("\n=== dest comparison ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print("wrote", summary.resolve())


if __name__ == "__main__":
    main()
