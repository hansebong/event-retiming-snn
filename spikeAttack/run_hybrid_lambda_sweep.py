"""
Hybrid objective lambda sweep on band_dense/all.

L = sum_t s_t + lambda * sum_t w_t^{early} s_t

Also runs spike_max and tw_early baselines for reference.

Example (smoke n=40):

  python run_hybrid_lambda_sweep.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --lambda_list 0.5,1,2,5,10 \\
    --batch_size 4 --num_batches 10 --seed 2026 \\
    --out_dir results_hybrid_lambda_smoke
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Hybrid TW-early lambda sweep")
    p.add_argument("--plif_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--number_layer", type=int, default=4)
    p.add_argument("--init_tau", type=float, default=2.0)
    p.add_argument("--split_by", default="number")
    p.add_argument("--normalization", default="None")
    p.add_argument("--temporal_mode", default="all")
    p.add_argument("--temporal_window_size", type=int, default=5)
    p.add_argument("--epsilon", type=float, default=1.0)
    p.add_argument("--step_size", type=float, default=0.25)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--clip_max", default="data")
    p.add_argument("--lambda_list", default="0.5,1,2,5,10")
    p.add_argument("--out_dir", default="results_hybrid_lambda_sweep")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument(
        "--skip_baselines",
        action="store_true",
        help="Only run hybrid lambdas (no spike_max/tw_early)",
    )
    return p.parse_args()


def run_one(
    args, here: Path, out_dir: Path, objective: str, tw_lambda: float, tag: str
) -> Path:
    out_csv = out_dir / "results_{}.csv".format(tag)
    if args.skip_existing and out_csv.is_file():
        print("SKIP", out_csv, flush=True)
        return out_csv
    cmd = [
        sys.executable,
        str(here / "attack_plif_temporal_sparse_cifar10dvs.py"),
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
        "band_dense",
        "--objective",
        objective,
        "--tw_lambda",
        str(tw_lambda),
        "--temporal_mode",
        args.temporal_mode,
        "--temporal_window_size",
        str(args.temporal_window_size),
        "--epsilon",
        str(args.epsilon),
        "--step_size",
        str(args.step_size),
        "--steps",
        str(args.steps),
        "--batch_size",
        str(args.batch_size),
        "--num_batches",
        str(args.num_batches),
        "--seed",
        str(args.seed),
        "--clip_max",
        args.clip_max,
        "--no_support_only",
        "--output_csv",
        str(out_csv),
    ]
    print("===== {} lambda={} =====".format(objective, tw_lambda), flush=True)
    subprocess.check_call(cmd, cwd=str(here))
    return out_csv


def read_agg(path: Path, objective: str, tw_lambda: float) -> dict:
    df = pd.read_csv(path)
    agg = df[df["batch"].astype(str) == "AGG"].iloc[0]
    return {
        "objective": objective,
        "tw_lambda": float(tw_lambda),
        "temporal_mode": str(agg.get("temporal_mode", "")),
        "spike_inc%": float(agg["spike_increase_percent"]),
        "acc_drop": float(agg["accuracy_drop"]),
        "clean_acc": float(agg["clean_accuracy"]),
        "adv_acc": float(agg["adv_accuracy"]),
        "mod_ratio%": float(agg["modified_event_ratio_percent"]),
        "file": path.name,
    }


def main():
    args = parse_args()
    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lambdas = [float(x.strip()) for x in args.lambda_list.split(",") if x.strip()]

    rows = []
    if not args.skip_baselines:
        for obj, lam, tag in [
            ("spike_max", 0.0, "spike_max"),
            ("tw_early", 0.0, "tw_early"),
        ]:
            p = run_one(args, here, out_dir, obj, lam, tag)
            rows.append(read_agg(p, obj, lam))

    for lam in lambdas:
        tag = "hybrid_l{}".format(str(lam).replace(".", "p"))
        p = run_one(args, here, out_dir, "hybrid_tw_early", lam, tag)
        rows.append(read_agg(p, "hybrid_tw_early", lam))

    summary = pd.DataFrame(rows)
    if (summary.objective == "spike_max").any():
        base = float(summary.loc[summary.objective == "spike_max", "spike_inc%"].iloc[0])
        summary["gain_vs_spike_max"] = summary["spike_inc%"] - base
    if (summary.objective == "tw_early").any():
        te = float(summary.loc[summary.objective == "tw_early", "spike_inc%"].iloc[0])
        summary["gain_vs_tw_early"] = summary["spike_inc%"] - te

    out = out_dir / "hybrid_lambda_summary.csv"
    summary.to_csv(out, index=False)
    print("\n=== HYBRID LAMBDA SWEEP ===")
    print(summary.to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
