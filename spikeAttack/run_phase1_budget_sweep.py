"""
Phase-1 budget sweep: equal effective-k across Early/Middle/Late/Random.

For each k in --k_list, runs run_phase1_equal_budget.py (same seed/order),
then writes a compact sweep summary + oracle-best stats.

Example:

  python run_phase1_budget_sweep.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --k_list 50,100,200,500,1000 \\
    --epsilon 1.0 --step_size 0.25 --steps 10 \\
    --batch_size 4 --num_batches 25 --seed 2026 \\
    --out_root results_phase1_sweep
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Phase-1 equal-k budget sweep")
    p.add_argument("--plif_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--k_list", default="50,100,200,500,1000")
    p.add_argument("--epsilon", type=float, default=1.0)
    p.add_argument("--step_size", type=float, default=0.25)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=25)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--temporal_window_size", type=int, default=5)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--number_layer", type=int, default=4)
    p.add_argument("--init_tau", type=float, default=2.0)
    p.add_argument("--out_root", default="results_phase1_sweep")
    p.add_argument("--skip_existing", action="store_true",
                    help="Skip a k if merged_samples.csv already exists")
    return p.parse_args()


def analyze_k(out_dir: Path, k: int) -> dict:
    modes = ["early", "middle", "late", "random"]
    row = {"k": k}
    for mode in modes:
        p = out_dir / "results_{}.csv".format(mode)
        df = pd.read_csv(p)
        agg = df[df["batch"].astype(str) == "AGG"].iloc[0]
        row["{}_mod".format(mode)] = float(agg["modified_event_count"])
        row["{}_budg_ok".format(mode)] = float(agg.get("budget_success_rate", 0.0))
        row["{}_acc_drop".format(mode)] = float(agg["accuracy_drop"])
        row["{}_spike_inc".format(mode)] = float(agg["spike_increase_percent"])
        row["{}_ds_per_event".format(mode)] = float(
            agg.get("spike_delta_per_modified_event", 0.0)
        )

    merged = out_dir / "merged_samples.csv"
    m = pd.read_csv(merged)
    row["n_samples"] = len(m)
    row["budget_all_success"] = float(m["budget_all_success"].mean())

    # best fixed region counts (exclude ties from % denom optionally)
    vc = m["best_fixed_region"].value_counts()
    for mode in ["early", "middle", "late"]:
        row["best_{}".format(mode)] = int(vc.get(mode, 0))
    n_tie = int(sum(c for name, c in vc.items() if str(name).startswith("tie")))
    row["best_tie"] = n_tie
    n_clear = max(len(m) - n_tie, 1)
    for mode in ["early", "middle", "late"]:
        row["best_{}_pct".format(mode)] = 100.0 * row["best_{}".format(mode)] / n_clear

    # Oracle best among E/M/L vs fixed Early
    for mode in ["early", "middle", "late"]:
        col = "{}_spike_delta".format(mode)
        m[col] = m[col].astype(float)
    m["oracle_delta"] = m[["early_spike_delta", "middle_spike_delta", "late_spike_delta"]].max(axis=1)
    m["early_delta"] = m["early_spike_delta"]
    row["mean_delta_early"] = float(m["early_delta"].mean())
    row["mean_delta_middle"] = float(m["middle_spike_delta"].mean())
    row["mean_delta_late"] = float(m["late_spike_delta"].mean())
    row["mean_delta_random"] = float(m["random_spike_delta"].astype(float).mean())
    row["mean_oracle_delta"] = float(m["oracle_delta"].mean())
    row["oracle_gain_over_early"] = row["mean_oracle_delta"] - row["mean_delta_early"]
    row["oracle_gain_over_early_pct"] = 100.0 * row["oracle_gain_over_early"] / max(
        abs(row["mean_delta_early"]), 1e-12
    )

    # paired: fraction Early > Middle / Early > Late
    row["frac_early_gt_middle"] = float((m["early_spike_delta"] > m["middle_spike_delta"]).mean())
    row["frac_early_gt_late"] = float((m["early_spike_delta"] > m["late_spike_delta"]).mean())
    row["frac_middle_gt_late"] = float((m["middle_spike_delta"] > m["late_spike_delta"]).mean())
    return row


def main():
    args = parse_args()
    here = Path(__file__).resolve().parent
    runner = here / "run_phase1_equal_budget.py"
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    ks = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]

    summary_rows = []
    for k in ks:
        out_dir = out_root / "k{}".format(k)
        merged = out_dir / "merged_samples.csv"
        if args.skip_existing and merged.is_file():
            print("SKIP existing k={}".format(k), flush=True)
        else:
            cmd = [
                sys.executable,
                str(runner),
                "--plif_root", args.plif_root,
                "--data_root", args.data_root,
                "--checkpoint", args.checkpoint,
                "--effective_k", str(k),
                "--epsilon", str(args.epsilon),
                "--step_size", str(args.step_size),
                "--steps", str(args.steps),
                "--batch_size", str(args.batch_size),
                "--num_batches", str(args.num_batches),
                "--seed", str(args.seed),
                "--temporal_window_size", str(args.temporal_window_size),
                "--T", str(args.T),
                "--channels", str(args.channels),
                "--number_layer", str(args.number_layer),
                "--init_tau", str(args.init_tau),
                "--out_dir", str(out_dir),
            ]
            print("===== SWEEP k={} =====".format(k), flush=True)
            print(" ".join(cmd), flush=True)
            subprocess.check_call(cmd, cwd=str(here))

        row = analyze_k(out_dir, k)
        summary_rows.append(row)
        print(
            "k={} spike_inc E/M/L/R={:.4f}/{:.4f}/{:.4f}/{:.4f} "
            "best% E/M/L={:.1f}/{:.1f}/{:.1f} oracle_gain_over_early={:.4g}".format(
                k,
                row["early_spike_inc"],
                row["middle_spike_inc"],
                row["late_spike_inc"],
                row["random_spike_inc"],
                row["best_early_pct"],
                row["best_middle_pct"],
                row["best_late_pct"],
                row["oracle_gain_over_early"],
            ),
            flush=True,
        )

    out_csv = out_root / "sweep_summary.csv"
    pd.DataFrame(summary_rows).to_csv(out_csv, index=False)
    print("wrote", out_csv)

    # compact print
    cols = [
        "k",
        "early_spike_inc",
        "middle_spike_inc",
        "late_spike_inc",
        "random_spike_inc",
        "best_early_pct",
        "best_middle_pct",
        "best_late_pct",
        "mean_oracle_delta",
        "oracle_gain_over_early",
        "frac_early_gt_middle",
        "frac_early_gt_late",
    ]
    print("\n=== SWEEP SUMMARY ===")
    print(pd.DataFrame(summary_rows)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
