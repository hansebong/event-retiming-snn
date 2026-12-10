"""
Phase-1 equal-effective-budget runner (same samples x Early/Middle/Late/Random).

Does not reimplement the attack ? calls attack_plif_temporal_sparse_cifar10dvs.py
with --budget_mode effective_count --effective_k K for each temporal mode,
then merges sample CSVs and reports best fixed temporal region stats.

Example (Colab):

  python run_phase1_equal_budget.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --effective_k 100 --epsilon 1.0 --step_size 0.25 --steps 7 \\
    --batch_size 4 --num_batches 5 --seed 2026 \\
    --out_dir results_phase1_eqk100
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Phase-1 equal-k temporal sensitivity runner")
    p.add_argument("--plif_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--number_layer", type=int, default=4)
    p.add_argument("--init_tau", type=float, default=2.0)
    p.add_argument("--split_by", default="number")
    p.add_argument("--normalization", default="None")
    p.add_argument("--temporal_window_size", type=int, default=5)
    p.add_argument("--effective_k", type=int, default=100)
    p.add_argument("--epsilon", type=float, default=1.0)
    p.add_argument("--step_size", type=float, default=0.25)
    p.add_argument("--steps", type=int, default=7)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--clip_max", default="data")
    p.add_argument("--out_dir", default="results_phase1_eqk")
    p.add_argument(
        "--modes",
        default="early,middle,late,random",
        help="Comma-separated temporal modes",
    )
    p.add_argument(
        "--no_support_only",
        action="store_true",
        help="Allow signed edits off existing support (stronger; Acc may drop more).",
    )
    p.add_argument(
        "--acc_relaxed",
        action="store_true",
        help="Preset for SpikeAttack-like Acc tradeoff: k=2000, steps=7, no_support_only.",
    )
    p.add_argument(
        "--acc_relaxed_hard",
        action="store_true",
        help="Stronger Acc tradeoff: k=5000, steps=10, eps=1.5, step_size=0.35, no_support_only.",
    )
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.acc_relaxed and args.acc_relaxed_hard:
        raise SystemExit("Use only one of --acc_relaxed or --acc_relaxed_hard")
    if args.acc_relaxed_hard:
        args.effective_k = 5000
        args.steps = 10
        args.epsilon = 1.5
        args.step_size = 0.35
        args.no_support_only = True
        print(
            "[acc_relaxed_hard] k=5000 steps=10 eps=1.5 step=0.35 no_support_only=1",
            flush=True,
        )
    elif args.acc_relaxed:
        args.effective_k = 2000
        args.steps = 7
        args.no_support_only = True
        print(
            "[acc_relaxed] effective_k=2000 steps=7 no_support_only=1 "
            "(Acc drop allowed; still sparse temporal, not band_dense)",
            flush=True,
        )
    here = Path(__file__).resolve().parent
    script = here / "attack_plif_temporal_sparse_cifar10dvs.py"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    for mode in modes:
        out_csv = out_dir / "results_{}.csv".format(mode)
        if args.skip_existing and out_csv.is_file():
            print("SKIP", out_csv, flush=True)
            continue
        cmd = [
            sys.executable,
            str(script),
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
            "--temporal_mode",
            mode,
            "--temporal_window_size",
            str(args.temporal_window_size),
            "--budget_mode",
            "effective_count",
            "--effective_k",
            str(args.effective_k),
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
            "--output_csv",
            str(out_csv),
        ]
        if args.no_support_only:
            cmd.append("--no_support_only")
        print("===== MODE {} =====".format(mode), flush=True)
        print(" ".join(cmd), flush=True)
        subprocess.check_call(cmd, cwd=str(here))

    # Merge sample CSVs (same sample_id across modes when seed/order match)
    by_sid = defaultdict(dict)
    for mode in modes:
        path = out_dir / "results_{}_samples.csv".format(mode)
        if not path.is_file():
            print("missing", path)
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sid = int(row["sample_id"])
                by_sid[sid][mode] = row

    merged_path = out_dir / "merged_samples.csv"
    fixed = [m for m in modes if m != "random"]
    fieldnames = [
        "sample_id",
        "label",
        "budget_all_success",
    ]
    for m in modes:
        fieldnames.extend(
            [
                "{}_spike_delta".format(m),
                "{}_achieved_k".format(m),
                "{}_budget_success".format(m),
                "{}_spike_inc_percent".format(m),
            ]
        )
    fieldnames.append("best_fixed_region")

    best_counts = Counter()
    n_tie = 0
    n_rows = 0
    with open(merged_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for sid in sorted(by_sid.keys()):
            block = by_sid[sid]
            if any(m not in block for m in modes):
                continue
            row = {
                "sample_id": sid,
                "label": block[modes[0]]["label"],
                "budget_all_success": int(
                    all(int(block[m]["budget_success"]) == 1 for m in modes)
                ),
            }
            deltas = {}
            for m in modes:
                row["{}_spike_delta".format(m)] = block[m]["spike_delta"]
                row["{}_achieved_k".format(m)] = block[m]["achieved_effective_k"]
                row["{}_budget_success".format(m)] = block[m]["budget_success"]
                row["{}_spike_inc_percent".format(m)] = block[m]["spike_increase_percent"]
                if m in fixed:
                    deltas[m] = float(block[m]["spike_delta"])
            # best among early/middle/late only
            if deltas:
                mx = max(deltas.values())
                winners = [m for m, v in deltas.items() if abs(v - mx) < 1e-9]
                if len(winners) == 1:
                    best = winners[0]
                    best_counts[best] += 1
                else:
                    best = "tie:" + "+".join(winners)
                    n_tie += 1
                row["best_fixed_region"] = best
            else:
                row["best_fixed_region"] = ""
            w.writerow(row)
            n_rows += 1

    print("wrote", merged_path)
    print("--- best fixed temporal region (Early/Middle/Late only) ---")
    print("n_samples:", n_rows, "ties:", n_tie)
    for m in fixed:
        c = best_counts[m]
        print(
            "{} best: {} ({:.1f}%)".format(
                m, c, 100.0 * c / max(n_rows - n_tie, 1)
            )
        )

    # Aggregate table from per-mode AGG rows
    print("--- mode summary (effective modified events) ---")
    print(
        "{:<8} {:>8} {:>10} {:>12} {:>10} {:>14} {:>12}".format(
            "Mode", "N", "BudgOK%", "ModEvents", "AccDrop", "SpikeInc%", "dS/event"
        )
    )
    for mode in modes:
        path = out_dir / "results_{}.csv".format(mode)
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        agg = [r for r in rows if r.get("batch") == "AGG"]
        if not agg:
            continue
        r = agg[0]
        print(
            "{:<8} {:>8} {:>10} {:>12} {:>10} {:>14} {:>12}".format(
                mode,
                r.get("requested_effective_k", ""),
                "{:.1f}".format(100.0 * float(r.get("budget_success_rate", 0.0))),
                "{:.2f}".format(float(r.get("modified_event_count", 0.0))),
                "{:.4f}".format(float(r.get("accuracy_drop", 0.0))),
                "{:.4f}".format(float(r.get("spike_increase_percent", 0.0))),
                "{:.4g}".format(float(r.get("spike_delta_per_modified_event", 0.0))),
            )
        )


if __name__ == "__main__":
    main()
