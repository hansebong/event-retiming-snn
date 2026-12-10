"""
Compare attack objectives on unlocked band_dense (SpikeMax vs TW).

Keeps attack settings fixed; only --objective changes.
Eval metric is always total spike count increase (not the TW score).

Example:

  python run_obj_tw_compare.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --epsilon 1.0 --step_size 0.25 --steps 10 \\
    --batch_size 4 --num_batches 10 --seed 2026 \\
    --temporal_mode all \\
    --objectives spike_max,tw_early,tw_late \\
    --out_dir results_obj_tw_compare_all
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="SpikeMax vs TW objective compare")
    p.add_argument("--plif_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--number_layer", type=int, default=4)
    p.add_argument("--init_tau", type=float, default=2.0)
    p.add_argument("--split_by", default="number")
    p.add_argument("--normalization", default="None")
    p.add_argument("--temporal_mode", default="all",
                   choices=["all", "early", "middle", "late", "random"])
    p.add_argument("--temporal_window_size", type=int, default=5)
    p.add_argument("--epsilon", type=float, default=1.0)
    p.add_argument("--step_size", type=float, default=0.25)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--clip_max", default="data")
    p.add_argument("--out_dir", default="results_obj_tw_compare")
    p.add_argument(
        "--objectives",
        default="spike_max,tw_early,tw_late",
        help="Comma-separated: spike_max,tw_early,tw_late",
    )
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def run_one(args, here: Path, out_dir: Path, objective: str) -> Path:
    tag = "band_dense_{}_{}".format(args.temporal_mode, objective)
    out_csv = out_dir / "results_{}.csv".format(tag)
    if args.skip_existing and out_csv.is_file():
        print("SKIP", out_csv)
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
    print("===== obj={} temporal={} =====".format(objective, args.temporal_mode), flush=True)
    subprocess.check_call(cmd, cwd=str(here))
    return out_csv


def main():
    args = parse_args()
    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    objectives = [o.strip() for o in args.objectives.split(",") if o.strip()]

    rows = []
    for obj in objectives:
        path = run_one(args, here, out_dir, obj)
        df = pd.read_csv(path)
        agg = df[df["batch"].astype(str) == "AGG"].iloc[0]
        rows.append(
            {
                "objective": obj,
                "temporal_mode": args.temporal_mode,
                "spike_inc%": float(agg["spike_increase_percent"]),
                "acc_drop": float(agg["accuracy_drop"]),
                "clean_acc": float(agg["clean_accuracy"]),
                "adv_acc": float(agg["adv_accuracy"]),
                "mod_voxels": float(agg["modified_event_count"]),
                "mod_ratio%": float(agg["modified_event_ratio_percent"]),
            }
        )

    summary = pd.DataFrame(rows)
    if "spike_max" in set(summary["objective"]):
        base = float(summary.loc[summary.objective == "spike_max", "spike_inc%"].iloc[0])
        summary["gain_vs_spike_max"] = summary["spike_inc%"] - base
    out = out_dir / "obj_summary.csv"
    summary.to_csv(out, index=False)
    print("\n=== OBJECTIVE COMPARE ===")
    print(summary.to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
