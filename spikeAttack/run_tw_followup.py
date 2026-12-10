"""
TW-early follow-up (recommended next after smoke):

Phase A ? confirm on n=100, temporal_mode=all:
  objectives: spike_max, tw_early, tw_late

Phase B ? temporal ? objective (n=100):
  modes: early, middle, late, all
  objectives: spike_max, tw_early
  (all?obj may skip if Phase A already wrote the same files and --skip_existing)

Example:

  python run_tw_followup.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --epsilon 1.0 --step_size 0.25 --steps 10 \\
    --batch_size 4 --num_batches 25 --seed 2026 \\
    --out_dir results_tw_followup_n100
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="TW-early n=100 follow-up")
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
    p.add_argument("--epsilon", type=float, default=1.0)
    p.add_argument("--step_size", type=float, default=0.25)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=25)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--clip_max", default="data")
    p.add_argument("--out_dir", default="results_tw_followup_n100")
    p.add_argument(
        "--phase",
        choices=["both", "a", "b"],
        default="both",
        help="a=obj confirm on all; b=band x obj; both=A then B",
    )
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def run_band_dense(args, here: Path, out_dir: Path, temporal_mode: str, objective: str) -> Path:
    tag = "band_dense_{}_{}".format(temporal_mode, objective)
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
        "--temporal_mode",
        temporal_mode,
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
    print("===== {} / {} =====".format(objective, temporal_mode), flush=True)
    subprocess.check_call(cmd, cwd=str(here))
    return out_csv


def read_agg(path: Path, temporal_mode: str, objective: str) -> dict:
    df = pd.read_csv(path)
    agg = df[df["batch"].astype(str) == "AGG"].iloc[0]
    return {
        "objective": objective,
        "temporal_mode": temporal_mode,
        "spike_inc%": float(agg["spike_increase_percent"]),
        "acc_drop": float(agg["accuracy_drop"]),
        "clean_acc": float(agg["clean_accuracy"]),
        "adv_acc": float(agg["adv_accuracy"]),
        "mod_voxels": float(agg["modified_event_count"]),
        "mod_ratio%": float(agg["modified_event_ratio_percent"]),
        "file": path.name,
    }


def write_phase_b(rows: list, out_dir: Path):
    summary = pd.DataFrame(rows)
    gains = []
    for mode in ["early", "middle", "late", "all"]:
        sub = summary[summary.temporal_mode == mode]
        if set(sub.objective) >= {"spike_max", "tw_early"}:
            sm = float(sub.loc[sub.objective == "spike_max", "spike_inc%"].iloc[0])
            te = float(sub.loc[sub.objective == "tw_early", "spike_inc%"].iloc[0])
            gains.append(
                {
                    "temporal_mode": mode,
                    "spike_max_inc": sm,
                    "tw_early_inc": te,
                    "gain_tw_early": te - sm,
                }
            )
    gain_df = pd.DataFrame(gains)
    path = out_dir / "phaseB_band_x_obj_summary.csv"
    summary.to_csv(path, index=False)
    gpath = out_dir / "phaseB_tw_early_gain_by_band.csv"
    gain_df.to_csv(gpath, index=False)
    print("\n=== PHASE B: band x obj ===")
    print(summary.to_string(index=False))
    print("\n=== PHASE B: tw_early gain by band ===")
    print(gain_df.to_string(index=False))
    print("wrote", path)
    print("wrote", gpath)
    return summary, gain_df


def main():
    args = parse_args()
    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_samples = int(args.batch_size) * int(args.num_batches)
    print(
        "TW follow-up: n_samples?{} (bs={} x batches={}) seed={}".format(
            n_samples, args.batch_size, args.num_batches, args.seed
        ),
        flush=True,
    )

    if args.phase in ("both", "a"):
        rows_a = []
        for obj in ["spike_max", "tw_early", "tw_late"]:
            p = run_band_dense(args, here, out_dir, "all", obj)
            rows_a.append(read_agg(p, "all", obj))
        summary_a = pd.DataFrame(rows_a)
        if "spike_max" in set(summary_a["objective"]):
            base = float(
                summary_a.loc[summary_a.objective == "spike_max", "spike_inc%"].iloc[0]
            )
            summary_a["gain_vs_spike_max"] = summary_a["spike_inc%"] - base
        path_a = out_dir / "phaseA_obj_all_summary.csv"
        summary_a.to_csv(path_a, index=False)
        print("\n=== PHASE A: obj @ all (n?{}) ===".format(n_samples))
        print(summary_a.to_string(index=False))
        print("wrote", path_a)

    if args.phase in ("both", "b"):
        rows_b = []
        for mode in ["early", "middle", "late", "all"]:
            for obj in ["spike_max", "tw_early"]:
                p = run_band_dense(args, here, out_dir, mode, obj)
                rows_b.append(read_agg(p, mode, obj))
        write_phase_b(rows_b, out_dir)

    print("\nDone. Paste phaseA_*.csv and phaseB_*.csv tables when finished.")


if __name__ == "__main__":
    main()
