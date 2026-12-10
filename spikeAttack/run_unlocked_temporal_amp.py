"""
Unlocked-amp temporal SpikeAttack on CIFAR10-DVS + PLIF.

Acc drop is allowed. Compares temporal bands with band_dense PGD SpikeMax
(and optional inject relocation).

Main claim kept: attack only (or primarily) through temporal structure.
Difference vs old sparse Phase-1/2: no tiny L0 k, --no_support_only, larger eps.

Example:

  python run_unlocked_temporal_amp.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --epsilon 1.0 --step_size 0.25 --steps 10 \\
    --batch_size 4 --num_batches 10 --seed 2026 \\
    --modes all,early,middle,late \\
    --out_dir results_unlocked_band_dense
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Unlocked temporal amp (band_dense)")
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
    p.add_argument("--num_batches", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--clip_max", default="data")
    p.add_argument("--out_dir", default="results_unlocked_band_dense")
    p.add_argument("--modes", default="all,early,middle,late")
    p.add_argument(
        "--also_inject",
        action="store_true",
        help="Also run relocation inject at k=5000 for E/M/L",
    )
    p.add_argument("--inject_k", type=int, default=5000)
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def run_band_dense(args, here: Path, out_dir: Path, temporal_mode: str):
    tag = "band_dense_{}".format(temporal_mode)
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
    print("===== band_dense / {} =====".format(temporal_mode), flush=True)
    subprocess.check_call(cmd, cwd=str(here))
    return out_csv


def run_inject(args, here: Path, out_dir: Path, temporal_mode: str):
    tag = "inject_{}".format(temporal_mode)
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
        "relocation",
        "--reloc_mode",
        "inject",
        "--temporal_mode",
        temporal_mode,
        "--temporal_window_size",
        str(args.temporal_window_size),
        "--budget_mode",
        "effective_count",
        "--effective_k",
        str(args.inject_k),
        "--epsilon",
        str(args.epsilon),
        "--step_size",
        str(args.step_size),
        "--steps",
        str(max(args.steps, 3)),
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
    print("===== inject k={} / {} =====".format(args.inject_k, temporal_mode), flush=True)
    subprocess.check_call(cmd, cwd=str(here))
    return out_csv


def read_agg(path: Path) -> dict:
    df = pd.read_csv(path)
    agg = df[df["batch"].astype(str) == "AGG"].iloc[0]
    return {
        "file": path.name,
        "attack_mode": agg.get("attack_mode", ""),
        "temporal_mode": agg.get("temporal_mode", ""),
        "reloc_mode": agg.get("reloc_mode", ""),
        "spike_inc%": float(agg["spike_increase_percent"]),
        "acc_drop": float(agg["accuracy_drop"]),
        "clean_acc": float(agg["clean_accuracy"]),
        "adv_acc": float(agg["adv_accuracy"]),
        "mod_voxels": float(agg["modified_event_count"]),
        "mod_ratio%": float(agg["modified_event_ratio_percent"]),
    }


def main():
    args = parse_args()
    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    rows = []
    for tm in modes:
        p = run_band_dense(args, here, out_dir, tm)
        rows.append(read_agg(p))

    if args.also_inject:
        for tm in modes:
            if tm == "all":
                continue
            p = run_inject(args, here, out_dir, tm)
            rows.append(read_agg(p))

    summary = pd.DataFrame(rows)
    out = out_dir / "unlocked_summary.csv"
    summary.to_csv(out, index=False)
    print("\n=== UNLOCKED AMP SUMMARY ===")
    print(summary.to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
