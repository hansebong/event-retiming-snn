"""
Phase-2 smoke A/B: amplitude vs temporal relocation (same seed / samples / k).

For each temporal destination band in --modes, runs:
  - attack_mode=amplitude  (Phase-1 in-band strengthen)
  - attack_mode=relocation (move mass into that band)

Budget:
  amplitude  : effective_k = #changed voxels
  relocation : effective_k = #relocation moves

Example:

  python run_phase2_relocation_ab.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --effective_k 500 --epsilon 1.0 --step_size 0.25 --steps 3 \\
    --batch_size 4 --num_batches 10 --seed 2026 \\
    --modes early,middle,late \\
    --out_dir results_phase2_reloc_ab_k500
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Phase-2 amplitude vs relocation A/B")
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
    p.add_argument("--effective_k", type=int, default=500)
    p.add_argument("--epsilon", type=float, default=1.0)
    p.add_argument("--step_size", type=float, default=0.25)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--clip_max", default="data")
    p.add_argument("--out_dir", default="results_phase2_reloc_ab")
    p.add_argument("--modes", default="early,middle,late")
    p.add_argument(
        "--attack_modes",
        default="amplitude,relocation",
        help="Comma-separated: amplitude,relocation",
    )
    p.add_argument(
        "--no_support_only",
        action="store_true",
        help="Allow signed edits off existing support (stronger; Acc may drop more).",
    )
    p.add_argument(
        "--acc_relaxed",
        action="store_true",
        help="Preset: k=2000, steps=7, no_support_only (Acc drop allowed; still move reloc).",
    )
    p.add_argument(
        "--acc_relaxed_hard",
        action="store_true",
        help="Stronger: k=5000, steps=10, eps=1.5, step_size=0.35, no_support_only.",
    )
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def run_one(args, here: Path, out_dir: Path, attack_mode: str, temporal_mode: str):
    tag = "{}_{}".format(attack_mode, temporal_mode)
    out_csv = out_dir / "results_{}.csv".format(tag)
    if args.skip_existing and out_csv.is_file():
        print("SKIP existing {}".format(out_csv))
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
        attack_mode,
        "--temporal_mode",
        temporal_mode,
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
    print("===== {} / {} =====".format(attack_mode, temporal_mode), flush=True)
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(here))
    return out_csv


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
            "(Acc drop allowed; amplitude vs move relocation)",
            flush=True,
        )
    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    temporal_modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    attack_modes = [m.strip() for m in args.attack_modes.split(",") if m.strip()]

    rows = []
    for am in attack_modes:
        for tm in temporal_modes:
            path = run_one(args, here, out_dir, am, tm)
            df = pd.read_csv(path)
            agg = df[df["batch"].astype(str) == "AGG"].iloc[0]
            rows.append(
                {
                    "attack_mode": am,
                    "temporal_mode": tm,
                    "spike_increase_percent": float(agg["spike_increase_percent"]),
                    "accuracy_drop": float(agg["accuracy_drop"]),
                    "modified_event_count": float(agg["modified_event_count"]),
                    "achieved_effective_k_mean": float(
                        agg.get("achieved_effective_k_mean", agg["modified_event_count"])
                    ),
                    "budget_success_rate": float(agg.get("budget_success_rate", 0.0)),
                    "n_relocated_mean": float(agg.get("n_relocated_mean", 0.0)),
                    "mean_temporal_distance_mean": float(
                        agg.get("mean_temporal_distance_mean", 0.0)
                    ),
                    "spike_delta_per_modified_event": float(
                        agg.get("spike_delta_per_modified_event", 0.0)
                    ),
                }
            )

    summary = pd.DataFrame(rows)
    out_sum = out_dir / "ab_summary.csv"
    summary.to_csv(out_sum, index=False)
    print("\n=== A/B SUMMARY ===")
    print(summary.to_string(index=False))
    print("wrote", out_sum)

    # paired gain: relocation - amplitude per temporal_mode
    if "amplitude" in attack_modes and "relocation" in attack_modes:
        gain_path = out_dir / "ab_gain.csv"
        gains = []
        for tm in temporal_modes:
            a = summary[(summary.attack_mode == "amplitude") & (summary.temporal_mode == tm)]
            r = summary[(summary.attack_mode == "relocation") & (summary.temporal_mode == tm)]
            if len(a) != 1 or len(r) != 1:
                continue
            arow, rrow = a.iloc[0], r.iloc[0]
            gains.append(
                {
                    "temporal_mode": tm,
                    "amp_spike_inc": arow["spike_increase_percent"],
                    "reloc_spike_inc": rrow["spike_increase_percent"],
                    "spike_inc_gain": rrow["spike_increase_percent"]
                    - arow["spike_increase_percent"],
                    "amp_acc_drop": arow["accuracy_drop"],
                    "reloc_acc_drop": rrow["accuracy_drop"],
                    "reloc_n_moves": rrow["n_relocated_mean"],
                    "reloc_voxels": rrow["modified_event_count"],
                    "amp_voxels": arow["modified_event_count"],
                }
            )
        gdf = pd.DataFrame(gains)
        gdf.to_csv(gain_path, index=False)
        print("\n=== RELOCATION GAIN vs AMPLITUDE ===")
        print(gdf.to_string(index=False))
        print("wrote", gain_path)


if __name__ == "__main__":
    main()
