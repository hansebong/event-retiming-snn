"""
Sharpen TW-early: sweep tw_gamma and optional early cutoff.

w_t = ((T-t)/T)^gamma
optional: zero weights for t >= cutoff

Also runs spike_max baseline (gain reference).

Example:

  python run_tw_early_gamma_sweep.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --gamma_list 1,2,3,5 \\
    --cutoff_list 0,5 \\
    --batch_size 4 --num_batches 10 --seed 2026 \\
    --out_dir results_tw_gamma_smoke
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="TW-early gamma/cutoff sweep")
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
    p.add_argument("--gamma_list", default="1,2,3,5")
    p.add_argument(
        "--cutoff_list",
        default="0",
        help="0 = no cutoff; e.g. 0,5 means full + first-5-only",
    )
    p.add_argument("--out_dir", default="results_tw_gamma_sweep")
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def run_one(
    args, here: Path, out_dir: Path, objective: str, gamma: float, cutoff: int, tag: str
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
        "--tw_gamma",
        str(gamma),
        "--tw_early_cutoff",
        str(cutoff),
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
    print(
        "===== {} gamma={} cutoff={} =====".format(objective, gamma, cutoff),
        flush=True,
    )
    subprocess.check_call(cmd, cwd=str(here))
    return out_csv


def read_agg(path: Path, objective: str, gamma: float, cutoff: int) -> dict:
    df = pd.read_csv(path)
    agg = df[df["batch"].astype(str) == "AGG"].iloc[0]
    return {
        "objective": objective,
        "tw_gamma": float(gamma),
        "tw_early_cutoff": int(cutoff),
        "spike_inc%": float(agg["spike_increase_percent"]),
        "acc_drop": float(agg["accuracy_drop"]),
        "adv_acc": float(agg["adv_accuracy"]),
        "mod_ratio%": float(agg["modified_event_ratio_percent"]),
        "file": path.name,
    }


def main():
    args = parse_args()
    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gammas = [float(x.strip()) for x in args.gamma_list.split(",") if x.strip()]
    cutoffs = [int(x.strip()) for x in args.cutoff_list.split(",") if x.strip()]

    rows = []
    # baseline
    p = run_one(args, here, out_dir, "spike_max", 1.0, 0, "spike_max")
    rows.append(read_agg(p, "spike_max", 1.0, 0))

    for cut in cutoffs:
        for g in gammas:
            tag = "tw_early_g{}_c{}".format(str(g).replace(".", "p"), cut)
            p = run_one(args, here, out_dir, "tw_early", g, cut, tag)
            rows.append(read_agg(p, "tw_early", g, cut))

    summary = pd.DataFrame(rows)
    base = float(summary.loc[summary.objective == "spike_max", "spike_inc%"].iloc[0])
    summary["gain_vs_spike_max"] = summary["spike_inc%"] - base
    # also vs linear tw_early gamma=1 cutoff=0 if present
    lin = summary[
        (summary.objective == "tw_early")
        & (summary.tw_gamma == 1.0)
        & (summary.tw_early_cutoff == 0)
    ]
    if len(lin) == 1:
        te = float(lin["spike_inc%"].iloc[0])
        summary["gain_vs_tw_early_g1"] = summary["spike_inc%"] - te

    out = out_dir / "tw_gamma_summary.csv"
    summary.to_csv(out, index=False)
    print("\n=== TW-EARLY GAMMA SWEEP ===")
    print(summary.to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
