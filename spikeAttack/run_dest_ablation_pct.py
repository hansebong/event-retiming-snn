"""
Destination ablation at fixed active-voxel %% budget.

Compares Fixed-band dest (early / middle / late / random) vs Adaptive
under the same reloc_ratio rho (K_i = round(rho * N_nz,i)).

Purpose: show Adaptive gain is not just "any relocation" / not only
because Late is weak.

Example (CIFAR, rho=10%, n~100):

  python run_dest_ablation_pct.py \\
    --dataset CIFAR10DVS --number_layer 4 \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --reloc_ratio 0.10 --n100 \\
    --out_dir results_cifar_dest_ablation_rho010

Gesture:

  python run_dest_ablation_pct.py \\
    --dataset DVS128Gesture --number_layer 5 \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --reloc_ratio 0.10 --n100 \\
    --out_dir results_gesture_dest_ablation_rho010
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Fixed dest vs Adaptive at reloc_ratio")
    p.add_argument("--plif_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--dataset",
        choices=["CIFAR10DVS", "DVS128Gesture"],
        default="CIFAR10DVS",
    )
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--number_layer", type=int, default=4)
    p.add_argument("--init_tau", type=float, default=2.0)
    p.add_argument("--split_by", default="number")
    p.add_argument("--normalization", default="None")
    p.add_argument("--temporal_window_size", type=int, default=5)
    p.add_argument(
        "--reloc_ratio",
        type=float,
        default=0.10,
        help="Active-voxel fraction (e.g. 0.10 = 10%%)",
    )
    p.add_argument("--epsilon", type=float, default=1.5)
    p.add_argument("--step_size", type=float, default=0.35)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=25)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--n100", action="store_true", help="num_batches=25")
    p.add_argument(
        "--balanced_n100",
        action="store_true",
        help="CIFAR10-DVS only: select 10 test samples per class (n=100).",
    )
    p.add_argument("--smoke", action="store_true", help="num_batches=5")
    p.add_argument(
        "--modes",
        default="early,middle,late,random,adaptive",
        help="Comma list. Fixed bands use dest_policy=band; "
        "adaptive uses dest_policy=adaptive.",
    )
    p.add_argument("--out_dir", default="results_dest_ablation_pct")
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def run_one(args, here: Path, out_dir: Path, mode: str) -> Path:
    mode = mode.strip().lower()
    if mode == "adaptive":
        temporal_mode = "all"
        dest_policy = "adaptive"
        tag = "adaptive"
    else:
        temporal_mode = mode
        dest_policy = "band"
        tag = "band_{}".format(mode)

    out_csv = out_dir / "results_{}.csv".format(tag)
    if args.skip_existing and out_csv.is_file():
        print("SKIP", out_csv, flush=True)
        return out_csv

    cmd = [
        sys.executable,
        str(here / "attack_plif_temporal_sparse_cifar10dvs.py"),
        "--dataset",
        args.dataset,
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
        temporal_mode,
        "--temporal_window_size",
        str(args.temporal_window_size),
        "--budget_mode",
        "active_ratio",
        "--reloc_ratio",
        str(args.reloc_ratio),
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
        "data",
        "--objective",
        "spike_max",
        "--no_support_only",
        "--output_csv",
        str(out_csv),
    ]
    if args.balanced_n100:
        cmd.extend(["--balanced_per_class", "10"])
    print(
        "===== {} (dest_policy={}, temporal={}, rho={}) =====".format(
            tag, dest_policy, temporal_mode, args.reloc_ratio
        ),
        flush=True,
    )
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(here))
    return out_csv


def main():
    args = parse_args()
    if args.n100 or args.balanced_n100:
        args.num_batches = 25
    if args.smoke:
        args.num_batches = 5

    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        "Dest ablation: dataset={} rho={:.4f} ({:.2f}%% of N_nz) "
        "steps={} eps={} step={}".format(
            args.dataset,
            args.reloc_ratio,
            100.0 * args.reloc_ratio,
            args.steps,
            args.epsilon,
            args.step_size,
        ),
        flush=True,
    )

    rows = []
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for mode in modes:
        path = run_one(args, here, out_dir, mode)
        df = pd.read_csv(path)
        agg = df[df["batch"].astype(str) == "AGG"].iloc[0]
        tag = "adaptive" if mode == "adaptive" else "band_{}".format(mode)
        rows.append(
            {
                "tag": tag,
                "mode": mode,
                "reloc_ratio": float(args.reloc_ratio),
                "spike_increase_percent": float(agg["spike_increase_percent"]),
                "accuracy_drop": float(agg["accuracy_drop"]),
                "n_relocated_mean": float(agg.get("n_relocated_mean", float("nan"))),
                "relocation_voxel_ratio_percent": float(
                    agg.get("relocation_voxel_ratio_percent", float("nan"))
                ),
                "relocation_mass_ratio_percent": float(
                    agg.get("relocation_mass_ratio_percent", float("nan"))
                ),
                "requested_effective_k_mean": float(
                    agg.get(
                        "requested_effective_k_mean",
                        agg.get("requested_effective_k", float("nan")),
                    )
                ),
            }
        )

    summary = pd.DataFrame(rows)
    if "adaptive" in set(summary["mode"]):
        base = float(
            summary.loc[summary["mode"] == "adaptive", "spike_increase_percent"].iloc[0]
        )
        summary["gain_vs_adaptive_pp"] = (
            summary["spike_increase_percent"] - base
        )

    out_csv = out_dir / "dest_ablation_summary.csv"
    summary.to_csv(out_csv, index=False)
    print("\n=== DEST ABLATION SUMMARY (rho={}) ===".format(args.reloc_ratio))
    print(summary.to_string(index=False))
    print("wrote", out_csv)

    if "adaptive" in set(summary["mode"]):
        adap = float(
            summary.loc[summary["mode"] == "adaptive", "spike_increase_percent"].iloc[0]
        )
        print("\nAdaptive Spike? = {:.4f}%".format(adap))
        for _, r in summary.iterrows():
            if r["mode"] == "adaptive":
                continue
            print(
                "  Adaptive - {:8s}: {:+.4f} %p".format(
                    r["mode"], adap - float(r["spike_increase_percent"])
                )
            )


if __name__ == "__main__":
    main()
