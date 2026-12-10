"""
DVS128 Gesture ? same suite as CIFAR Phase-3, budgets in active-voxel %.

Budget (only mode used here):
  rho in {0.01, 0.04, 0.08}  ==  1% / 4% / 8% of N_nz
  K_i = max(1, round(rho * N_nz,i)) per sample

Pipeline:
  1) validate_only
  2) input_stats_only  (expected K_mean per rho)
  3) Late vs Adaptive for each rho

Colab:
  python run_gesture_same_experiments.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --n100 --out_root results_gesture_pct_n100
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(
        description="Gesture Late vs Adaptive at active-voxel %% budgets"
    )
    p.add_argument("--plif_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument(
        "--number_layer",
        type=int,
        default=5,
        help="Gesture PLIF ckpt is typically L=5",
    )
    p.add_argument("--init_tau", type=float, default=2.0)
    p.add_argument("--split_by", default="number")
    p.add_argument("--normalization", default="None")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=25)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--n100", action="store_true", help="num_batches=25")
    p.add_argument("--smoke", action="store_true", help="num_batches=5")
    p.add_argument("--out_root", default="results_gesture_pct")
    p.add_argument(
        "--ratios",
        "--rations",
        dest="ratios",
        default="0.01,0.04,0.08",
        help="Budget list as fraction of N_nz. "
        "Example: --ratios 0.01,0.02  means 1%% and 2%%. "
        "(--rations is an alias)",
    )
    p.add_argument(
        "--pct",
        default="",
        help="Same as --ratios but in percent units. "
        "Example: --pct 1,2  == --ratios 0.01,0.02",
    )
    p.add_argument("--skip_validate", action="store_true")
    p.add_argument("--skip_scale_input", action="store_true")
    p.add_argument("--skip_full", action="store_true")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument(
        "--only_rho004",
        action="store_true",
        help="Only 4%% budget (faster check)",
    )
    return p.parse_args()


def _pct_to_ratios(pct_str: str) -> str:
    vals = []
    for x in str(pct_str).split(","):
        x = x.strip()
        if not x:
            continue
        vals.append("{:.10g}".format(float(x) / 100.0))
    return ",".join(vals)


def main():
    args = parse_args()
    if args.n100:
        args.num_batches = 25
    if args.smoke:
        args.num_batches = 5
    if str(getattr(args, "pct", "") or "").strip():
        args.ratios = _pct_to_ratios(args.pct)
    if args.only_rho004:
        args.ratios = "0.04"

    here = Path(__file__).resolve().parent
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print(
        "Gesture %% budgets: rho={}  (K_i = round(rho * N_nz,i))".format(args.ratios),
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
        print("===== 1) validate_only =====", flush=True)
        print(" ".join(cmd), flush=True)
        subprocess.check_call(cmd, cwd=str(here))

    if not args.skip_scale_input:
        cmd = [
            sys.executable,
            str(here / "run_measure_reloc_scale.py"),
            *common,
            "--input_stats_only",
            "--ratios",
            args.ratios,
            "--ks",
            "",
            "--out_dir",
            str(out_root / "scale_input"),
        ]
        print("===== 2) input_stats_only (%% -> expected K_mean) =====", flush=True)
        print(" ".join(cmd), flush=True)
        subprocess.check_call(cmd, cwd=str(here))

    if not args.skip_full:
        cmd = [
            sys.executable,
            str(here / "run_measure_reloc_scale.py"),
            *common,
            "--full",
            "--ratios",
            args.ratios,
            "--ks",
            "",
            "--out_dir",
            str(out_root / "scale_full"),
        ]
        if args.skip_existing:
            cmd.append("--skip_existing")
        print(
            "===== 3) Late vs Adaptive @ rho={} =====".format(args.ratios),
            flush=True,
        )
        print(" ".join(cmd), flush=True)
        subprocess.check_call(cmd, cwd=str(here))

    print("\nDONE. Outputs under:", out_root.resolve())
    print("  scale_input/input_scale_K_over_Nz.csv")
    print("  scale_full/reloc_scale_summary.csv")
    print("  scale_full/reloc_scale_summary.md")


if __name__ == "__main__":
    main()
