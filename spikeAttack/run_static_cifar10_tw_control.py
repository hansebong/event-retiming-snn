"""
Static CIFAR-10 VGG11 control: SpikeMax vs TW-early (same attack, only objective changes).

Reuses existing layerwise_spikeattack_analysis.py + PGD/FGSM SpikeAttack path.
Does NOT invent a new attack; does NOT use PLIF/DVS code for the static run.

Example (full):

  python run_static_cifar10_tw_control.py \\
    --data_root $DATA_ROOT \\
    --source_ckpt $CKPT --target_ckpt $CKPT \\
    --objectives spike_max,tw_early \\
    --tw_gamma 5 \\
    --attack pgd --epsilon 8 --eps_iter 2 --pgd_steps 7 \\
    --batch_size 32 --num_batches 20 --seed 2026 \\
    --dvs_spikemax 28.8 --dvs_tw_gamma5 38.0 \\
    --out_dir results_static_tw_control

Fast smoke (~10x fewer PGD forwards than default 20x7):

  python run_static_cifar10_tw_control.py \\
    --data_root $DATA_ROOT --source_ckpt $CKPT --target_ckpt $CKPT \\
    --smoke --skip_existing --tw_gamma 5 \\
    --out_dir results_static_tw_control_smoke
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(
        description="Static CIFAR-10 TW-early control vs SpikeMax"
    )
    p.add_argument("--data_root", required=True)
    p.add_argument("--source_ckpt", default="")
    p.add_argument("--target_ckpt", default="")
    p.add_argument("--arch", default="VGG11")
    p.add_argument("--dataset", default="CIFAR10")
    p.add_argument("--attack", default="pgd", choices=["fgsm", "pgd", "sparse"])
    # Defaults match layerwise_spikeattack_analysis.py
    p.add_argument("--epsilon", type=int, default=8)
    p.add_argument("--eps_iter", type=int, default=2)
    p.add_argument("--pgd_steps", type=int, default=7)
    p.add_argument("--rand_init", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_batches", type=int, default=20)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--objectives", default="spike_max,tw_early")
    p.add_argument(
        "--tw_gamma",
        type=float,
        default=5.0,
        help="Used for tw_early runs (ignored for spike_max).",
    )
    p.add_argument(
        "--also_gamma1",
        action="store_true",
        help="Also run tw_early with gamma=1 sanity/compare.",
    )
    p.add_argument(
        "--also_gamma0",
        action="store_true",
        help="Also run tw_early gamma=0 (~SpikeMax weights) sanity check.",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Fast preset: num_batches=2, pgd_steps=3, skip timestep CSV (Gain direction only).",
    )
    p.add_argument(
        "--within_hour",
        action="store_true",
        help="Main-run preset aiming <1h on Colab GPU: num_batches=5, pgd_steps=7, no_timestep.",
    )
    p.add_argument(
        "--no_timestep",
        action="store_true",
        help="Skip --save_timestep_spikes / timestep CSV (faster; metrics+layers still saved).",
    )
    p.add_argument("--dvs_spikemax", type=float, default=None)
    p.add_argument("--dvs_tw_gamma5", type=float, default=None)
    p.add_argument("--out_dir", default="results_static_tw_control")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--mean", default="")
    p.add_argument("--std", default="")
    return p.parse_args()


def run_one(args, here: Path, out_dir: Path, objective: str, tw_gamma: float) -> Path:
    tag = "{}_g{}".format(objective, str(tw_gamma).replace(".", "p"))
    if objective == "spike_max":
        tag = "spike_max"
    metrics = out_dir / "metrics_{}.csv".format(tag)
    layer_csv = out_dir / "layers_{}.csv".format(tag)
    ts_csv = out_dir / "timestep_{}.csv".format(tag)
    if args.skip_existing and metrics.is_file():
        print("SKIP", metrics, flush=True)
        return metrics

    cmd = [
        sys.executable,
        str(here / "layerwise_spikeattack_analysis.py"),
        "--dataset",
        args.dataset,
        "--arch",
        args.arch,
        "--data_root",
        args.data_root,
        "--attack",
        args.attack,
        "--objective",
        objective,
        "--tw_gamma",
        str(tw_gamma),
        "--spike_form",
        "eq7",
        "--epsilon",
        str(args.epsilon),
        "--eps_iter",
        str(args.eps_iter),
        "--pgd_steps",
        str(args.pgd_steps),
        "--rand_init",
        str(args.rand_init),
        "--batch_size",
        str(args.batch_size),
        "--num_batches",
        str(args.num_batches),
        "--seed",
        str(args.seed),
        "--out_csv",
        str(layer_csv),
        "--metrics_csv",
        str(metrics),
    ]
    if not args.no_timestep:
        cmd.extend(
            [
                "--timestep_out_csv",
                str(ts_csv),
                "--save_timestep_spikes",
            ]
        )
    if args.source_ckpt:
        cmd.extend(["--source_ckpt", args.source_ckpt])
    if args.target_ckpt:
        cmd.extend(["--target_ckpt", args.target_ckpt])
    if args.mean:
        cmd.extend(["--mean", args.mean])
    if args.std:
        cmd.extend(["--std", args.std])

    print("===== objective={} tw_gamma={} =====".format(objective, tw_gamma), flush=True)
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(here))
    return metrics


def main():
    args = parse_args()
    if args.smoke and args.within_hour:
        raise SystemExit("Use only one of --smoke or --within_hour")
    if args.smoke:
        args.num_batches = 2
        args.pgd_steps = 3
        args.no_timestep = True
        print(
            "[smoke] num_batches=2 pgd_steps=3 no_timestep=1 (Gain direction only)",
            flush=True,
        )
    elif args.within_hour:
        args.num_batches = 5
        args.pgd_steps = 7
        args.no_timestep = True
        print(
            "[within_hour] num_batches=5 pgd_steps=7 no_timestep=1 "
            "(~160 samples; same eps/steps as default attack)",
            flush=True,
        )
    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    objs = [o.strip() for o in args.objectives.split(",") if o.strip()]
    for obj in objs:
        if obj == "spike_max":
            jobs.append(("spike_max", 0.0))
        elif obj == "tw_early":
            jobs.append(("tw_early", float(args.tw_gamma)))
        else:
            raise SystemExit("unsupported objective in runner: {}".format(obj))
    if args.also_gamma1:
        jobs.append(("tw_early", 1.0))
    if args.also_gamma0:
        jobs.append(("tw_early", 0.0))

    # de-dup while preserving order
    seen = set()
    uniq = []
    for j in jobs:
        if j not in seen:
            seen.add(j)
            uniq.append(j)

    rows = []
    for objective, gamma in uniq:
        metrics_path = run_one(args, here, out_dir, objective, gamma)
        df = pd.read_csv(metrics_path)
        rows.append(df.iloc[0].to_dict())

    summary = pd.DataFrame(rows)
    summary_path = out_dir / "static_tw_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n=== STATIC TW CONTROL SUMMARY ===")
    cols = [
        c
        for c in [
            "objective",
            "tw_gamma",
            "clean_accuracy",
            "adv_accuracy",
            "accuracy_drop",
            "clean_total_spikes",
            "adv_total_spikes",
            "spike_increase_percent",
            "timesteps",
        ]
        if c in summary.columns
    ]
    print(summary[cols].to_string(index=False))
    print("wrote", summary_path)

    # Gain_static
    sm = summary[summary["objective"] == "spike_max"]
    tw5 = summary[
        (summary["objective"] == "tw_early")
        & (summary["tw_gamma"].astype(float) == float(args.tw_gamma))
    ]
    if len(sm) == 1 and len(tw5) == 1:
        sm_inc = float(sm["spike_increase_percent"].iloc[0])
        tw_inc = float(tw5["spike_increase_percent"].iloc[0])
        gain_static = tw_inc - sm_inc
        print("\n--- Gain (percentage points) ---")
        print("SpikeMax spike increase = {:.6f}%".format(sm_inc))
        print(
            "TW-early ?={} spike increase = {:.6f}%".format(args.tw_gamma, tw_inc)
        )
        print("Gain_static = {:.6f} percentage points".format(gain_static))

        if args.dvs_spikemax is not None and args.dvs_tw_gamma5 is not None:
            gain_dvs = float(args.dvs_tw_gamma5) - float(args.dvs_spikemax)
            gap = gain_dvs - gain_static
            print("Gain_DVS (user-provided) = {:.6f} percentage points".format(gain_dvs))
            print(
                "Temporal-specific gain gap (Gain_DVS - Gain_static) = {:.6f} %p".format(
                    gap
                )
            )
            with open(out_dir / "gain_compare.txt", "w", encoding="utf-8") as f:
                f.write("SpikeMax_static={:.6f}\n".format(sm_inc))
                f.write("TW_gamma{}_static={:.6f}\n".format(args.tw_gamma, tw_inc))
                f.write("Gain_static={:.6f}\n".format(gain_static))
                f.write("SpikeMax_DVS={:.6f}\n".format(float(args.dvs_spikemax)))
                f.write("TW_gamma5_DVS={:.6f}\n".format(float(args.dvs_tw_gamma5)))
                f.write("Gain_DVS={:.6f}\n".format(gain_dvs))
                f.write("Gain_gap_DVS_minus_static={:.6f}\n".format(gap))

    # Copy convenience names
    # static_tw_timestep / layers already stored per-tag; write an index
    index_rows = []
    for objective, gamma in uniq:
        tag = (
            "spike_max"
            if objective == "spike_max"
            else "{}_g{}".format(objective, str(gamma).replace(".", "p"))
        )
        index_rows.append(
            {
                "objective": objective,
                "tw_gamma": gamma,
                "metrics": "metrics_{}.csv".format(tag),
                "layers": "layers_{}.csv".format(tag),
                "timestep": "timestep_{}.csv".format(tag),
            }
        )
    pd.DataFrame(index_rows).to_csv(out_dir / "static_tw_file_index.csv", index=False)
    print("wrote", out_dir / "static_tw_file_index.csv")
    print(
        "\nNote: This is a control experiment across architectures "
        "(VGG11 static vs PLIF DVS). Do not claim neuromorphic-specificity "
        "from this alone."
    )


if __name__ == "__main__":
    main()
