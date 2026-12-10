"""
Phase-3: Fixed-band relocation vs Adaptive destination relocation.

Same k / seed / samples. Compares:
  - band + early / middle / late  (Phase-2 style fixed dest)
  - adaptive                      (per-event t_dst* = argmax_t (g_dst - g_src))

Example (smoke):

  python run_phase3_adaptive_reloc.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --acc_relaxed_hard --num_batches 10 \\
    --out_dir results_phase3_adaptive_smoke

Example (n=100 confirm, Late vs Adaptive + sample-wise):

  python run_phase3_adaptive_reloc.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --acc_relaxed_hard --n100 --fixed_modes late \\
    --out_dir results_phase3_adaptive_n100_late
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Phase-3 fixed vs adaptive destination reloc")
    p.add_argument("--plif_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--dataset",
        choices=["CIFAR10DVS", "DVS128Gesture"],
        default="CIFAR10DVS",
        help="Neuromorphic dataset (must match checkpoint)",
    )
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--number_layer", type=int, default=4)
    p.add_argument("--init_tau", type=float, default=2.0)
    p.add_argument("--split_by", default="number")
    p.add_argument("--normalization", default="None")
    p.add_argument("--temporal_window_size", type=int, default=5)
    p.add_argument("--effective_k", type=int, default=5000)
    p.add_argument(
        "--reloc_ratio",
        type=float,
        default=0.0,
        help="If >0: budget_mode=active_ratio, K_i=round(rho*N_nz,i). "
        "Overrides absolute --effective_k for relocation.",
    )
    p.add_argument("--epsilon", type=float, default=1.5)
    p.add_argument("--step_size", type=float, default=0.35)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--clip_max", default="data")
    p.add_argument("--out_dir", default="results_phase3_adaptive")
    p.add_argument(
        "--fixed_modes",
        default="early,middle,late",
        help="Fixed-band dest modes to compare against adaptive",
    )
    p.add_argument("--no_support_only", action="store_true", default=True)
    p.add_argument("--support_only", action="store_true", help="Force support_only ON")
    p.add_argument(
        "--acc_relaxed_hard",
        action="store_true",
        help="Force k=5000, steps=10, eps=1.5, step=0.35, no_support_only",
    )
    p.add_argument(
        "--push_amp",
        action="store_true",
        help="Stronger shared budget (Late & Adaptive same): "
        "k=10000, steps=15, eps=2.5, step=0.5, no_support_only. Acc may drop.",
    )
    p.add_argument(
        "--k1000",
        action="store_true",
        help="Robustness point: k=1000, steps=10, eps=1.5, step=0.35, no_support_only.",
    )
    p.add_argument(
        "--n100",
        action="store_true",
        help="Confirm preset: num_batches=25 (n=100 with batch_size=4)",
    )
    p.add_argument(
        "--also_tw",
        action="store_true",
        help="After SpikeMax jobs, also run adaptive + tw_early (tw_gamma).",
    )
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--objective", default="spike_max")
    p.add_argument("--tw_gamma", type=float, default=5.0)
    return p.parse_args()


def run_one(
    args,
    here: Path,
    out_dir: Path,
    *,
    temporal_mode: str,
    dest_policy: str,
    tag: str,
    objective: str,
    tw_gamma: float,
):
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
        *(
            [
                "--budget_mode",
                "active_ratio",
                "--reloc_ratio",
                str(args.reloc_ratio),
            ]
            if float(getattr(args, "reloc_ratio", 0.0) or 0.0) > 0
            else [
                "--budget_mode",
                "effective_count",
                "--effective_k",
                str(args.effective_k),
            ]
        ),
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
        "--objective",
        objective,
        "--tw_gamma",
        str(tw_gamma),
        "--output_csv",
        str(out_csv),
    ]
    if not args.support_only:
        cmd.append("--no_support_only")

    print(
        "===== {} (dest_policy={}, temporal_mode={}, obj={}) =====".format(
            tag, dest_policy, temporal_mode, objective
        ),
        flush=True,
    )
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(here))
    return out_csv


def agg_row(path: Path, tag: str, policy: str, tm: str, objective: str, tw_gamma: float):
    df = pd.read_csv(path)
    agg = df[df["batch"].astype(str) == "AGG"].iloc[0]
    n_reloc = float(agg.get("n_relocated_mean", 0.0))
    spike_inc = float(agg["spike_increase_percent"])
    spike_delta = float(agg["spike_delta"]) if "spike_delta" in agg.index else 0.0
    return {
        "tag": tag,
        "dest_policy": policy,
        "temporal_mode": tm,
        "objective": objective,
        "tw_gamma": tw_gamma if objective != "spike_max" else 0.0,
        "spike_increase_percent": spike_inc,
        "accuracy_drop": float(agg["accuracy_drop"]),
        "modified_event_count": float(agg["modified_event_count"]),
        "n_relocated_mean": n_reloc,
        "active_voxel_count_mean": float(agg.get("active_voxel_count_mean", float("nan"))),
        "total_input_mass_mean": float(agg.get("total_input_mass_mean", float("nan"))),
        "relocated_mass_mean": float(agg.get("relocated_mass_mean", float("nan"))),
        "relocation_voxel_ratio_percent": float(
            agg.get("relocation_voxel_ratio_percent", float("nan"))
        ),
        "relocation_mass_ratio_percent": float(
            agg.get("relocation_mass_ratio_percent", float("nan"))
        ),
        "mean_temporal_distance_mean": float(
            agg.get("mean_temporal_distance_mean", 0.0)
        ),
        "budget_success_rate": float(agg.get("budget_success_rate", 0.0)),
        "spike_delta": spike_delta,
        "spike_delta_per_relocation": (
            spike_delta / n_reloc if n_reloc > 1e-12 else 0.0
        ),
    }


def samplewise_adaptive_vs_late(out_dir: Path):
    """Paired sample comparison: Adaptive vs FixedLate (SpikeMax tags)."""
    adap_p = out_dir / "results_adaptive_samples.csv"
    late_p = out_dir / "results_band_late_samples.csv"
    if not adap_p.is_file() or not late_p.is_file():
        print("sample-wise skip: missing sample CSVs", flush=True)
        return

    a = pd.read_csv(adap_p)
    b = pd.read_csv(late_p)
    key = "sample_id"
    if key not in a.columns or key not in b.columns:
        print("sample-wise skip: no sample_id", flush=True)
        return
    m = a[[key, "spike_increase_percent", "spike_delta"]].merge(
        b[[key, "spike_increase_percent", "spike_delta"]],
        on=key,
        suffixes=("_adaptive", "_late"),
    )
    if len(m) == 0:
        print("sample-wise skip: empty merge", flush=True)
        return

    m["adaptive_better"] = m["spike_increase_percent_adaptive"] > m[
        "spike_increase_percent_late"
    ]
    m["tie"] = m["spike_increase_percent_adaptive"] == m["spike_increase_percent_late"]
    n = len(m)
    n_ad = int(m["adaptive_better"].sum())
    n_tie = int(m["tie"].sum())
    n_late = n - n_ad - n_tie
    mean_gain = float(
        (m["spike_increase_percent_adaptive"] - m["spike_increase_percent_late"]).mean()
    )
    paired_path = out_dir / "samplewise_adaptive_vs_late.csv"
    m.to_csv(paired_path, index=False)

    print("\n=== SAMPLE-WISE Adaptive vs FixedLate ===")
    print(
        "n_samples: {}  adaptive_better: {} ({:.1f}%)".format(n, n_ad, 100.0 * n_ad / n)
    )
    print(
        "late_better: {} ({:.1f}%)  ties: {}".format(n_late, 100.0 * n_late / n, n_tie)
    )
    print("mean paired spike? gain (A-L): {:.6f} %p".format(mean_gain))
    print("wrote", paired_path)


def main():
    args = parse_args()
    n_preset = sum(bool(x) for x in [args.acc_relaxed_hard, args.push_amp, args.k1000])
    if n_preset > 1:
        raise SystemExit("Use only one of --acc_relaxed_hard / --push_amp / --k1000")
    if args.push_amp:
        args.effective_k = 10000
        args.steps = 15
        args.epsilon = 2.5
        args.step_size = 0.5
        args.support_only = False
        print(
            "[push_amp] k=10000 steps=15 eps=2.5 step=0.5 no_support_only "
            "(Acc may drop; Late & Adaptive same budget)",
            flush=True,
        )
    elif args.k1000:
        args.effective_k = 1000
        args.steps = 10
        args.epsilon = 1.5
        args.step_size = 0.35
        args.support_only = False
        print(
            "[k1000] k=1000 steps=10 eps=1.5 step=0.35 no_support_only",
            flush=True,
        )
    elif args.acc_relaxed_hard:
        args.effective_k = 5000
        args.steps = 10
        args.epsilon = 1.5
        args.step_size = 0.35
        args.support_only = False
        print(
            "[acc_relaxed_hard] k=5000 steps=10 eps=1.5 step=0.35 no_support_only",
            flush=True,
        )
    if float(getattr(args, "reloc_ratio", 0.0) or 0.0) > 0:
        print(
            "[active_ratio] reloc_ratio={} (K_i = round(rho * N_nz,i); "
            "overrides absolute effective_k)".format(args.reloc_ratio),
            flush=True,
        )
    if args.n100:
        args.num_batches = 25
        print("[n100] num_batches=25 (n~100 if batch_size=4)", flush=True)

    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for tm in [m.strip() for m in args.fixed_modes.split(",") if m.strip()]:
        jobs.append(("band_{}".format(tm), tm, "band", "spike_max", 0.0))
    jobs.append(("adaptive", "all", "adaptive", "spike_max", 0.0))
    if args.also_tw:
        jobs.append(
            (
                "adaptive_tw_g{}".format(str(args.tw_gamma).replace(".", "p")),
                "all",
                "adaptive",
                "tw_early",
                float(args.tw_gamma),
            )
        )

    rows = []
    for tag, tm, policy, objective, twg in jobs:
        path = run_one(
            args,
            here,
            out_dir,
            temporal_mode=tm,
            dest_policy=policy,
            tag=tag,
            objective=objective,
            tw_gamma=twg,
        )
        rows.append(agg_row(path, tag, policy, tm, objective, twg))

    summary = pd.DataFrame(rows)
    summary_path = out_dir / "phase3_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("\n=== PHASE-3 SUMMARY (Fixed band vs Adaptive dest) ===")
    print(summary.to_string(index=False))
    print("wrote", summary_path)

    adap = summary[summary.tag == "adaptive"]
    late = summary[summary.tag == "band_late"]
    if len(adap) == 1 and len(late) == 1:
        gain = float(adap["spike_increase_percent"].iloc[0]) - float(
            late["spike_increase_percent"].iloc[0]
        )
        eff_a = float(adap["spike_delta_per_relocation"].iloc[0])
        eff_l = float(late["spike_delta_per_relocation"].iloc[0])
        print(
            "\nAdaptive - FixedLate spike? gain = {:.6f} percentage points".format(gain)
        )
        print(
            "spike_delta_per_relocation: Adaptive={:.4f}  FixedLate={:.4f}  "
            "(ratio={:.4f})".format(
                eff_a, eff_l, eff_a / eff_l if abs(eff_l) > 1e-12 else float("nan")
            )
        )
        print(
            "n_relocated: Adaptive={:.1f}  FixedLate={:.1f}".format(
                float(adap["n_relocated_mean"].iloc[0]),
                float(late["n_relocated_mean"].iloc[0]),
            )
        )
        if "relocation_voxel_ratio_percent" in adap.columns:
            print(
                "reloc scale: N_nz={:.1f}  K/N_nz={:.3f}%  "
                "M_reloc/M_X Adaptive={:.3f}%  Late={:.3f}%".format(
                    float(adap["active_voxel_count_mean"].iloc[0]),
                    float(adap["relocation_voxel_ratio_percent"].iloc[0]),
                    float(adap["relocation_mass_ratio_percent"].iloc[0]),
                    float(late["relocation_mass_ratio_percent"].iloc[0]),
                )
            )

    samplewise_adaptive_vs_late(out_dir)

    tw = summary[summary["objective"] == "tw_early"]
    if len(adap) == 1 and len(tw) == 1:
        ogain = float(tw["spike_increase_percent"].iloc[0]) - float(
            adap["spike_increase_percent"].iloc[0]
        )
        print(
            "\nObjective gain (Adaptive+TW - Adaptive+SpikeMax) = {:.6f} %p".format(
                ogain
            )
        )


if __name__ == "__main__":
    main()
