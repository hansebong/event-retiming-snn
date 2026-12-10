"""
Measure how large the relocation budget is relative to the input.

Primary paper axis (recommended)
--------------------------------
  rho = reloc_ratio = K_i / N_nz,i   (per sample)
  Default sweep: rho in {0.01, 0.04, 0.08}  (~1% / 4% / 8% of active voxels)

Legacy absolute-K axis still available via --ks.

Examples
--------
1) Fast (no attack): N_nz / M_X and expected K_mean for rho or K

  python run_measure_reloc_scale.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --input_stats_only --n100 \\
    --out_dir results_reloc_scale_input

2) Full Late vs Adaptive at rho budgets:

  python run_measure_reloc_scale.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --full --n100 --ratios 0.01,0.04,0.08 \\
    --out_dir results_reloc_scale_full

Definitions (keep separate in the paper)
----------------------------------------
  K / K_i        = relocation operation budget (absolute or per-sample)
  N_modified     = # input voxels whose value changed (modified_event_count)
  N_nz           = # active (nonzero) event voxels in clean X
  R_K^voxel      = K / N_nz * 100   (relocation-to-active-voxel ratio)
  M_reloc        = sum of moved mass (amt) over ops
  M_X            = sum of clean input event mass
  R_mass         = M_reloc / M_X * 100
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Measure relocation budget vs input scale")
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
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=25)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out_dir", default="results_reloc_scale")
    p.add_argument("--n100", action="store_true", help="num_batches=25 (n~100)")
    p.add_argument(
        "--input_stats_only",
        action="store_true",
        help="Only N_nz / M_X / K/N_nz (seconds; no attack)",
    )
    p.add_argument(
        "--full",
        action="store_true",
        help="Re-run FixedLate + Adaptive with mass metrics",
    )
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument(
        "--ratios",
        "--rations",
        dest="ratios",
        default="0.01,0.04,0.08",
        help="Primary budget: comma-separated reloc_ratio (K_i/N_nz,i). "
        "Example: --ratios 0.01,0.02 (=1%%,2%%). (--rations alias OK). "
        "Empty string disables ratio mode.",
    )
    p.add_argument(
        "--pct",
        default="",
        help="Same budgets in percent: --pct 1,2 == --ratios 0.01,0.02",
    )
    p.add_argument(
        "--ks",
        default="",
        help="Legacy absolute-K budgets (comma-separated). "
        "If set and --ratios empty, uses effective_count mode.",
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


def _preset_for_k(k: int) -> dict:
    """Match prior Phase-3 paper presets (absolute K)."""
    if k == 1000:
        return dict(steps=10, epsilon=1.5, step_size=0.35)
    if k == 5000:
        return dict(steps=10, epsilon=1.5, step_size=0.35)
    if k == 10000:
        return dict(steps=15, epsilon=2.5, step_size=0.5)
    return dict(steps=10, epsilon=1.5, step_size=0.35)


def _preset_for_ratio(rho: float) -> dict:
    """
    Uniform attack strength for all reloc_ratio values.
    (Previously rho=0.08 used a stronger preset and broke cross-rho curves.)
    """
    return dict(steps=10, epsilon=1.5, step_size=0.35)


def _parse_ratios(s: str):
    return [float(x.strip()) for x in str(s).split(",") if x.strip()]


def _parse_ks(s: str):
    return [int(x.strip()) for x in str(s).split(",") if x.strip()]


def run_input_stats(args, here: Path, out_dir: Path):
    out_csv = out_dir / "input_scale_K_over_Nz.csv"
    ratios = _parse_ratios(args.ratios)
    ks = _parse_ks(args.ks)
    if not ratios and not ks:
        ratios = [0.01, 0.04, 0.08]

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
        "--batch_size",
        str(args.batch_size),
        "--num_batches",
        str(args.num_batches),
        "--seed",
        str(args.seed),
        "--input_scale_only",
        "--scale_ks",
        ",".join(str(k) for k in ks) if ks else "",
        "--scale_ratios",
        ",".join(str(r) for r in ratios) if ratios else "",
        "--output_csv",
        str(out_csv),
    ]
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(here))
    print("\n=== INPUT SCALE (K / active voxels) ===")
    print(pd.read_csv(out_csv).to_string(index=False))
    print(
        "\nPaper wording: use 'relocation-to-active-voxel ratio', "
        "NOT 'percent of raw events'."
    )
    return out_csv


def run_one_attack(
    args,
    here: Path,
    out_dir: Path,
    *,
    temporal_mode: str,
    dest_policy: str,
    tag: str,
    reloc_ratio: float = 0.0,
    k: int = 0,
):
    if reloc_ratio > 0:
        preset = _preset_for_ratio(reloc_ratio)
        out_csv = out_dir / "rho{}_{}.csv".format(
            str(reloc_ratio).replace(".", "p"), tag
        )
        budget_args = [
            "--budget_mode",
            "active_ratio",
            "--reloc_ratio",
            str(reloc_ratio),
        ]
        label = "rho={}".format(reloc_ratio)
    else:
        preset = _preset_for_k(k)
        out_csv = out_dir / "k{}_{}.csv".format(k, tag)
        budget_args = [
            "--budget_mode",
            "effective_count",
            "--effective_k",
            str(k),
        ]
        label = "K={}".format(k)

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
        "5",
        *budget_args,
        "--epsilon",
        str(preset["epsilon"]),
        "--step_size",
        str(preset["step_size"]),
        "--steps",
        str(preset["steps"]),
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
    print(
        "===== {} {} (dest_policy={}, temporal={}) =====".format(
            label, tag, dest_policy, temporal_mode
        ),
        flush=True,
    )
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(here))
    return out_csv


def _agg(path: Path) -> dict:
    df = pd.read_csv(path)
    agg = df[df["batch"].astype(str) == "AGG"].iloc[0]
    return {
        "spike_increase_percent": float(agg["spike_increase_percent"]),
        "accuracy_drop": float(agg["accuracy_drop"]),
        "n_relocated_mean": float(agg.get("n_relocated_mean", float("nan"))),
        "modified_event_count": float(agg.get("modified_event_count", float("nan"))),
        "active_voxel_count_mean": float(
            agg.get("active_voxel_count_mean", float("nan"))
        ),
        "total_input_mass_mean": float(agg.get("total_input_mass_mean", float("nan"))),
        "relocated_mass_mean": float(agg.get("relocated_mass_mean", float("nan"))),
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
        "reloc_ratio": float(agg.get("reloc_ratio", 0.0) or 0.0),
        "spike_delta": float(agg.get("spike_delta", float("nan"))),
    }


def _pair_row(late: dict, adap: dict, *, reloc_ratio: float = 0.0, k: int = 0):
    nrel = float(adap["n_relocated_mean"])
    sd = float(adap["spike_delta"])
    return {
        "reloc_ratio": reloc_ratio if reloc_ratio > 0 else adap.get("reloc_ratio", 0.0),
        "K": k if k > 0 else int(round(adap.get("requested_effective_k_mean", 0.0))),
        "K_mean": adap.get("requested_effective_k_mean", float("nan")),
        "reloc_voxel_ratio_pct": adap["relocation_voxel_ratio_percent"],
        "reloc_mass_ratio_pct_adaptive": adap["relocation_mass_ratio_percent"],
        "reloc_mass_ratio_pct_late": late["relocation_mass_ratio_percent"],
        "active_voxel_count_mean": adap["active_voxel_count_mean"],
        "total_input_mass_mean": adap["total_input_mass_mean"],
        "relocated_mass_mean_adaptive": adap["relocated_mass_mean"],
        "relocated_mass_mean_late": late["relocated_mass_mean"],
        "modified_event_count_adaptive": adap["modified_event_count"],
        "modified_event_count_late": late["modified_event_count"],
        "late_spike_inc_pct": late["spike_increase_percent"],
        "adaptive_spike_inc_pct": adap["spike_increase_percent"],
        "mechanism_gain_pp": adap["spike_increase_percent"]
        - late["spike_increase_percent"],
        "adaptive_deltaS_per_reloc": (
            sd / nrel if abs(nrel) > 1e-12 else float("nan")
        ),
        "late_acc_drop": late["accuracy_drop"],
        "adaptive_acc_drop": adap["accuracy_drop"],
    }


def run_full(args, here: Path, out_dir: Path):
    ratios = _parse_ratios(args.ratios)
    ks = _parse_ks(args.ks)
    if not ratios and not ks:
        ratios = [0.01, 0.04, 0.08]

    rows = []
    for rho in ratios:
        late_p = run_one_attack(
            args,
            here,
            out_dir,
            temporal_mode="late",
            dest_policy="band",
            tag="band_late",
            reloc_ratio=rho,
        )
        adap_p = run_one_attack(
            args,
            here,
            out_dir,
            temporal_mode="all",
            dest_policy="adaptive",
            tag="adaptive",
            reloc_ratio=rho,
        )
        rows.append(_pair_row(_agg(late_p), _agg(adap_p), reloc_ratio=rho))

    for k in ks:
        late_p = run_one_attack(
            args,
            here,
            out_dir,
            temporal_mode="late",
            dest_policy="band",
            tag="band_late",
            k=k,
        )
        adap_p = run_one_attack(
            args,
            here,
            out_dir,
            temporal_mode="all",
            dest_policy="adaptive",
            tag="adaptive",
            k=k,
        )
        rows.append(_pair_row(_agg(late_p), _agg(adap_p), k=k))

    summary = pd.DataFrame(rows)
    out_csv = out_dir / "reloc_scale_summary.csv"
    summary.to_csv(out_csv, index=False)
    print("\n=== RELOCATION SCALE SUMMARY (fill paper % column) ===")
    print(summary.to_string(index=False))
    print("wrote", out_csv)

    use_ratio = bool(ratios)
    if use_ratio:
        md_cols = [
            "reloc_ratio",
            "K_mean",
            "reloc_voxel_ratio_pct",
            "reloc_mass_ratio_pct_adaptive",
            "late_spike_inc_pct",
            "adaptive_spike_inc_pct",
            "mechanism_gain_pp",
        ]
        show = summary[md_cols].copy()
        lines = [
            "| rho (K/N_nz) | K_mean | Reloc. voxel ratio | Reloc. mass ratio (Adaptive) "
            "| Fixed Late Spike↑ | Adaptive Spike↑ | Gain |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for _, r in show.iterrows():
            lines.append(
                "| {:.2f}% | {:.0f} | {:.2f}% | {:.2f}% | {:.2f}% | **{:.2f}%** | {:+.2f}%p |".format(
                    100.0 * float(r["reloc_ratio"]),
                    float(r["K_mean"]),
                    float(r["reloc_voxel_ratio_pct"]),
                    float(r["reloc_mass_ratio_pct_adaptive"]),
                    float(r["late_spike_inc_pct"]),
                    float(r["adaptive_spike_inc_pct"]),
                    float(r["mechanism_gain_pp"]),
                )
            )
    else:
        md_cols = [
            "K",
            "reloc_voxel_ratio_pct",
            "reloc_mass_ratio_pct_adaptive",
            "late_spike_inc_pct",
            "adaptive_spike_inc_pct",
            "mechanism_gain_pp",
        ]
        show = summary[md_cols].copy()
        lines = [
            "| K | Reloc. voxel ratio (K/N_nz) | Reloc. mass ratio (Adaptive) "
            "| Fixed Late Spike↑ | Adaptive Spike↑ | Gain |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for _, r in show.iterrows():
            lines.append(
                "| {:,} | {:.2f}% | {:.2f}% | {:.2f}% | **{:.2f}%** | {:+.2f}%p |".format(
                    int(r["K"]),
                    float(r["reloc_voxel_ratio_pct"]),
                    float(r["reloc_mass_ratio_pct_adaptive"]),
                    float(r["late_spike_inc_pct"]),
                    float(r["adaptive_spike_inc_pct"]),
                    float(r["mechanism_gain_pp"]),
                )
            )
    md_path = out_dir / "reloc_scale_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", md_path)
    print("\n".join(lines))
    print(
        "\nKeep distinct: K (ops) ≠ N_modified (changed voxels) ≠ R_mass (mass %).\n"
        "Do not call R_K^voxel a raw-event percentage."
    )
    return out_csv


def main():
    args = parse_args()
    if str(getattr(args, "pct", "") or "").strip():
        args.ratios = _pct_to_ratios(args.pct)
        print("[pct] -> ratios={}".format(args.ratios), flush=True)
    if args.n100:
        args.num_batches = 25
        print("[n100] num_batches=25", flush=True)
    if not args.input_stats_only and not args.full:
        raise SystemExit("Pass --input_stats_only and/or --full")

    here = Path(__file__).resolve().parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.input_stats_only:
        run_input_stats(args, here, out_dir)
    if args.full:
        run_full(args, here, out_dir)


if __name__ == "__main__":
    main()
