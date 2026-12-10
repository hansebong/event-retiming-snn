"""
Collect Phase-3 FixedLate vs Adaptive results into one paper-style main table.

Looks under --root (default: cwd) for result dirs matching:
  results_phase3_* / phase3_summary.csv
and optionally:
  samplewise_adaptive_vs_late.csv
  flow_compare.csv
  results_*_dest_hist.csv  (for early/middle/late dest fractions)

Example (Colab, from SPIKEATTACK_DIR):

  python make_phase3_main_table.py \\
    --root . \\
    --out_csv results_phase3_main_table.csv \\
    --out_md results_phase3_main_table.md

  # Or list dirs explicitly:
  python make_phase3_main_table.py \\
    --dirs results_phase3_k1000_n100,results_phase3_adaptive_n100_late,results_phase3_push_amp_n100 \\
    --out_csv results_phase3_main_table.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def _find_dirs(root: Path, explicit: list[str]) -> list[Path]:
    if explicit:
        out = []
        for d in explicit:
            p = Path(d)
            if not p.is_absolute():
                p = root / p
            if p.is_dir():
                out.append(p)
            else:
                print("WARN missing dir:", p)
        return out
    # auto-discover
    cands = sorted(root.glob("results_phase3*"))
    return [p for p in cands if p.is_dir() and (p / "phase3_summary.csv").is_file()]


def _infer_k(summary: pd.DataFrame, dirname: str) -> float | None:
    # prefer n_relocated of adaptive/late
    for tag in ("adaptive", "band_late"):
        sub = summary[summary["tag"] == tag]
        if len(sub) and "n_relocated_mean" in sub.columns:
            return float(sub.iloc[0]["n_relocated_mean"])
    m = re.search(r"k(\d+)", dirname.replace("k1000", "k1000"))
    if "k1000" in dirname:
        return 1000.0
    if "push_amp" in dirname or "k10000" in dirname or "10k" in dirname:
        return 10000.0
    if "k5000" in dirname or "acc_relaxed_hard" in dirname or "n100_late" in dirname:
        # ambiguous; leave None
        return None
    if m:
        return float(m.group(1))
    return None


def _samplewise_stats(path: Path) -> dict:
    if not path.is_file():
        return {}
    df = pd.read_csv(path)
    if "adaptive_better" not in df.columns:
        # recompute if needed
        if (
            "spike_increase_percent_adaptive" in df.columns
            and "spike_increase_percent_late" in df.columns
        ):
            df["adaptive_better"] = (
                df["spike_increase_percent_adaptive"] > df["spike_increase_percent_late"]
            )
            df["tie"] = (
                df["spike_increase_percent_adaptive"] == df["spike_increase_percent_late"]
            )
        else:
            return {}
    n = len(df)
    n_ad = int(df["adaptive_better"].sum())
    n_tie = int(df["tie"].sum()) if "tie" in df.columns else 0
    n_late = n - n_ad - n_tie
    paired = None
    if (
        "spike_increase_percent_adaptive" in df.columns
        and "spike_increase_percent_late" in df.columns
    ):
        paired = float(
            (
                df["spike_increase_percent_adaptive"] - df["spike_increase_percent_late"]
            ).mean()
        )
    return {
        "n_samples": n,
        "adaptive_win": n_ad,
        "late_win": n_late,
        "ties": n_tie,
        "adaptive_win_rate": n_ad / max(n, 1),
        "paired_spike_inc_gain_pp": paired,
    }


def _flow_stats(path: Path) -> dict:
    if not path.is_file():
        return {}
    df = pd.read_csv(path)
    out = {}
    for _, r in df.iterrows():
        name = str(r.get("name", ""))
        prefix = "adaptive_" if name == "adaptive" else ("late_" if "late" in name else "")
        if not prefix:
            continue
        if "mean_abs_distance" in df.columns:
            out[prefix + "mean_abs_distance"] = float(r["mean_abs_distance"])
        for b in ("early_frac", "middle_frac", "late_frac", "other_frac"):
            if b in df.columns:
                out[prefix + b] = float(r[b])
    if "adaptive_mean_abs_distance" in out and "late_mean_abs_distance" in out:
        late_d = out["late_mean_abs_distance"]
        out["distance_ratio_adaptive_over_late"] = (
            out["adaptive_mean_abs_distance"] / late_d if abs(late_d) > 1e-12 else None
        )
    return out


def _row_from_dir(d: Path) -> dict | None:
    summary_path = d / "phase3_summary.csv"
    if not summary_path.is_file():
        print("skip (no phase3_summary.csv):", d)
        return None
    summary = pd.read_csv(summary_path)
    late = summary[summary["tag"] == "band_late"]
    adap = summary[summary["tag"] == "adaptive"]
    if len(late) != 1 or len(adap) != 1:
        print("skip (need band_late + adaptive rows):", d)
        return None
    late = late.iloc[0]
    adap = adap.iloc[0]

    k = _infer_k(summary, d.name)
    if k is None:
        k = float(adap.get("n_relocated_mean", late.get("n_relocated_mean", float("nan"))))

    def per_reloc(row) -> float:
        if "spike_delta_per_relocation" in row.index and pd.notna(
            row["spike_delta_per_relocation"]
        ):
            return float(row["spike_delta_per_relocation"])
        nrel = float(row.get("n_relocated_mean", 0.0) or 0.0)
        sd = float(row.get("spike_delta", 0.0) or 0.0)
        return sd / nrel if nrel > 1e-12 else float("nan")

    row = {
        "result_dir": d.name,
        "K": int(round(k)) if pd.notna(k) else None,
        "reloc_voxel_ratio_pct": float(
            adap.get(
                "relocation_voxel_ratio_percent",
                late.get("relocation_voxel_ratio_percent", float("nan")),
            )
        ),
        "reloc_mass_ratio_pct_adaptive": float(
            adap.get("relocation_mass_ratio_percent", float("nan"))
        ),
        "reloc_mass_ratio_pct_late": float(
            late.get("relocation_mass_ratio_percent", float("nan"))
        ),
        "active_voxel_count_mean": float(
            adap.get(
                "active_voxel_count_mean",
                late.get("active_voxel_count_mean", float("nan")),
            )
        ),
        "total_input_mass_mean": float(
            adap.get(
                "total_input_mass_mean",
                late.get("total_input_mass_mean", float("nan")),
            )
        ),
        "relocated_mass_mean_adaptive": float(
            adap.get("relocated_mass_mean", float("nan"))
        ),
        "relocated_mass_mean_late": float(late.get("relocated_mass_mean", float("nan"))),
        "late_spike_inc_pct": float(late["spike_increase_percent"]),
        "adaptive_spike_inc_pct": float(adap["spike_increase_percent"]),
        "mechanism_gain_pp": float(adap["spike_increase_percent"])
        - float(late["spike_increase_percent"]),
        "late_acc_drop": float(late["accuracy_drop"]),
        "adaptive_acc_drop": float(adap["accuracy_drop"]),
        "late_n_relocated": float(late.get("n_relocated_mean", float("nan"))),
        "adaptive_n_relocated": float(adap.get("n_relocated_mean", float("nan"))),
        "late_deltaS_per_reloc": per_reloc(late),
        "adaptive_deltaS_per_reloc": per_reloc(adap),
        "efficiency_ratio": (
            per_reloc(adap) / per_reloc(late)
            if abs(per_reloc(late)) > 1e-12
            else float("nan")
        ),
        "late_budget_success": float(late.get("budget_success_rate", float("nan"))),
        "adaptive_budget_success": float(adap.get("budget_success_rate", float("nan"))),
        "late_mean_tdist": float(late.get("mean_temporal_distance_mean", float("nan"))),
        "adaptive_mean_tdist": float(
            adap.get("mean_temporal_distance_mean", float("nan"))
        ),
    }
    sw = _samplewise_stats(d / "samplewise_adaptive_vs_late.csv")
    row.update(sw)
    flow = _flow_stats(d / "flow_compare.csv")
    row.update(flow)
    # prefer flow distances if present
    if "adaptive_mean_abs_distance" in flow:
        row["adaptive_mean_tdist"] = flow["adaptive_mean_abs_distance"]
    if "late_mean_abs_distance" in flow:
        row["late_mean_tdist"] = flow["late_mean_abs_distance"]
    return row


def _to_markdown(df: pd.DataFrame) -> str:
    cols = [
        c
        for c in [
            "K",
            "reloc_voxel_ratio_pct",
            "reloc_mass_ratio_pct_adaptive",
            "late_spike_inc_pct",
            "adaptive_spike_inc_pct",
            "mechanism_gain_pp",
            "adaptive_win_rate",
            "efficiency_ratio",
            "late_mean_tdist",
            "adaptive_mean_tdist",
            "late_acc_drop",
            "adaptive_acc_drop",
            "result_dir",
        ]
        if c in df.columns
    ]
    show = df[cols].copy()
    if "adaptive_win_rate" in show.columns:
        show["adaptive_win_rate"] = show["adaptive_win_rate"].map(
            lambda x: "{:.1%}".format(x) if pd.notna(x) else ""
        )
    for c in [
        "reloc_voxel_ratio_pct",
        "reloc_mass_ratio_pct_adaptive",
        "late_spike_inc_pct",
        "adaptive_spike_inc_pct",
        "mechanism_gain_pp",
        "efficiency_ratio",
        "late_mean_tdist",
        "adaptive_mean_tdist",
        "late_acc_drop",
        "adaptive_acc_drop",
    ]:
        if c in show.columns:
            show[c] = show[c].map(lambda x: "{:.3f}".format(x) if pd.notna(x) else "")
    # simple markdown table
    headers = list(show.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, r in show.iterrows():
        lines.append("| " + " | ".join(str(r[h]) for h in headers) + " |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description="Build Phase-3 main comparison table")
    p.add_argument("--root", default=".", help="Search root (usually SPIKEATTACK_DIR)")
    p.add_argument(
        "--dirs",
        default="",
        help="Comma-separated result dirs (optional; else auto-discover results_phase3*)",
    )
    p.add_argument("--out_csv", default="results_phase3_main_table.csv")
    p.add_argument("--out_md", default="results_phase3_main_table.md")
    args = p.parse_args()

    root = Path(args.root)
    explicit = [x.strip() for x in args.dirs.split(",") if x.strip()]
    dirs = _find_dirs(root, explicit)
    if not dirs:
        raise SystemExit(
            "No Phase-3 result dirs found. Run from SPIKEATTACK_DIR or pass --dirs ..."
        )

    rows = []
    for d in dirs:
        r = _row_from_dir(d)
        if r is not None:
            rows.append(r)
            print("loaded", d.name)

    if not rows:
        raise SystemExit("No usable phase3_summary.csv with band_late+adaptive")

    df = pd.DataFrame(rows)
    # sort by K then dir
    if "K" in df.columns:
        df = df.sort_values(["K", "result_dir"], na_position="last").reset_index(drop=True)

    out_csv = Path(args.out_csv)
    if not out_csv.is_absolute():
        out_csv = root / out_csv
    df.to_csv(out_csv, index=False)
    print("\n=== PHASE-3 MAIN TABLE ===")
    print(df.to_string(index=False))
    print("wrote", out_csv)

    md = _to_markdown(df)
    out_md = Path(args.out_md)
    if not out_md.is_absolute():
        out_md = root / out_md
    out_md.write_text(md, encoding="utf-8")
    print("wrote", out_md)
    print("\nMarkdown preview:\n")
    print(md)


if __name__ == "__main__":
    main()
