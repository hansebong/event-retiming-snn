"""
Analyze relocation flow CSVs produced by attack_plif_temporal_sparse_cifar10dvs.py
(*_reloc_flow.csv, *_dest_hist.csv).

Example:

  python analyze_reloc_flow.py \\
    --adaptive_prefix results_phase3_k1000_n100/results_adaptive \\
    --late_prefix results_phase3_k1000_n100/results_band_late \\
    --T 20 --window 5 \\
    --save_heatmap results_phase3_k1000_n100/adaptive_src_dst_heatmap.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def band_of(t: int, T: int, window: int) -> str:
    w = max(1, min(int(window), T))
    early = set(range(0, min(w, T)))
    late = set(range(max(0, T - w), T))
    mid_start = max(0, (T - w) // 2)
    middle = set(range(mid_start, min(T, mid_start + w)))
    if t in early:
        return "early"
    if t in late:
        return "late"
    if t in middle:
        return "middle"
    return "other"


def load_pair(prefix: Path):
    flow = pd.read_csv(str(prefix) + "_reloc_flow.csv")
    hist = pd.read_csv(str(prefix) + "_dest_hist.csv")
    return flow, hist


def flow_to_matrix(flow: pd.DataFrame, T: int) -> np.ndarray:
    mat = np.zeros((T, T), dtype=np.float64)
    for _, r in flow.iterrows():
        ts = int(r["t_src"])
        td = int(r["t_dst"])
        if 0 <= ts < T and 0 <= td < T:
            mat[ts, td] += float(r["count"])
    return mat


def save_heatmap(mat: np.ndarray, path: Path, title: str):
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise SystemExit("matplotlib required for --save_heatmap: {}".format(e))

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(mat, origin="lower", aspect="equal", interpolation="nearest")
    ax.set_xlabel(r"$t_{\mathrm{dst}}$")
    ax.set_ylabel(r"$t_{\mathrm{src}}$")
    ax.set_title(title)
    T = mat.shape[0]
    ticks = list(range(0, T, max(1, T // 5)))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="# moves")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("wrote", path)


def summarize(name: str, flow: pd.DataFrame, hist: pd.DataFrame, T: int, window: int):
    total = float(flow["count"].sum()) if len(flow) else 0.0
    mean_dist = (
        float((flow["abs_distance"] * flow["count"]).sum() / total) if total > 0 else 0.0
    )
    hist = hist.copy()
    hist["band"] = hist["timestep"].astype(int).map(lambda t: band_of(t, T, window))
    band_frac = (
        hist.groupby("band")["dest_count"].sum() / max(hist["dest_count"].sum(), 1)
    ).to_dict()

    print("\n=== {} ===".format(name))
    print("total_moves: {:.0f}".format(total))
    print("mean_|t_dst-t_src|: {:.4f}".format(mean_dist))
    print("dest band fractions:")
    for b in ["early", "middle", "late", "other"]:
        print("  {}: {:.2%}".format(b, float(band_frac.get(b, 0.0))))

    top = hist.sort_values("dest_count", ascending=False).head(5)
    print("top dest timesteps:")
    for _, r in top.iterrows():
        print(
            "  t={:.0f} count={:.0f} frac={:.2%}".format(
                r["timestep"], r["dest_count"], r["dest_frac"]
            )
        )
    return {
        "name": name,
        "total_moves": total,
        "mean_abs_distance": mean_dist,
        "early_frac": float(band_frac.get("early", 0.0)),
        "middle_frac": float(band_frac.get("middle", 0.0)),
        "late_frac": float(band_frac.get("late", 0.0)),
        "other_frac": float(band_frac.get("other", 0.0)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adaptive_prefix", required=True, help="path without _reloc_flow.csv")
    p.add_argument("--late_prefix", default="", help="optional FixedLate prefix")
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--window", type=int, default=5)
    p.add_argument("--out_csv", default="")
    p.add_argument(
        "--save_heatmap",
        default="",
        help="PNG path for Adaptive src->dst heatmap",
    )
    p.add_argument(
        "--save_late_heatmap",
        default="",
        help="PNG path for FixedLate heatmap (requires --late_prefix)",
    )
    args = p.parse_args()

    rows = []
    a_flow, a_hist = load_pair(Path(args.adaptive_prefix))
    rows.append(summarize("adaptive", a_flow, a_hist, args.T, args.window))

    a_mat = flow_to_matrix(a_flow, args.T)
    mat_csv = Path(str(args.adaptive_prefix) + "_src_dst_matrix.csv")
    pd.DataFrame(a_mat).to_csv(mat_csv, index_label="t_src")
    print("wrote", mat_csv)
    if args.save_heatmap:
        save_heatmap(
            a_mat,
            Path(args.save_heatmap),
            r"Adaptive: $t_{\mathrm{src}}\rightarrow t_{\mathrm{dst}}$",
        )

    if args.late_prefix:
        l_flow, l_hist = load_pair(Path(args.late_prefix))
        rows.append(summarize("band_late", l_flow, l_hist, args.T, args.window))
        l_mat = flow_to_matrix(l_flow, args.T)
        l_mat_csv = Path(str(args.late_prefix) + "_src_dst_matrix.csv")
        pd.DataFrame(l_mat).to_csv(l_mat_csv, index_label="t_src")
        print("wrote", l_mat_csv)
        if args.save_late_heatmap:
            save_heatmap(
                l_mat,
                Path(args.save_late_heatmap),
                r"Fixed Late: $t_{\mathrm{src}}\rightarrow t_{\mathrm{dst}}$",
            )
        if rows[0]["mean_abs_distance"] > 0 and rows[1]["mean_abs_distance"] > 0:
            print(
                "\nmean_distance ratio (adaptive/late) = {:.4f}".format(
                    rows[0]["mean_abs_distance"] / rows[1]["mean_abs_distance"]
                )
            )

    if args.out_csv:
        pd.DataFrame(rows).to_csv(args.out_csv, index=False)
        print("wrote", args.out_csv)


if __name__ == "__main__":
    main()
