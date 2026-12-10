"""Build PPT-style rho table + figure from pair-sweep CSVs.

  python plot_rho_sweep.py \
      --roots results_gesture_selector_pair_rhosweep \
              results_cifar_selector_pair_rhosweep \
      --out_dir results_rho_sweep_figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PRIOR_ADAPTIVE10 = {
    "gesture": {0.04: 5.64, 0.05: 7.28, 0.06: 8.92, 0.10: 15.42, 0.12: 18.60},
    "cifar": {0.04: 6.40, 0.05: 7.85, 0.06: 9.26, 0.10: 14.54, 0.12: 17.01},
}


def _agg_spike(path: Path):
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if "batch" in df.columns and (df["batch"].astype(str) == "AGG").any():
        row = df[df["batch"].astype(str) == "AGG"].iloc[-1]
    else:
        row = df.iloc[-1]
    if "spike_increase_percent" not in row.index:
        return None
    return float(row["spike_increase_percent"])


def _guess_name(root: Path) -> str:
    text = str(root).lower()
    if "gesture" in text:
        return "DVS128 Gesture"
    if "cifar" in text:
        return "CIFAR10-DVS"
    return root.name


def collect_root(root: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(root.glob("rho0p*")):
        if not d.is_dir():
            continue
        tag = d.name.replace("rho", "").replace("p", ".")
        try:
            rho = float(tag)
        except ValueError:
            continue
        sel = None
        for name in (
            "rho_selector_pair_bal.csv",
            "rho_selector_pair.csv",
            "rho_selector_bal.csv",
            "rho_selector.csv",
        ):
            sel = _agg_spike(d / name)
            if sel is not None:
                break
        rows.append(
            {
                "dataset": _guess_name(root),
                "rho": rho,
                "selector_pair": sel,
                "adaptive_s1": _agg_spike(d / "rho_adaptive_s1.csv"),
                "adaptive_s10": _agg_spike(d / "rho_adaptive.csv"),
                "random": _agg_spike(d / "rho_random.csv"),
            }
        )
    return pd.DataFrame(rows)


def parse_args():
    p = argparse.ArgumentParser(description="Plot Tiny Selector rho sweep")
    p.add_argument("--roots", nargs="+", required=True)
    p.add_argument("--out_dir", default="results_rho_sweep_figures")
    p.add_argument(
        "--overlay_prior_adaptive10",
        action="store_true",
        help="Dashed Adaptive-10 from the previous (spatial) PPT table if missing.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for raw in args.roots:
        root = Path(raw)
        if not root.is_dir():
            print("skip missing", root)
            continue
        df = collect_root(root)
        if df.empty:
            print("no rho0p* dirs in", root)
            continue
        frames.append(df)
        print(df.to_string(index=False), flush=True)

    if not frames:
        raise SystemExit("no sweep CSVs found")
    all_df = pd.concat(frames, ignore_index=True)
    table_csv = out / "rho_sweep_table.csv"
    all_df.to_csv(table_csv, index=False)
    print("wrote", table_csv)

    for dataset, g in all_df.groupby("dataset"):
        g = g.sort_values("rho")
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        if g["random"].notna().any():
            ax.plot(g["rho"], g["random"], "s--", color="0.45", label="Random")
        if g["selector_pair"].notna().any():
            ax.plot(g["rho"], g["selector_pair"], "o-", color="#1f77b4", label="Tiny Selector")
        if g["adaptive_s1"].notna().any():
            ax.plot(g["rho"], g["adaptive_s1"], "D-", color="#2ca02c", label="Adaptive-1")
        if g["adaptive_s10"].notna().any():
            ax.plot(g["rho"], g["adaptive_s10"], "^-", color="#d62728", label="Adaptive-10")
        elif args.overlay_prior_adaptive10:
            key = "gesture" if "gesture" in dataset.lower() else "cifar"
            prior = PRIOR_ADAPTIVE10[key]
            xs = [r for r in g["rho"] if r in prior]
            ax.plot(xs, [prior[r] for r in xs], "^--", color="#d62728", label="Adaptive-10 (prior)")
        ax.set_xlabel(r"relocation budget $\rho$")
        ax.set_ylabel("SpikeIncrease (%)")
        ax.set_title(dataset)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False)
        fig.tight_layout()
        png = out / ("sweep_{}.png".format(dataset.lower().replace(" ", "_").replace("-", "")))
        fig.savefig(png, dpi=160)
        plt.close(fig)
        print("wrote", png)

    print("LATEX")
    for dataset, g in all_df.groupby("dataset"):
        print("%", dataset)
        for _, r in g.sort_values("rho").iterrows():
            print(
                "{:.2f} & {:.2f} & {:.2f} & {:.2f} \\\\".format(
                    r["rho"],
                    r["selector_pair"] if pd.notna(r["selector_pair"]) else float("nan"),
                    r["adaptive_s1"] if pd.notna(r["adaptive_s1"]) else float("nan"),
                    r["adaptive_s10"] if pd.notna(r["adaptive_s10"]) else float("nan"),
                )
            )


if __name__ == "__main__":
    main()
