"""Print Tiny Selector / Adaptive / Random AGG numbers from result CSVs.

No figures. Colab:

  python show_selector_results.py \\
      --roots results_gesture_selector_soft_n100 \\
              results_cifar_selector_soft_n100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SELECTOR_NAMES = (
    "rho_selector_pair_bal.csv",
    "rho_selector_pair.csv",
    "rho_selector_bal.csv",
    "rho_selector.csv",
)


def _agg_row(path: Path):
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if "batch" in df.columns and (df["batch"].astype(str) == "AGG").any():
        return df[df["batch"].astype(str) == "AGG"].iloc[-1]
    return df.iloc[-1]


def _pct(path: Path):
    row = _agg_row(path)
    if row is None or "spike_increase_percent" not in row.index:
        return None
    return float(row["spike_increase_percent"])


def _find_selector(folder: Path):
    for name in SELECTOR_NAMES:
        p = folder / name
        if p.is_file():
            return p
    return None


def _guess_dataset(root: Path) -> str:
    text = str(root).lower()
    if "gesture" in text:
        return "DVS128 Gesture"
    if "cifar" in text:
        return "CIFAR10-DVS"
    return root.name


def _rho_from_dir(name: str):
    tag = name.replace("rho", "").replace("p", ".")
    try:
        return float(tag)
    except ValueError:
        return None


def collect_root(root: Path) -> pd.DataFrame:
    rows = []
    folders = []
    if any((root / n).is_file() for n in SELECTOR_NAMES + ("rho_adaptive.csv", "rho_random.csv")):
        folders.append((0.05, root))
    for d in sorted(root.glob("rho0p*")):
        if d.is_dir():
            rho = _rho_from_dir(d.name)
            if rho is not None:
                folders.append((rho, d))

    seen = set()
    for rho, folder in folders:
        key = (round(rho, 4), str(folder.resolve()))
        if key in seen:
            continue
        seen.add(key)
        sel = _find_selector(folder)
        rows.append(
            {
                "dataset": _guess_dataset(root),
                "folder": str(folder),
                "rho": rho,
                "selector": _pct(sel) if sel else None,
                "adaptive10": _pct(folder / "rho_adaptive.csv"),
                "random": _pct(folder / "rho_random.csv"),
                "selector_csv": sel.name if sel else "",
            }
        )
    return pd.DataFrame(rows)


def parse_args():
    p = argparse.ArgumentParser(description="Print Selector result AGG table")
    p.add_argument(
        "--roots",
        nargs="+",
        default=[
            "results_gesture_selector_soft_n100",
            "results_cifar_selector_soft_n100",
        ],
    )
    return p.parse_args()


def _fmt(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "  n/a"
    return "{:+7.2f}%".format(v)


def main():
    args = parse_args()
    frames = []
    for raw in args.roots:
        root = Path(raw)
        if not root.is_dir():
            print("missing:", root.resolve())
            continue
        df = collect_root(root)
        if df.empty:
            print("no AGG csv in", root)
            continue
        frames.append(df)

    if not frames:
        raise SystemExit("no result folders found")

    all_df = pd.concat(frames, ignore_index=True)
    for dataset, g in all_df.groupby("dataset", sort=False):
        print()
        print("==== {} ====".format(dataset))
        print("{:>6}  {:>10}  {:>12}  {:>10}".format("rho", "Selector", "Adaptive-10", "Random"))
        for _, r in g.sort_values("rho").iterrows():
            rec = ""
            if r["selector"] is not None and r["adaptive10"] not in (None,) and pd.notna(r["adaptive10"]) and abs(r["adaptive10"]) > 1e-8:
                rec = "  ({:.0f}% of Adaptive)".format(100.0 * r["selector"] / r["adaptive10"])
            print(
                "{:6.2f}  {}  {}  {}{}".format(
                    r["rho"],
                    _fmt(r["selector"]),
                    _fmt(r["adaptive10"]),
                    _fmt(r["random"]),
                    rec,
                )
            )


if __name__ == "__main__":
    main()
