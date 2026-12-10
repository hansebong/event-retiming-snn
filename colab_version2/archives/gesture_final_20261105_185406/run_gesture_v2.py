"""DVS128 Gesture ablation: alpha sweep, baseline, oracle, train, attack cells."""

from __future__ import annotations

import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CKPT = os.path.join(HERE, "runs/victim_gesture/checkpoint_max.pth")
ROOT = "/home/srl/baekchaesun/Datasets/neuromorphic"
COMMON = [
    "--dataset", "DVS128Gesture",
    "--data_root", ROOT,
    "--checkpoint", CKPT,
    "--T", "16",
    "--workers", "2",
    "--device", "cuda",
]


def run(script, *args, skip_if=""):
    if skip_if and os.path.isfile(skip_if):
        print("skip (exists {})".format(skip_if), flush=True)
        return
    cmd = [PY, os.path.join(HERE, script), *args]
    print("\n>>>", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run(cmd, cwd=HERE, check=True, env=env)


def synops_of(summary_csv, cell):
    with open(summary_csv) as f:
        for row in csv.DictReader(f):
            if row["cell"] == cell:
                return float(row["synops_ratio"])
    raise SystemExit("no cell {} in {}".format(cell, summary_csv))


def main():
    os.makedirs(os.path.join(HERE, "runs/gesture"), exist_ok=True)
    alphas = (1.0, 2.0, 4.0)
    best_a, best_r = 2.0, -1.0
    for a in alphas:
        out = os.path.join(HERE, "runs/gesture/alpha_{:g}".format(a))
        run(
            "attack_eval.py", *COMMON,
            "--n", "40", "--rho", "0.05", "--alpha", str(a),
            "--adaptive_steps", "1", "--out_dir", out,
            skip_if=os.path.join(out, "summary.csv"),
        )
        r = synops_of(os.path.join(out, "summary.csv"), "adaptive_s1")
        print("alpha {:g} adaptive_s1 SynOps={:.4f}".format(a, r), flush=True)
        if r > best_r:
            best_a, best_r = a, r
    print("BEST_ALPHA", best_a, "SynOps", best_r, flush=True)
    with open(os.path.join(HERE, "runs/gesture/best_alpha.txt"), "w") as f:
        f.write("{:g}\n".format(best_a))

    run(
        "attack_eval.py", *COMMON,
        "--n", "100", "--rho", "0.05", "--alpha", str(best_a),
        "--adaptive_steps", "1,10", "--fixed",
        "--out_dir", os.path.join(HERE, "runs/gesture/baseline"),
        skip_if=os.path.join(HERE, "runs/gesture/baseline/summary.csv"),
    )

    ora1 = os.path.join(HERE, "runs/gesture/oracle_s1")
    run(
        "collect_oracle.py", *COMMON,
        "--n", "400", "--batch_size", "1", "--rho", "0.05",
        "--alpha", str(best_a), "--teacher_steps", "1", "--out_dir", ora1,
        skip_if=os.path.join(ora1, "meta.pt"),
    )
    for name, extra in (
        ("sel_mse", ["--loss", "mse", "--n_deep", "0", "--no_wide_time"]),
        ("sel_deep", ["--loss", "mse"]),
        ("sel_spo", ["--loss", "spo+mse"]),
    ):
        run(
            "train_selector.py",
            "--data_dir", ora1,
            "--out", os.path.join(HERE, "runs/gesture/{}.pt".format(name)),
            "--epochs", "30", "--batch_size", "2", "--rho", "0.05",
            "--device", "cuda", *extra,
            skip_if=os.path.join(HERE, "runs/gesture/{}.pt".format(name)),
        )

    ora5 = os.path.join(HERE, "runs/gesture/oracle_s5")
    run(
        "collect_oracle.py", *COMMON,
        "--n", "400", "--batch_size", "1", "--rho", "0.05",
        "--alpha", str(best_a), "--teacher_steps", "5", "--out_dir", ora5,
        skip_if=os.path.join(ora5, "meta.pt"),
    )
    run(
        "train_selector.py",
        "--data_dir", ora5,
        "--out", os.path.join(HERE, "runs/gesture/sel_path.pt"),
        "--epochs", "30", "--batch_size", "2", "--rho", "0.05",
        "--loss", "spo+mse", "--device", "cuda",
        skip_if=os.path.join(HERE, "runs/gesture/sel_path.pt"),
    )

    for name in ("sel_mse", "sel_deep", "sel_spo", "sel_path"):
        run(
            "attack_eval.py", *COMMON,
            "--selector", os.path.join(HERE, "runs/gesture/{}.pt".format(name)),
            "--selector_cells", "s1",
            "--n", "100", "--rho", "0.05", "--alpha", str(best_a),
            "--adaptive_steps", "",
            "--out_dir", os.path.join(HERE, "runs/gesture/atk_{}".format(name)),
            skip_if=os.path.join(HERE, "runs/gesture/atk_{}/summary.csv".format(name)),
        )

    run(
        "attack_eval.py", *COMMON,
        "--selector", os.path.join(HERE, "runs/gesture/sel_path.pt"),
        "--selector_cells", "s1,s4,v4,v8",
        "--n", "100", "--rho", "0.05", "--alpha", str(best_a),
        "--adaptive_steps", "",
        "--out_dir", os.path.join(HERE, "runs/gesture/atk_path_cells"),
        skip_if=os.path.join(HERE, "runs/gesture/atk_path_cells/summary.csv"),
    )

    ora_d = os.path.join(HERE, "runs/gesture/oracle_dagger")
    run(
        "collect_oracle.py", *COMMON,
        "--n", "200", "--batch_size", "1", "--rho", "0.05",
        "--alpha", str(best_a), "--teacher_steps", "5",
        "--dagger_selector", os.path.join(HERE, "runs/gesture/sel_path.pt"),
        "--dagger_frac", "1.0", "--dagger_steps", "4",
        "--out_dir", ora_d,
        skip_if=os.path.join(ora_d, "meta.pt"),
    )
    run(
        "train_selector.py",
        "--data_dir", ora5,
        "--extra_dir", ora_d,
        "--out", os.path.join(HERE, "runs/gesture/sel_dagger.pt"),
        "--epochs", "30", "--batch_size", "2", "--rho", "0.05",
        "--loss", "spo+mse", "--device", "cuda",
        skip_if=os.path.join(HERE, "runs/gesture/sel_dagger.pt"),
    )
    run(
        "attack_eval.py", *COMMON,
        "--selector", os.path.join(HERE, "runs/gesture/sel_dagger.pt"),
        "--selector_cells", "s1,s4,v4,v8",
        "--n", "100", "--rho", "0.05", "--alpha", str(best_a),
        "--adaptive_steps", "",
        "--out_dir", os.path.join(HERE, "runs/gesture/atk_dagger"),
        skip_if=os.path.join(HERE, "runs/gesture/atk_dagger/summary.csv"),
    )
    print("ALL GESTURE STAGES DONE", flush=True)


if __name__ == "__main__":
    main()
