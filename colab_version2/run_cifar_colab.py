"""CIFAR10-DVS DAgger experiment stages for Colab.

Run one stage at a time. Stop after Adaptive if SynOps barely moves.

  python run_cifar_colab.py --data_root $DATA_ROOT --stage adaptive_005
  python run_cifar_colab.py --data_root $DATA_ROOT --stage adaptive_02
  python run_cifar_colab.py --data_root $DATA_ROOT --stage collect_path
  python run_cifar_colab.py --data_root $DATA_ROOT --stage train_path
  python run_cifar_colab.py --data_root $DATA_ROOT --stage collect_dagger
  python run_cifar_colab.py --data_root $DATA_ROOT --stage train_dagger
  python run_cifar_colab.py --data_root $DATA_ROOT --stage attack_005
  python run_cifar_colab.py --data_root $DATA_ROOT --stage attack_02
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
DEFAULT_CKPT = os.path.join(HERE, "runs", "victim_cifar", "checkpoint_max.pth")

STAGES = (
    "adaptive_005",
    "adaptive_02",
    "collect_path",
    "train_path",
    "collect_dagger",
    "train_dagger",
    "attack_005",
    "attack_02",
)


def run(script, *args):
    cmd = [PY, os.path.join(HERE, script), *args]
    print("\n>>>", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run(cmd, cwd=HERE, check=True, env=env)


def print_summary(path):
    if not os.path.isfile(path):
        print("no summary yet:", path, flush=True)
        return
    print("\n====", path, "====", flush=True)
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    keys = ("cell", "n", "clean_acc", "adv_acc", "keep", "synops_ratio", "sel_ms", "n_backward", "n_forward")
    print("  ".join("{:<14}".format(k) for k in keys), flush=True)
    for r in rows:
        print("  ".join("{:<14}".format(r.get(k, ""))[:14] for k in keys), flush=True)
        if r.get("cell", "").startswith("adaptive"):
            syn = float(r["synops_ratio"])
            pct = (syn - 1.0) * 100.0
            print("  -> {} SynOps {:+.2f}%".format(r["cell"], pct), flush=True)
            if syn < 1.02:
                print("  WARNING: teacher looks dead. Do not start DAgger yet.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", default=DEFAULT_CKPT)
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--T", type=int, default=16)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--n_attack", type=int, default=100)
    p.add_argument("--n_oracle", type=int, default=400)
    p.add_argument("--n_dagger", type=int, default=200)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if not os.path.isfile(a.checkpoint):
        raise SystemExit("missing victim ckpt: " + a.checkpoint)
    if not os.path.isdir(a.data_root):
        raise SystemExit("missing data_root: " + a.data_root)

    common = [
        "--dataset", "CIFAR10DVS",
        "--data_root", a.data_root,
        "--checkpoint", a.checkpoint,
        "--T", str(a.T),
        "--alpha", str(a.alpha),
        "--workers", str(a.workers),
        "--device", a.device,
    ]
    out = os.path.join(HERE, "runs", "cifar")
    os.makedirs(out, exist_ok=True)
    ora5 = os.path.join(out, "oracle_s5")
    ora_d = os.path.join(out, "oracle_dagger")
    sel_path = os.path.join(out, "sel_path.pt")
    sel_dagger = os.path.join(out, "sel_dagger.pt")

    if a.stage == "adaptive_005":
        d = os.path.join(out, "adaptive_rho0p05")
        run(
            "attack_eval.py", *common,
            "--n", str(a.n_attack), "--rho", "0.05",
            "--max_per_voxel", "1", "--adaptive_steps", "1,10",
            "--out_dir", d,
        )
        print_summary(os.path.join(d, "summary.csv"))
        return
    if a.stage == "adaptive_02":
        d = os.path.join(out, "adaptive_rho0p2")
        run(
            "attack_eval.py", *common,
            "--n", str(a.n_attack), "--rho", "0.2",
            "--max_per_voxel", "1", "--adaptive_steps", "1,10",
            "--out_dir", d,
        )
        print_summary(os.path.join(d, "summary.csv"))
        return
    if a.stage == "collect_path":
        run(
            "collect_oracle.py", *common,
            "--n", str(a.n_oracle), "--batch_size", "1", "--rho", "0.05",
            "--teacher_steps", "5", "--out_dir", ora5,
        )
        return
    if a.stage == "train_path":
        run(
            "train_selector.py",
            "--data_dir", ora5, "--out", sel_path,
            "--epochs", "30", "--batch_size", "2", "--rho", "0.05",
            "--loss", "spo+mse", "--device", a.device,
        )
        return
    if a.stage == "collect_dagger":
        if not os.path.isfile(sel_path):
            raise SystemExit("need {} first".format(sel_path))
        run(
            "collect_oracle.py", *common,
            "--n", str(a.n_dagger), "--batch_size", "1", "--rho", "0.05",
            "--teacher_steps", "5",
            "--dagger_selector", sel_path,
            "--dagger_frac", "1.0", "--dagger_steps", "4",
            "--out_dir", ora_d,
        )
        return
    if a.stage == "train_dagger":
        run(
            "train_selector.py",
            "--data_dir", ora5, "--extra_dir", ora_d,
            "--out", sel_dagger,
            "--epochs", "30", "--batch_size", "2", "--rho", "0.05",
            "--loss", "spo+mse", "--device", a.device,
        )
        return
    if a.stage in ("attack_005", "attack_02"):
        if not os.path.isfile(sel_dagger):
            raise SystemExit("need {} first".format(sel_dagger))
        rho = "0.05" if a.stage == "attack_005" else "0.2"
        d = os.path.join(out, "atk_dagger_rho{}".format("0p05" if rho == "0.05" else "0p2"))
        run(
            "attack_eval.py", *common,
            "--selector", sel_dagger,
            "--selector_cells", "s4,s32",
            "--n", str(a.n_attack), "--rho", rho,
            "--max_per_voxel", "1", "--adaptive_steps", "1,10",
            "--out_dir", d,
        )
        print_summary(os.path.join(d, "summary.csv"))
        return
    raise SystemExit(a.stage)


if __name__ == "__main__":
    main()
