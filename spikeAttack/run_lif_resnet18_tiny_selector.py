"""LIF ResNet18 CIFAR Tiny Selector: collect -> train -> 4-col smoke.

Uses the official downloaded CIFAR ckpt, not the Gesture one you trained.

  !python run_lif_resnet18_tiny_selector.py \
      --checkpoint .../resnet18/ResNet18_CIFAR10DVS.pth \
      --data_root "$DATA_ROOT" \
      --smoke
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description="LIF CIFAR tiny selector pipeline")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument(
        "--dataset",
        choices=["CIFAR10DVS", "DVS128Gesture"],
        default="CIFAR10DVS",
    )
    p.add_argument("--out_root", default="")
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--smoke", action="store_true", help="8 collect batches, 20 epochs, n=20 attack")
    p.add_argument("--n100", action="store_true")
    p.add_argument("--collect_num_batches", type=int, default=0)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--reloc_ratio", type=float, default=0.05)
    p.add_argument("--skip_collect", action="store_true")
    p.add_argument("--skip_train", action="store_true")
    p.add_argument("--skip_attack", action="store_true")
    p.add_argument("--selector_ckpt", default="")
    p.add_argument(
        "--selector_enforce",
        choices=["state_aware", "adaptive"],
        default="adaptive",
        help="Selector move rule. adaptive=pair top-k, still no backward.",
    )
    p.add_argument(
        "--soft",
        action="store_true",
        help="Train selector with Adaptive pair-score soft labels.",
    )
    return p.parse_args()


def _run(cmd):
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(_HERE))


def main():
    args = parse_args()
    if args.smoke:
        collect_batches = 8
        epochs = 20
        n_atk = 20
    elif args.n100:
        collect_batches = 50
        epochs = 40
        n_atk = 100
    else:
        collect_batches = args.collect_num_batches or 8
        epochs = args.epochs or 20
        n_atk = args.n or 20
    if args.collect_num_batches > 0:
        collect_batches = args.collect_num_batches
    if args.epochs > 0:
        epochs = args.epochs
    if args.n > 0:
        n_atk = args.n

    out = Path(
        args.out_root
        or (
            "results_lif_gesture_selector"
            if args.dataset == "DVS128Gesture"
            else "results_lif_cifar_selector"
        )
    )
    out.mkdir(parents=True, exist_ok=True)
    oracle_dir = out / "oracle_dest_train"
    ckpt_path = Path(args.selector_ckpt) if args.selector_ckpt else (out / "dest_selector.pt")

    if not args.skip_collect:
        print("===== collect LIF oracle dest ({} train) =====".format(args.dataset), flush=True)
        _run(
            [
                sys.executable,
                str(_HERE / "collect_lif_oracle_dest.py"),
                "--checkpoint",
                args.checkpoint,
                "--data_root",
                args.data_root,
                "--dataset",
                args.dataset,
                "--T",
                str(args.T),
                "--num_batches",
                str(collect_batches),
                "--out_dir",
                str(oracle_dir),
            ]
        )

    if not args.skip_train:
        print("===== train tiny selector T=10 =====", flush=True)
        _run(
            [
                sys.executable,
                str(_HERE / "train_dest_selector.py"),
                "--data_dir",
                str(oracle_dir),
                "--out_ckpt",
                str(ckpt_path),
                "--epochs",
                str(epochs),
                "--dest_balance",
            ]
            + (["--soft"] if args.soft else [])
        )

    if not args.skip_attack:
        print("===== attack Random / Selector-1 / Adaptive-1 / Adaptive-10 =====", flush=True)
        py = sys.executable
        smoke = str(_HERE / "run_lif_resnet18_adaptive_smoke.py")
        common = [
            "--checkpoint",
            args.checkpoint,
            "--data_root",
            args.data_root,
            "--dataset",
            args.dataset,
            "--T",
            str(args.T),
            "--n",
            str(n_atk),
            "--reloc_ratio",
            str(args.reloc_ratio),
        ]
        # reuse smoke for random + adaptive-10, then extra cells via a small inline runner
        _run(
            [
                py,
                str(_HERE / "attack_lif_selector_fourcol.py"),
                *common,
                "--selector_ckpt",
                str(ckpt_path),
                "--selector_enforce",
                str(args.selector_enforce),
                "--out_csv",
                str(
                    out
                    / (
                        "fourcol_pair.csv"
                        if args.selector_enforce == "adaptive"
                        else "fourcol_smoke.csv"
                    )
                ),
            ]
        )
    print("DONE", out.resolve())


if __name__ == "__main__":
    main()
