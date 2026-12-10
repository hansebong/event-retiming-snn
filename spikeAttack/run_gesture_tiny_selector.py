"""
Gesture tiny selector pipeline (TA md: amortized dest, state-aware features).

  1) collect oracle dest on TRAIN
  2) train TinyDestSelector
  3) attack TEST with dest_policy=selector (no victim backward)

Smoke:

  python run_gesture_tiny_selector.py \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --smoke --out_root results_gesture_selector_smoke
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Collect / train / attack tiny dest selector")
    p.add_argument("--plif_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--dataset",
        choices=["CIFAR10DVS", "DVS128Gesture"],
        default="DVS128Gesture",
    )
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument(
        "--number_layer",
        type=int,
        default=None,
        help="Default 5 for Gesture, 4 for CIFAR10DVS.",
    )
    p.add_argument("--init_tau", type=float, default=2.0)
    p.add_argument("--split_by", default="number")
    p.add_argument("--normalization", default="None")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=5)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--n100", action="store_true")
    p.add_argument(
        "--collect_num_batches",
        type=int,
        default=0,
        help="Oracle-label batches on collect_split. 0 = same as attack --num_batches.",
    )
    p.add_argument(
        "--full_train",
        action="store_true",
        help="Collect oracle dest on the entire train split (large on-disk features).",
    )
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--reloc_ratio", type=float, default=0.05)
    p.add_argument(
        "--ratios",
        default="",
        help="Comma list of reloc_ratio for an attack sweep, e.g. 0.04,0.05,0.06,0.10,0.12. "
        "Empty = single --reloc_ratio. Does not re-collect or re-train.",
    )
    p.add_argument("--epsilon", type=float, default=1.5)
    p.add_argument("--out_root", default="results_gesture_selector")
    p.add_argument("--skip_collect", action="store_true")
    p.add_argument("--skip_train", action="store_true")
    p.add_argument("--skip_attack", action="store_true")
    p.add_argument("--selector_ckpt", default="")
    p.add_argument(
        "--oracle_dir",
        default="",
        help="Existing oracle dest shards. Default: <out_root>/oracle_dest_<split>.",
    )
    p.add_argument(
        "--dest_balance",
        action="store_true",
        help="Train selector with inverse-frequency dest CE.",
    )
    p.add_argument(
        "--collect_split",
        choices=["train", "test"],
        default="train",
        help="Where to collect oracle dest. train is the held-out protocol; "
        "test is only a leaked pipeline smoke.",
    )
    p.add_argument(
        "--also_oracle",
        action="store_true",
        help="Also attack TEST with dest_policy=adaptive (steps=10) on the same samples.",
    )
    p.add_argument(
        "--also_random",
        action="store_true",
        help="Also attack TEST with dest_policy=random on the same samples.",
    )
    p.add_argument(
        "--also_oracle_s1",
        action="store_true",
        help="Also attack TEST with dest_policy=adaptive --steps 1 (cost ablation).",
    )
    p.add_argument(
        "--selector_enforce",
        choices=["state_aware", "adaptive"],
        default="state_aware",
        help="Selector move rule. adaptive=pair top-k like Adaptive-1, still no backward.",
    )
    p.add_argument(
        "--soft",
        action="store_true",
        help="Train selector with Adaptive pair-score soft labels.",
    )
    p.add_argument(
        "--balanced_per_class",
        type=int,
        default=0,
        help="Attack-set per-class count (0 = loader order). CIFAR n100: 10.",
    )
    p.add_argument(
        "--collect_balanced_per_class",
        type=int,
        default=-1,
        help="Train collect per-class count. -1 = same as --balanced_per_class.",
    )
    return p.parse_args()


def _parse_ratios(raw: str, default: float):
    text = str(raw or "").strip()
    if not text:
        return [float(default)]
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _rho_tag(rho: float) -> str:
    return "rho{:.2f}".format(float(rho)).replace(".", "p")


def _run(cmd, cwd):
    print(" ".join(str(x) for x in cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(cwd))


def main():
    args = parse_args()
    if args.number_layer is None:
        args.number_layer = 4 if args.dataset == "CIFAR10DVS" else 5
    ckpt_l = str(args.checkpoint).lower()
    if args.dataset == "CIFAR10DVS" and "gesture" in ckpt_l:
        raise SystemExit(
            "dataset=CIFAR10DVS but checkpoint looks like Gesture: {}".format(
                args.checkpoint
            )
        )
    if args.dataset == "DVS128Gesture" and "cifar" in ckpt_l:
        raise SystemExit(
            "dataset=DVS128Gesture but checkpoint looks like CIFAR: {}".format(
                args.checkpoint
            )
        )
    if args.smoke:
        args.num_batches = 5
        args.epochs = min(int(args.epochs), 20)
    if args.n100:
        args.num_batches = 25
        args.epochs = max(int(args.epochs), 30)

    collect_batches = int(args.num_batches)
    if args.full_train:
        collect_batches = 10**9
        args.epochs = max(int(args.epochs), 40)
    elif int(args.collect_num_batches) > 0:
        collect_batches = int(args.collect_num_batches)
        if collect_batches > int(args.num_batches):
            args.epochs = max(int(args.epochs), 40)

    collect_balanced = (
        int(args.balanced_per_class)
        if int(args.collect_balanced_per_class) < 0
        else int(args.collect_balanced_per_class)
    )

    here = Path(__file__).resolve().parent
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    data_dir = (
        Path(args.oracle_dir)
        if args.oracle_dir
        else (out_root / "oracle_dest_{}".format(args.collect_split))
    )
    default_ckpt = "dest_selector_bal.pt" if args.dest_balance else "dest_selector.pt"
    ckpt_path = Path(args.selector_ckpt) if args.selector_ckpt else (out_root / default_ckpt)
    if args.selector_enforce == "adaptive":
        selector_csv = (
            "rho_selector_pair_bal.csv" if args.dest_balance else "rho_selector_pair.csv"
        )
    else:
        selector_csv = "rho_selector_bal.csv" if args.dest_balance else "rho_selector.csv"
    print(
        "dataset={} number_layer={} attack_batches={} collect_batches={} "
        "balanced_attack={} collect_balanced={} epochs={} selector_enforce={} out={}".format(
            args.dataset,
            args.number_layer,
            args.num_batches,
            collect_batches,
            args.balanced_per_class,
            collect_balanced,
            args.epochs,
            args.selector_enforce,
            out_root,
        ),
        flush=True,
    )

    common = [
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
    ]
    if int(args.balanced_per_class) > 0:
        common.extend(["--balanced_per_class", str(int(args.balanced_per_class))])

    def attack_cmd(dest_policy, csv_name, steps, rho, csv_dir, extra=None):
        csv_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(here / "attack_plif_temporal_sparse_cifar10dvs.py"),
            *common,
            "--eval_split",
            "test",
            "--attack_mode",
            "relocation",
            "--reloc_mode",
            "move",
            "--dest_policy",
            dest_policy,
            "--temporal_mode",
            "all",
            "--budget_mode",
            "active_ratio",
            "--reloc_ratio",
            str(rho),
            "--epsilon",
            str(args.epsilon),
            "--steps",
            str(steps),
            "--clip_max",
            "data",
            "--objective",
            "spike_max",
            "--no_support_only",
            "--output_csv",
            str(csv_dir / csv_name),
        ]
        if extra:
            cmd.extend(extra)
        if dest_policy == "selector":
            cmd.extend(["--selector_enforce", str(args.selector_enforce)])
        return cmd

    if not args.skip_collect:
        print(
            "===== 1) collect oracle dest on {} =====".format(args.collect_split),
            flush=True,
        )
        collect_cmd = [
            sys.executable,
            str(here / "collect_oracle_dest.py"),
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
            str(collect_batches),
            "--seed",
            str(args.seed),
            "--eval_split",
            args.collect_split,
            "--out_dir",
            str(data_dir),
        ]
        if collect_balanced > 0:
            collect_cmd.extend(["--balanced_per_class", str(collect_balanced)])
        _run(collect_cmd, here)

    if not args.skip_train:
        print("===== 2) train tiny selector =====", flush=True)
        train_cmd = [
            sys.executable,
            str(here / "train_dest_selector.py"),
            "--data_dir",
            str(data_dir),
            "--out_ckpt",
            str(ckpt_path),
            "--epochs",
            str(args.epochs),
        ]
        if args.dest_balance:
            train_cmd.append("--dest_balance")
        if args.soft:
            train_cmd.append("--soft")
        _run(train_cmd, here)

    rhos = _parse_ratios(args.ratios, args.reloc_ratio)
    print("attack rhos={}".format(rhos), flush=True)
    for rho in rhos:
        csv_dir = out_root / _rho_tag(rho) if len(rhos) > 1 else out_root
        print("===== attack rho={} -> {} =====".format(rho, csv_dir), flush=True)
        if not args.skip_attack:
            print("===== TEST dest_policy=selector =====", flush=True)
            _run(
                attack_cmd(
                    "selector",
                    selector_csv,
                    1,
                    rho,
                    csv_dir,
                    extra=["--selector_ckpt", str(ckpt_path)],
                ),
                here,
            )
        if args.also_random:
            print("===== TEST dest_policy=random =====", flush=True)
            _run(attack_cmd("random", "rho_random.csv", 1, rho, csv_dir), here)
        if args.also_oracle:
            print("===== TEST dest_policy=adaptive (oracle) =====", flush=True)
            _run(attack_cmd("adaptive", "rho_adaptive.csv", 10, rho, csv_dir), here)
        if args.also_oracle_s1:
            print("===== TEST dest_policy=adaptive steps=1 =====", flush=True)
            _run(attack_cmd("adaptive", "rho_adaptive_s1.csv", 1, rho, csv_dir), here)

    print("DONE", out_root.resolve())


if __name__ == "__main__":
    main()
