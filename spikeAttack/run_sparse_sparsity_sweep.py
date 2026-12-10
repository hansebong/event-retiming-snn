"""
Sparse sparsity_ratio sweep for CIFAR-10 VGG11 (phase-1 validation).

Runs layerwise_spikeattack_analysis.py for each ratio and prints a comparison table.

Example:

  python run_sparse_sparsity_sweep.py \\
    --data_root .../CIFAR-10Dataset/CIFAR-10Dataset \\
    --ckpt .../snn_vgg11_cifar10_100.pth \\
    --arch VGG11 --dataset CIFAR10 \\
    --ratios 0.005,0.01,0.02,0.05
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys


def parse_args():
    p = argparse.ArgumentParser(description="Sparse ratio sweep wrapper")
    p.add_argument("--project_root", default=os.path.dirname(os.path.abspath(__file__)))
    p.add_argument("--data_root", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--dataset", default="CIFAR10")
    p.add_argument("--arch", default="VGG11")
    p.add_argument("--batch_size", default=16, type=int)
    p.add_argument("--num_batches", default=2, type=int)
    p.add_argument("--epsilon", default=8, type=int)
    p.add_argument("--eps_iter", default=2, type=int)
    p.add_argument("--pgd_steps", default=7, type=int)
    p.add_argument("--seed", default=2, type=int)
    p.add_argument("--ratios", default="0.005,0.01,0.02,0.05")
    p.add_argument("--paired_eval_seed", default=2, type=int,
                   help="Passed through to layerwise for clean/adv paired RNG.")
    return p.parse_args()


def _f(pat, text, default=None):
    m = re.search(pat, text)
    if not m:
        return default
    return float(m.group(1))


def parse_summary(text):
    return {
        "clean_acc": _f(r"Clean Accuracy:\s*([-+0-9.]+)", text),
        "adv_acc": _f(r"Adversarial Accuracy:\s*([-+0-9.]+)", text),
        "acc_drop": _f(r"Accuracy Drop:\s*([-+0-9.]+)", text),
        "clean_spikes": _f(r"Clean Total Spikes:\s*([-+0-9.]+)", text),
        "adv_spikes": _f(r"Adversarial Total Spikes:\s*([-+0-9.]+)", text),
        "spike_inc": _f(r"Spike Increase \(%\):\s*([-+0-9.]+)", text),
        "modified": _f(r"Modified Input Elements:\s*([-+0-9.]+)", text),
        "pert_ratio": _f(r"Perturbation Ratio \(%\):\s*([-+0-9.]+)", text),
        "linf": _f(r"Linf=([-+0-9.eE]+)", text),
        "l2": _f(r"L2=([-+0-9.eE]+)", text),
        "l1": _f(r"L1=([-+0-9.eE]+)", text),
    }


def main():
    args = parse_args()
    os.chdir(args.project_root)
    ratios = [float(x.strip()) for x in args.ratios.split(",") if x.strip()]
    rows = []

    for ratio in ratios:
        cmd = [
            sys.executable, "layerwise_spikeattack_analysis.py",
            "--dataset", args.dataset,
            "--arch", args.arch,
            "--source", "snnbp",
            "--target", "snnbp",
            "--source_ckpt", args.ckpt,
            "--target_ckpt", args.ckpt,
            "--data_root", args.data_root,
            "--attack", "sparse",
            "--objective", "spike_max",
            "--spike_form", "eq7",
            "--epsilon", str(args.epsilon),
            "--eps_iter", str(args.eps_iter),
            "--pgd_steps", str(args.pgd_steps),
            "--sparsity_ratio", str(ratio),
            "--batch_size", str(args.batch_size),
            "--num_batches", str(args.num_batches),
            "--seed", str(args.seed),
            "--paired_eval_seed", str(args.paired_eval_seed),
            "--out_csv", "sparse_sweep_ratio_{}.csv".format(str(ratio).replace(".", "p")),
        ]
        print("Running sparsity_ratio={} ...".format(ratio), flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        text = (r.stdout or "") + "\n" + (r.stderr or "")
        if r.returncode != 0:
            print("FAILED ratio={} rc={}".format(ratio, r.returncode))
            print(text[-3000:])
            rows.append({"ratio": ratio, "error": True})
            continue
        s = parse_summary(text)
        s["ratio"] = ratio
        s["error"] = False
        rows.append(s)
        print(
            "  modified={:.1f} pert%={:.4f} spike%={:.4f} acc_drop={:.4f}".format(
                s["modified"] or -1,
                s["pert_ratio"] or -1,
                s["spike_inc"] or -1,
                s["acc_drop"] or -1,
            ),
            flush=True,
        )

    print()
    print("========== Sparse Ratio Sweep Table ==========")
    hdr = (
        "sparsity_ratio | Modified | PertRatio% | CleanAcc | AdvAcc | AccDrop | "
        "CleanSpikes | AdvSpikes | SpikeInc% | Linf | L2 | L1"
    )
    print(hdr)
    print("-" * len(hdr))
    for s in rows:
        if s.get("error"):
            print("{:14} | FAILED".format(s["ratio"]))
            continue
        print(
            "{:14.4f} | {:8.1f} | {:10.4f} | {:8.4f} | {:6.4f} | {:7.4f} | "
            "{:11.1f} | {:10.1f} | {:9.4f} | {:.6f} | {:.6f} | {:.6f}".format(
                s["ratio"],
                s["modified"] or 0.0,
                s["pert_ratio"] or 0.0,
                s["clean_acc"] or 0.0,
                s["adv_acc"] or 0.0,
                s["acc_drop"] or 0.0,
                s["clean_spikes"] or 0.0,
                s["adv_spikes"] or 0.0,
                s["spike_inc"] or 0.0,
                s["linf"] or 0.0,
                s["l2"] or 0.0,
                s["l1"] or 0.0,
            )
        )
    print("==============================================")


if __name__ == "__main__":
    main()
