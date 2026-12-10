"""
Verify clean-vs-clean spike variation for CIFAR-10 VGG11 SNN.

Compares Sparse spike increase against natural run-to-run variation.

Important: layerwise_spikeattack_analysis VGG11 eval uses
forward_with_total_spike_tracking, which replaces PoissonGenerator with
IdentityInput. This script measures that path first, then optionally Poisson.

Example:

  python verify_spike_stochasticity.py \\
    --data_root /path/to/CIFAR-10Dataset/CIFAR-10Dataset \\
    --ckpt /path/to/snn_vgg11_cifar10_100.pth \\
    --arch VGG11 --batch_size 16 --num_batches 2 --repeats 5
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import model_loader
from layerwise_spikeattack_analysis import forward_with_total_spike_tracking
from utils import normalization_defaults, normalization_function, resolve_cifar_root


def parse_args():
    p = argparse.ArgumentParser(description="Clean-vs-clean spike stochasticity check")
    p.add_argument("--seed", default=2, type=int)
    p.add_argument("--dataset", default="CIFAR10", type=str)
    p.add_argument("--arch", default="VGG11", type=str)
    p.add_argument("--batch_size", default=16, type=int)
    p.add_argument("--num_batches", default=2, type=int)
    p.add_argument("--repeats", default=5, type=int)
    p.add_argument("--data_root", default="", type=str)
    p.add_argument("--ckpt", required=True, type=str)
    p.add_argument("--ntr_alpha", default=0.9, type=float)
    p.add_argument(
        "--sparse_delta_pct",
        default=0.7087,
        type=float,
        help="Reported Sparse Spike Increase %% for comparison",
    )
    return p.parse_args()


def load_fixed_batch(args, mean, std, device):
    data_root, download = resolve_cifar_root(args.data_root, dataset=args.dataset)
    transform = transforms.Compose([transforms.ToTensor()])
    if args.dataset.upper() == "CIFAR100":
        ds = datasets.CIFAR100(root=data_root, train=False, download=download, transform=transform)
    else:
        ds = datasets.CIFAR10(root=data_root, train=False, download=download, transform=transform)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=True)
    images_list, labels_list = [], []
    for i, (images, labels) in enumerate(loader):
        if i >= args.num_batches:
            break
        images_list.append(images)
        labels_list.append(labels)
    images = torch.cat(images_list, dim=0).to(device)
    labels = torch.cat(labels_list, dim=0).to(device)
    x_norm = normalization_function(images, mean, std)
    return images, labels, x_norm


def total_spikes_identity(model, x_norm, ntr_alpha):
    with torch.no_grad():
        _logits, metrics, _, _, _ = forward_with_total_spike_tracking(
            model, x_norm, ntr_alpha=ntr_alpha, collect_timestep=False
        )
    if "total_spikes" in metrics:
        return float(metrics["total_spikes"])
    return float(sum(v for k, v in metrics.items() if k != "total_spikes"))


def total_spikes_poisson(model, x_norm):
    mod = model.module
    total = x_norm.new_tensor(0.0)
    orig_act = mod.act_func

    def tracked(mem_thr, last_spike):
        out = orig_act(mem_thr, last_spike)
        nonlocal total
        total = total + out.detach().sum()
        return out

    mod.act_func = tracked
    try:
        with torch.no_grad():
            _ = model(x_norm)
    finally:
        mod.act_func = orig_act
    return float(total.item())


def summarize(name, values, sparse_delta_pct):
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=0))
    amin = float(arr.min())
    amax = float(arr.max())
    rel = 100.0 * std / mean if mean > 0 else 0.0
    span_pct = 100.0 * (amax - amin) / mean if mean > 0 else 0.0
    print("===== {} =====".format(name))
    for i, v in enumerate(values, 1):
        print("Run {} Total Spikes: {:.1f}".format(i, v))
    print("Mean Total Spikes: {:.1f}".format(mean))
    print("Std Total Spikes: {:.1f}".format(std))
    print("Min / Max: {:.1f} / {:.1f}".format(amin, amax))
    print("Run-to-run relative variation (100*std/mean) (%): {:.6f}".format(rel))
    print("Min-Max relative span (100*(max-min)/mean) (%): {:.6f}".format(span_pct))
    ratio_std = (sparse_delta_pct / rel) if rel > 1e-12 else float("inf")
    ratio_span = (sparse_delta_pct / span_pct) if span_pct > 1e-12 else float("inf")
    print(
        "Compare to Sparse Spike Increase {:.4f}%: vs_std={:.2f}x, vs_span={:.2f}x".format(
            sparse_delta_pct, ratio_std, ratio_span
        )
    )
    if rel < 1e-8 and span_pct < 1e-8:
        print("Judgement: deterministic under this encoding (variation ~ 0).")
    elif sparse_delta_pct > 3.0 * max(rel, span_pct):
        print("Judgement: Sparse increase is LARGE vs clean stochastic variation.")
    elif sparse_delta_pct > max(rel, span_pct):
        print("Judgement: Sparse increase exceeds clean variation, but margin is modest.")
    else:
        print("Judgement: Sparse increase is NOT clearly larger than clean variation.")
    print()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = normalization_defaults(args.dataset)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    snn_thresholds = [20.76, 2.69, 2.33, 0.28, 1.14]
    model = model_loader.load(
        "snnbp",
        args.batch_size,
        args.ckpt,
        snn_thresholds,
        architecture=args.arch,
        dataset=args.dataset,
    )
    model = model.to(device)
    model.eval()

    images, labels, x_norm = load_fixed_batch(args, mean, std, device)
    print("Fixed samples: {}".format(images.size(0)))
    print("ckpt: {}".format(args.ckpt))
    print("Note: layerwise VGG11 spike eval uses IdentityInput (Poisson OFF).")
    print()

    print("########## Condition B: fixed seed, Identity (matches layerwise eval) ##########")
    vals = []
    for _ in range(args.repeats):
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        vals.append(total_spikes_identity(model, x_norm, args.ntr_alpha))
    summarize("Identity + fixed seed", vals, args.sparse_delta_pct)

    print("########## Condition A: changing seed each run, Identity ##########")
    vals = []
    for r in range(args.repeats):
        torch.manual_seed(args.seed + 1000 + r)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + 1000 + r)
        vals.append(total_spikes_identity(model, x_norm, args.ntr_alpha))
    summarize("Identity + varying seed", vals, args.sparse_delta_pct)

    print("########## Contrast: Poisson encoding ON (NOT used by current layerwise CSV) ##########")
    print("########## Condition B: fixed seed, Poisson ##########")
    vals = []
    for _ in range(args.repeats):
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        vals.append(total_spikes_poisson(model, x_norm))
    summarize("Poisson + fixed seed", vals, args.sparse_delta_pct)

    print("########## Condition A: changing seed each run, Poisson ##########")
    vals = []
    for r in range(args.repeats):
        torch.manual_seed(args.seed + 2000 + r)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + 2000 + r)
        vals.append(total_spikes_poisson(model, x_norm))
    summarize("Poisson + varying seed", vals, args.sparse_delta_pct)

    print("===== Final note =====")
    print(
        "If Identity variation ~ 0, Sparse +{:.4f}% on the reported layerwise path "
        "is not explained by Poisson encoding randomness.".format(args.sparse_delta_pct)
    )


if __name__ == "__main__":
    main()
