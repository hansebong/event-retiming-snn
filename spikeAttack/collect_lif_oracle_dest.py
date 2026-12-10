"""Collect Adaptive oracle dest + LIF features on CIFAR / Gesture train (T=10).

CIFAR: official Spike-Retiming ckpt. Gesture: the ResNet18 you trained.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from dest_selector import oracle_dest_from_grad  # noqa: E402
from eval_lif_resnet18_cifar10dvs import (  # noqa: E402
    DatasetSplitter,
    DatasetWrapper,
    DVStransform,
    _resolve_cifar10dvs_dir,
)
from lif_dest_features import extract_lif_selector_features  # noqa: E402
from lif_resnet18 import ResNet18, load_resnet18_state  # noqa: E402
from neuspike_objective import SpikeHookTracker, find_spiking_modules  # noqa: E402
from run_lif_resnet18_adaptive_smoke import (  # noqa: E402
    BTCHWVictim,
    forward_logits_spikes,
    prepare_lif_for_attack,
)
from train_lif_resnet18_dvs128gesture import (  # noqa: E402
    _ensure_modern_gesture_frames,
    _resolve_gesture_dir,
)


def parse_args():
    p = argparse.ArgumentParser(description="Collect LIF CIFAR oracle dest")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument(
        "--dataset",
        choices=["CIFAR10DVS", "DVS128Gesture"],
        default="CIFAR10DVS",
    )
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="")
    p.add_argument("--out_dir", default="results_lif_cifar_selector/oracle_dest_train")
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    n_cls = 11 if args.dataset == "DVS128Gesture" else 10
    raw = ResNet18(num_classes=n_cls, img_size=(2, 128, 128))
    load_resnet18_state(raw, args.checkpoint, map_location="cpu")
    victim = BTCHWVictim(raw).to(device)
    victim.eval()
    prepare_lif_for_attack(victim)
    tracker = SpikeHookTracker(find_spiking_modules(victim), detach=False)

    tfm = DVStransform(transform=transforms.Resize(size=(128, 128), antialias=True))
    if args.dataset == "DVS128Gesture":
        from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

        dataset_dir = _resolve_gesture_dir(args.data_root)
        _ensure_modern_gesture_frames(dataset_dir, args.T)
        raw_ds = DVS128Gesture(
            dataset_dir, train=True, data_type="frame", frames_number=args.T, split_by="number"
        )
        train_set = DatasetWrapper(raw_ds, tfm)
    else:
        from spikingjelly.datasets.cifar10_dvs import CIFAR10DVS

        dataset_dir = _resolve_cifar10dvs_dir(args.data_root)
        raw_ds = CIFAR10DVS(dataset_dir, data_type="frame", frames_number=args.T, split_by="number")
        train_set = DatasetWrapper(DatasetSplitter(raw_ds, 0.9, train=True), tfm)
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=False,
    )
    print("collect LIF oracle: train_len={} batches={} -> {}".format(
        len(train_set), args.num_batches, args.out_dir
    ))

    n_saved = 0
    n_loc = 0
    for bi, (images, labels) in enumerate(loader):
        if bi >= int(args.num_batches):
            break
        x = images.to(device).float()
        y = labels.to(device)
        feat = extract_lif_selector_features(victim.net, x)
        x_var = x.detach().requires_grad_(True)
        _logits, _spk, score = forward_logits_spikes(victim, x_var, tracker, args.T)
        if not score.requires_grad:
            print("batch{} skip: no grad_fn".format(bi), flush=True)
            continue
        grad = torch.autograd.grad(score, x_var, retain_graph=False, create_graph=False)[0]
        if grad is None or float(grad.abs().max().item()) <= 1e-12:
            print("batch{} skip: weak grad".format(bi), flush=True)
            continue
        dest, mask, dest_score = oracle_dest_from_grad(x.detach(), grad.detach())
        n_ok = int(mask.sum().item())
        n_loc += n_ok
        torch.save(
            {
                "feat": feat.detach().cpu().half(),
                "dest": dest.detach().cpu().short(),
                "dest_score": dest_score.detach().cpu().half(),
                "mask": mask.detach().cpu(),
                "y": y.detach().cpu(),
            },
            os.path.join(args.out_dir, "batch{:04d}.pt".format(bi)),
        )
        n_saved += int(x.shape[0])
        mode_t = int(torch.bincount(dest[mask].reshape(-1).cpu()).argmax().item()) if n_ok else -1
        print(
            "batch{} n={} labeled_loc={} dest_mode_t={}".format(bi, int(x.shape[0]), n_ok, mode_t),
            flush=True,
        )

    torch.save(
        {
            "dataset": args.dataset,
            "eval_split": "train",
            "T": args.T,
            "n_samples": n_saved,
            "n_labeled_loc": n_loc,
        },
        os.path.join(args.out_dir, "meta.pt"),
    )
    print("saved {} samples, {} labeled locations -> {}".format(n_saved, n_loc, args.out_dir))


if __name__ == "__main__":
    main()
