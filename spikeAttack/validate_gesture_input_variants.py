"""Diagnose why Gesture clean Acc is ~35% instead of the stored 96.59%.

Loads the official modern frames once, then evaluates the same samples under
pool / spatial / polarity variants. This distinguishes a rebuild mismatch
(MaxPool vs AvgPool) from a frame-coordinate mismatch.
"""

from __future__ import annotations

import argparse

import torch

import attack_plif_temporal_sparse_cifar10dvs as attack


def parse_args():
    p = argparse.ArgumentParser(description="Gesture clean-acc input variants")
    p.add_argument("--plif_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--per_class", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=11)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def _transform(x: torch.Tensor, name: str) -> torch.Tensor:
    # x: [B, T, 2, H, W]
    if name == "as_is":
        return x
    if name == "flip_x":
        return torch.flip(x, dims=[-1])
    if name == "flip_y":
        return torch.flip(x, dims=[-2])
    if name == "flip_xy":
        return torch.flip(x, dims=[-2, -1])
    if name == "swap_polarity":
        return x[:, :, [1, 0]]
    if name == "rot90":
        return torch.rot90(x, 1, dims=(-2, -1))
    raise ValueError(name)


@torch.no_grad()
def _eval_acc(net, functional, loader, transform_name: str, device, T: int) -> float:
    correct = 0
    total = 0
    for batch in loader:
        x, y = batch[0].to(device).float(), batch[1].to(device)
        x = attack._ensure_btnchw(x, T)
        x = _transform(x, transform_name)
        functional.reset_net(net)
        pred = net(x).argmax(1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    return correct / max(total, 1)


def main():
    args = parse_args()
    plif_root = attack._resolve_plif_root(args.plif_root)
    functional = attack._setup_plif_imports(plif_root)
    device = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    print("ckpt type:", type(ckpt).__name__)
    if isinstance(ckpt, dict):
        print("ckpt keys:", sorted(ckpt.keys()))
        print("ckpt metrics:", ckpt.get("metrics"))
        for key in ("use_max_pool", "T", "channels", "number_layer", "init_tau"):
            if key in ckpt:
                print("ckpt {}: {}".format(key, ckpt[key]))

    loader = attack.make_dvs128gesture_loader(
        args.data_root,
        args.batch_size,
        T=args.T,
        split_by="number",
        normalization="None",
        train=False,
        balanced_per_class=args.per_class,
        balanced_seed=args.seed,
    )

    transforms = ["as_is", "flip_x", "flip_y", "flip_xy", "swap_polarity", "rot90"]
    print("\n=== GESTURE INPUT VARIANT CLEAN ACC ===")
    print("n = {} ({} per class)".format(11 * args.per_class, args.per_class))

    for use_max_pool in (True, False):
        net, meta = attack.load_plif_ckpt(
            args.checkpoint,
            device,
            plif_root,
            T=args.T,
            channels=128,
            number_layer=5,
            init_tau=2.0,
            use_plif=True,
            use_max_pool=use_max_pool,
            detach_reset=True,
            dataset="DVS128Gesture",
        )
        net.eval()
        print(
            "\npool={} inferred_layers={} metrics={}".format(
                "MaxPool" if use_max_pool else "AvgPool",
                meta.get("number_layer"),
                meta.get("metrics"),
            )
        )
        for name in transforms:
            acc = _eval_acc(net, functional, loader, name, device, args.T)
            print("  {:14s}  clean_acc={:.4f}".format(name, acc))


if __name__ == "__main__":
    main()
