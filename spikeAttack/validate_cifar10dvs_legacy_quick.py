"""Quickly validate a PLIF CIFAR10-DVS checkpoint with true legacy decoding.

Sweeps coordinate mapping, polarity, spatial transforms, pooling, and any
on-disk cached frame folders. Target is checkpoint test_acc ~0.733.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import attack_plif_temporal_sparse_cifar10dvs as attack


CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def parse_args():
    p = argparse.ArgumentParser(description="Quick true-legacy CIFAR10-DVS validation")
    p.add_argument("--plif_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--per_class", type=int, default=3, help="Balanced samples per class")
    p.add_argument("--batch_size", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--number_layer", type=int, default=4)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def _skip_header(fp) -> int:
    pos = 0
    while True:
        line = fp.readline()
        if not line:
            return pos
        try:
            is_header = line.decode().strip().startswith("#")
        except UnicodeDecodeError:
            is_header = False
        if not is_header:
            return pos
        pos += len(line)


def read_events(path: Path, mapping: str, invert_p: bool):
    """Decode raw events with the requested SpikingJelly coordinate mapping."""
    with path.open("rb") as fp:
        pos = _skip_header(fp)
        fp.seek(pos)
        data = np.frombuffer(fp.read(), dtype=">u4")
    if data.size % 2:
        raise ValueError("Odd uint32 count in {}".format(path))
    addr = data[::2]
    t = data[1::2]
    raw_x = (addr & 0xFE) >> 1
    raw_y = (addr & 0x7F00) >> 8
    raw_p = addr & 1
    if mapping == "legacy":
        x = 127 - raw_x
        y = raw_y
    else:
        x = 127 - raw_y
        y = 127 - raw_x
    p = (1 - raw_p.astype(np.int64)) if invert_p else raw_p.astype(np.int64)
    return {
        "t": t,
        "x": x.astype(np.int64),
        "y": y.astype(np.int64),
        "p": p,
    }


def integrate_number(events, T: int, H: int = 128, W: int = 128):
    n = int(events["t"].size)
    step = max(n // int(T), 1)
    frames = np.zeros((T, 2, H * W), dtype=np.float32)
    for ti in range(T):
        left = ti * step
        right = n if ti == T - 1 else min(left + step, n)
        x = events["x"][left:right]
        y = events["y"][left:right]
        p = events["p"][left:right]
        for polarity in (0, 1):
            positions = y[p == polarity] * W + x[p == polarity]
            frames[ti, polarity] = np.bincount(
                positions, minlength=H * W
            ).astype(np.float32)
    return frames.reshape(T, 2, H, W)


def _dataset_root(data_root: str) -> Path:
    root = Path(data_root)
    nested = root / "CIFAR10DVS"
    return nested if nested.is_dir() else root


def _raw_file(root: Path, class_name: str, index: int) -> Path:
    filename = "cifar10_{}_{}.aedat".format(class_name, index)
    for folder in ("extract", "events"):
        path = root / folder / class_name / filename
        if path.is_file():
            return path
    raise FileNotFoundError(
        "{} not found under {}/{{extract,events}}/{}".format(
            filename, root, class_name
        )
    )


def _transform(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "as_is":
        return x
    if name == "flip_x":
        return torch.flip(x, dims=[-1])
    if name == "flip_y":
        return torch.flip(x, dims=[-2])
    if name == "flip_xy":
        return torch.flip(x, dims=[-2, -1])
    if name == "swap_p":
        return x[:, :, [1, 0]]
    if name == "rot90":
        return torch.rot90(x, 1, dims=(-2, -1))
    raise ValueError(name)


@torch.no_grad()
def _acc(net, functional, x, y):
    functional.reset_net(net)
    pred = net(x).argmax(1)
    return int((pred == y).sum().item()), int(y.numel())


def _scan_frame_dirs(root: Path) -> None:
    print("=== CIFAR10DVS DIR SCAN ===")
    print("root:", root)
    if not root.is_dir():
        print("MISSING")
        return
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        npy = sum(1 for _ in child.rglob("*.npy"))
        npz = sum(1 for _ in child.rglob("*.npz"))
        aedat = sum(1 for _ in child.rglob("*.aedat"))
        if npy or npz or aedat:
            print(
                "  {:55s} npy={:5d} npz={:5d} aedat={:5d}".format(
                    child.name, npy, npz, aedat
                )
            )


def _load_cached_frame(path: Path) -> np.ndarray:
    data = np.load(str(path), allow_pickle=True)
    if isinstance(data, np.lib.npyio.NpzFile):
        if "frames" in data.files:
            arr = data["frames"]
        elif "arr_0" in data.files:
            arr = data["arr_0"]
        else:
            arr = data[data.files[0]]
        data.close()
        return np.asarray(arr)
    return np.asarray(data)


def _eval_tensor_batch(net, functional, xs, ys, device, T, transform, batch_size):
    correct = 0
    total = 0
    for i in range(0, len(xs), batch_size):
        x = torch.from_numpy(np.stack(xs[i : i + batch_size])).to(device).float()
        y = torch.tensor(ys[i : i + batch_size], dtype=torch.long, device=device)
        x = attack._ensure_btnchw(x, T)
        x = _transform(x, transform)
        c, n = _acc(net, functional, x, y)
        correct += c
        total += n
    return correct / max(total, 1), correct, total


def main():
    args = parse_args()
    if args.per_class <= 0 or args.per_class > 100:
        raise SystemExit("--per_class must be in 1..100")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")

    plif_root = attack._resolve_plif_root(args.plif_root)
    functional = attack._setup_plif_imports(plif_root)
    device = torch.device(args.device)
    root = _dataset_root(args.data_root)
    _scan_frame_dirs(root)

    rng = np.random.RandomState(args.seed)
    selected = {}
    for label, class_name in enumerate(CLASSES):
        selected[label] = sorted(
            int(v)
            for v in rng.choice(
                np.arange(900, 1000), size=args.per_class, replace=False
            )
        )
    print("selected legacy test indices:", selected)

    decoded = {}
    for mapping in ("legacy", "modern"):
        for invert_p in (True, False):
            xs, ys = [], []
            for label, class_name in enumerate(CLASSES):
                for index in selected[label]:
                    path = _raw_file(root, class_name, index)
                    xs.append(integrate_number(read_events(path, mapping, invert_p), args.T))
                    ys.append(label)
            decoded[(mapping, invert_p)] = (xs, ys)

    transforms = ["as_is", "flip_x", "flip_y", "flip_xy", "swap_p", "rot90"]
    print("\n=== AEDAT DECODE + TRANSFORM / POOL ===")
    print("checkpoint target test_acc=0.733; n={}".format(10 * args.per_class))
    for use_max_pool in (True, False):
        net, meta = attack.load_plif_ckpt(
            args.checkpoint,
            device,
            plif_root,
            T=args.T,
            channels=args.channels,
            number_layer=args.number_layer,
            init_tau=2.0,
            use_plif=True,
            use_max_pool=use_max_pool,
            detach_reset=True,
            dataset="CIFAR10DVS",
        )
        net.eval()
        pool = "MaxPool" if use_max_pool else "AvgPool"
        print("\npool={} metrics={}".format(pool, meta.get("metrics")))
        for mapping, invert_p in (
            ("legacy", True),
            ("legacy", False),
            ("modern", True),
            ("modern", False),
        ):
            xs, ys = decoded[(mapping, invert_p)]
            recipe = "{}_p{}".format(mapping, "invert" if invert_p else "raw")
            for name in transforms:
                acc, c, n = _eval_tensor_batch(
                    net, functional, xs, ys, device, args.T, name, args.batch_size
                )
                print(
                    "  {:14s} {:10s}  clean_acc={:.4f} ({}/{})".format(
                        recipe, name, acc, c, n
                    )
                )

    print("\n=== CACHED FRAME FOLDERS (same indices) ===")
    cache_roots = []
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name.startswith("frames"):
                cache_roots.append(child)
    if not cache_roots:
        print("no frames* folders")
    net, _ = attack.load_plif_ckpt(
        args.checkpoint,
        device,
        plif_root,
        T=args.T,
        channels=args.channels,
        number_layer=args.number_layer,
        init_tau=2.0,
        use_plif=True,
        use_max_pool=True,
        detach_reset=True,
        dataset="CIFAR10DVS",
    )
    net.eval()
    for frames_root in cache_roots:
        xs, ys = [], []
        missing = 0
        for label, class_name in enumerate(CLASSES):
            for index in selected[label]:
                cands = [
                    frames_root / class_name / "cifar10_{}_{}.npz".format(class_name, index),
                    frames_root / class_name / "cifar10_{}_{}.npy".format(class_name, index),
                    frames_root / "test" / class_name / "cifar10_{}_{}.npz".format(class_name, index),
                    frames_root / str(label) / "{}.npz".format(index),
                ]
                path = next((p for p in cands if p.is_file()), None)
                if path is None:
                    missing += 1
                    continue
                xs.append(_load_cached_frame(path))
                ys.append(label)
        if not xs:
            print("{:55s} no matching files (missing={})".format(frames_root.name, missing))
            continue
        for name in ("as_is", "swap_p", "flip_x", "flip_y"):
            acc, c, n = _eval_tensor_batch(
                net, functional, xs, ys, device, args.T, name, args.batch_size
            )
            print(
                "{:40s} {:8s} clean_acc={:.4f} ({}/{}) missing={}".format(
                    frames_root.name, name, acc, c, n, missing
                )
            )


if __name__ == "__main__":
    main()
