"""Event-frame datasets (integer counts, [T,2,128,128]) and shared CLI args.

Local layout (tonic raw data + SEW frame cache), e.g. Datasets/neuromorphic:
  CIFAR10DVS/CIFAR10DVS/*.aedat4      CIFAR10DVS/sew_dts_cache/cifar10dvs_T{T}/*.npy
  DVS128Gesture/DVSGesture/ibmGesture* DVS128Gesture/sew_dts_cache/dvs128gesture_T{T}_{train,test}/*.npy
Frames = spikingjelly integrate_events_by_fixed_frames_number(split_by='number').
CIFAR10-DVS split (SEW ResNet): per class, first ceil(90%) train, rest test.
"""

from __future__ import annotations

import argparse
import math
import os

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

NUM_CLASSES = {
    "CIFAR10DVS": 10,
    "DVS128Gesture": 11,
    "NMNIST": 10,
    "NCALTECH101": 101,
    "SHD": 20,
    "synthetic": 10,
}
SENSOR_HW = {
    "CIFAR10DVS": (128, 128),
    "DVS128Gesture": (128, 128),
    "NMNIST": (34, 34),
    "NCALTECH101": (240, 180),
    "SHD": (700, 1),
}
DEFAULT_ROOT = "/home/srl/baekchaesun/Datasets/neuromorphic"


class FrameCache(Dataset):
    """Frames of a tonic event dataset, cached as uint16 .npy per index."""

    def __init__(
        self,
        base,
        t_len: int,
        cache_dir: str,
        hw: int = 128,
        hh: int = None,
        split_by: str = "number",
        sensor_hw: int = None,
        sensor_hh: int = None,
    ):
        self.base, self.t_len, self.cache_dir, self.hw = base, t_len, cache_dir, hw
        self.hh = int(hw if hh is None else hh)
        self.split_by = split_by
        self.sensor_hw = int(self.hw if sensor_hw is None else sensor_hw)
        self.sensor_hh = int(self.hh if sensor_hh is None else sensor_hh)
        os.makedirs(cache_dir, exist_ok=True)
        self.labels = [int(y) for y in base.targets]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        path = os.path.join(self.cache_dir, "{:05d}.npy".format(i))
        if os.path.exists(path):
            frames = np.load(path)
        else:
            from spikingjelly.datasets import integrate_events_by_fixed_frames_number

            ev, _ = self.base[i]
            ev = {
                "t": np.asarray(ev["t"]),
                "x": np.clip(np.asarray(ev["x"]), 0, self.sensor_hw - 1),
                "y": np.clip(np.asarray(ev["y"]), 0, self.sensor_hh - 1),
                "p": np.asarray(ev["p"]).astype(np.int64),
            }
            frames = integrate_events_by_fixed_frames_number(
                ev, self.split_by, self.t_len, self.sensor_hh, self.sensor_hw
            )
            if self.sensor_hh != self.hh or self.sensor_hw != self.hw:
                from torch.nn import functional as F

                ten = torch.from_numpy(np.asarray(frames, dtype=np.float32))
                ten = F.interpolate(ten, size=(self.hh, self.hw), mode="bilinear", align_corners=False)
                sh = self.sensor_hh / float(self.hh)
                sw = self.sensor_hw / float(self.hw)
                if sh == int(sh) and sw == int(sw):
                    ten = (ten * (sh * sw)).round()
                frames = ten.numpy()
            np.save(path + ".tmp.npy", np.asarray(frames, dtype=np.float32))
            os.replace(path + ".tmp.npy", path)
        return torch.from_numpy(np.asarray(frames, dtype=np.float32)), self.labels[i]


def class_split(ds: FrameCache, train: bool, ratio: float = 0.9) -> Subset:
    by_class = {}
    for i, y in enumerate(ds.labels):
        by_class.setdefault(y, []).append(i)
    idx = []
    for y in sorted(by_class):
        cut = math.ceil(len(by_class[y]) * ratio)
        idx += by_class[y][:cut] if train else by_class[y][cut:]
    return Subset(ds, idx)


class SyntheticEvents(Dataset):
    """Poisson event frames for offline smoke tests (no dataset, no ckpt)."""

    def __init__(self, n: int, t_len: int, hw: int, n_classes: int, seed: int):
        self.n, self.t_len, self.hw, self.n_classes, self.seed = n, t_len, hw, n_classes, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + i)
        rate = torch.rand(2, self.hw, self.hw, generator=g) * 0.8
        env = 0.3 + torch.rand(self.t_len, generator=g)
        x = torch.poisson(env[:, None, None, None] * rate[None], generator=g)
        return x, i % self.n_classes


def per_class_indices(labels, n_per: int, seed: int):
    """Up to n_per indices from each class. Order is class-major, shuffled within class."""
    by = {}
    for i, y in enumerate(labels):
        by.setdefault(int(y), []).append(i)
    g = torch.Generator().manual_seed(int(seed))
    idx = []
    for y in sorted(by):
        pool = by[y]
        order = torch.randperm(len(pool), generator=g).tolist()
        idx.extend(pool[j] for j in order[: min(int(n_per), len(pool))])
    return idx


def _frame_box(args, default_hw: int, default_hh: int = None):
    """Return hw, hh, split_by, sensor_hw, sensor_hh for this dataset."""
    hh0 = default_hw if default_hh is None else default_hh
    hw = int(getattr(args, "frame_hw", 0) or default_hw)
    hh = int(getattr(args, "frame_hh", 0) or hh0)
    split_by = getattr(args, "frame_split", "number") or "number"
    sensor = SENSOR_HW.get(args.dataset, (default_hw, hh0))
    return hw, hh, split_by, sensor[0], sensor[1]


def _cache_dir(root, dataset, stem, t_len, hw, hh, split_by, default_hw, default_hh=None, sensor_hw=None, sensor_hh=None):
    hh0 = default_hw if default_hh is None else default_hh
    path = os.path.join(root, dataset, "sew_dts_cache", stem)
    if hw != default_hw or hh != hh0 or split_by != "number":
        path += "_{}x{}_{}".format(hh, hw, split_by)
    if sensor_hw is not None and (int(hw) != int(sensor_hw) or int(hh) != int(sensor_hh)):
        path += "_count4"
    return path


def make_dataset(args, train: bool) -> Dataset:
    name, root, t_len = args.dataset, args.data_root, args.T
    if name == "synthetic":
        return SyntheticEvents(args.synthetic_n, t_len, args.synthetic_hw, 10, 0 if train else 1)
    import tonic

    if name == "CIFAR10DVS":
        base = tonic.datasets.CIFAR10DVS(save_to=os.path.join(root, "CIFAR10DVS"))
        hw, hh, split_by, sw, sh = _frame_box(args, 128)
        cache = _cache_dir(root, "CIFAR10DVS", "cifar10dvs_T{}".format(t_len), t_len, hw, hh, split_by, 128, sensor_hw=sw, sensor_hh=sh)
        return class_split(FrameCache(base, t_len, cache, hw, hh, split_by, sw, sh), train)
    if name == "DVS128Gesture":
        base = tonic.datasets.DVSGesture(save_to=os.path.join(root, "DVS128Gesture"), train=train)
        split = "train" if train else "test"
        hw, hh, split_by, sw, sh = _frame_box(args, 128)
        cache = _cache_dir(
            root, "DVS128Gesture", "dvs128gesture_T{}_{}".format(t_len, split),
            t_len, hw, hh, split_by, 128, sensor_hw=sw, sensor_hh=sh,
        )
        return FrameCache(base, t_len, cache, hw, hh, split_by, sw, sh)
    if name == "NMNIST":
        base = tonic.datasets.NMNIST(save_to=os.path.join(root, "NMNIST"), train=train)
        split = "train" if train else "test"
        hw, hh, split_by, sw, sh = _frame_box(args, 34)
        cache = _cache_dir(
            root, "NMNIST", "nmnist_T{}_{}".format(t_len, split),
            t_len, hw, hh, split_by, 34, sensor_hw=sw, sensor_hh=sh,
        )
        return FrameCache(base, t_len, cache, hw, hh, split_by, sw, sh)
    if name == "NCALTECH101":
        base = tonic.datasets.NCALTECH101(save_to=os.path.join(root, "NCALTECH101"))
        hw, hh, split_by, sw, sh = _frame_box(args, 240, 180)
        cache = _cache_dir(
            root, "NCALTECH101", "ncaltech101_T{}".format(t_len),
            t_len, hw, hh, split_by, 240, 180, sensor_hw=sw, sensor_hh=sh,
        )
        return class_split(FrameCache(base, t_len, cache, hw, hh, split_by, sw, sh), train)
    if name == "SHD":
        # Cochlea events are (channel, time). Treat the channel as x, with y=0 and p=0,
        # so retiming still moves spikes only in time at a fixed frequency.
        raw = tonic.datasets.SHD(save_to=os.path.join(root, "SHD"), train=train)
        base = _CochleaAsImage(raw)
        split = "train" if train else "test"
        cache = os.path.join(root, "SHD", "sew_dts_cache", "shd_T{}_{}".format(t_len, split))
        return FrameCache(base, t_len, cache, hw=700, hh=1)
    raise ValueError(name)


class _CochleaAsImage:
    """tonic SHD (x=channel, t, p) -> image-like events. Labels are read from the hdf5 file.

    tonic leaves Dataset.targets empty for SHD and serves labels only through __getitem__.
    """

    def __init__(self, base):
        import h5py

        self.base = base
        path = os.path.join(base.location_on_system, base.data_filename)
        with h5py.File(path, "r") as f:
            self.targets = [int(v) for v in f["labels"][:]]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        ev, y = self.base[i]
        n = len(ev)
        out = np.zeros(n, dtype=[("t", np.int64), ("x", np.int64), ("y", np.int64), ("p", np.int64)])
        out["t"] = np.asarray(ev["t"])
        out["x"] = np.asarray(ev["x"])
        if "p" in getattr(ev.dtype, "names", ()):
            out["p"] = np.asarray(ev["p"])
        return out, y


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dataset", choices=list(NUM_CLASSES), default="CIFAR10DVS")
    p.add_argument("--data_root", default=DEFAULT_ROOT)
    p.add_argument("--checkpoint", default="", help="ResNet18, VGG-SNN, or SimpleNet checkpoint")
    p.add_argument("--T", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--synthetic_n", type=int, default=16)
    p.add_argument("--synthetic_hw", type=int, default=32)


def checkpoint_spec(path: str) -> dict:
    """T, resolution, normalization, and frame split recorded in a clean checkpoint."""
    if not path or not os.path.isfile(path):
        return {}
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        return {}
    h = ck.get("hyperparameters") or {}
    cfg = ck.get("config") or {}
    raw_t = ck.get("T", h.get("T", cfg.get("T")))
    cache = str(h.get("cache") or "")
    norm = h.get("frame_normalization")
    return {
        "T": int(raw_t) if raw_t else None,
        "height": int(h["height"]) if h.get("height") else None,
        "width": int(h["width"]) if h.get("width") else None,
        "norm": None if norm in (None, "", "none", "None") else str(norm),
        "split": "time" if "time_extent" in cache else "number",
        "model_name": ck.get("model_name"),
        "num_classes": ck.get("num_classes"),
        "acc": ck.get("max_test_acc", ck.get("test_acc")),
    }


def check_common_args(args) -> None:
    if args.dataset != "synthetic" and not args.checkpoint:
        raise SystemExit("--checkpoint is required for {}".format(args.dataset))
    spec = checkpoint_spec(args.checkpoint) if args.dataset != "synthetic" else {}
    args.ckpt_spec = spec
    args.frame_hw = int(spec["width"]) if spec.get("width") else 0
    args.frame_hh = int(spec["height"]) if spec.get("height") else 0
    args.frame_split = spec.get("split") or "number"
    args.frame_norm = spec.get("norm")
    if spec.get("T") and int(args.T) != int(spec["T"]):
        print("checkpoint T={} replaces --T {}".format(spec["T"], args.T), flush=True)
        args.T = int(spec["T"])
    if spec:
        print(
            "checkpoint {model} T={T} frame={h}x{w} split={split} norm={norm} recorded_acc={acc}".format(
                model=spec.get("model_name"),
                T=args.T,
                h=spec.get("height"),
                w=spec.get("width"),
                split=args.frame_split,
                norm=spec.get("norm"),
                acc=None if spec.get("acc") is None else round(float(spec["acc"]), 4),
            ),
            flush=True,
        )
    if args.T < 2:
        raise SystemExit("retiming needs T >= 2")
