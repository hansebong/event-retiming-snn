"""Compare Gesture clean Acc across on-disk frame sources.

The previous variant test showed MaxPool + as-is is best (~36%), so the
remaining mismatch is almost certainly the cached modern frames themselves.
PLIF trained on SpikingJelly 0.0.0.0.4 frames, which:
  * split aedat segments with a sequential timestamp walk
  * saved frames as .npy under frames_num_*_normalization_None
Modern SJ 0.0.0.0.12 uses a different segment split and frames_number_*.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

import attack_plif_temporal_sparse_cifar10dvs as attack


def parse_args():
    p = argparse.ArgumentParser(description="Gesture frame-source clean Acc")
    p.add_argument("--plif_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--per_class", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=11)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--write_splits",
        default="",
        help="Comma list: train,test. Writes frames_plif_oldsplit_swapp_T/{split}. "
        "Empty keeps the original test-only rebuild at the end.",
    )
    p.add_argument(
        "--skip_eval",
        action="store_true",
        help="Only build/write frames; skip the source Acc scan.",
    )
    p.add_argument(
        "--skip_existing_write",
        action="store_true",
        help="Do not overwrite a split that already has npz files.",
    )
    return p.parse_args()


def _count_ext(root: Path, ext: str) -> int:
    if not root.is_dir():
        return 0
    return sum(1 for _ in root.rglob("*" + ext))


def _scan(dataset_dir: Path) -> None:
    print("=== DATASET SCAN ===")
    print("dataset_dir:", dataset_dir)
    if not dataset_dir.is_dir():
        print("MISSING")
        return
    for child in sorted(dataset_dir.iterdir()):
        if not child.is_dir():
            continue
        print(
            "  {:60s} npy={:5d} npz={:5d}".format(
                child.name, _count_ext(child, ".npy"), _count_ext(child, ".npz")
            )
        )


class _NpyFlatFrames(Dataset):
    """PLIF / SJ 0.0.0.0.4 Gesture frames: flat train|test/*.npy."""

    def __init__(self, root: Path):
        self.files = sorted(p for p in root.glob("*.npy"))
        if not self.files:
            raise FileNotFoundError("no .npy frames in {}".format(root))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        frames = np.load(str(path))
        if isinstance(frames, np.lib.npyio.NpzFile):
            frames = frames[list(frames.files)[0]]
        label = int(path.stem.split("_")[-2]) - 1
        return torch.from_numpy(np.asarray(frames)).float(), label


def _integrate_number(events, T: int, H: int = 128, W: int = 128) -> np.ndarray:
    n = int(events["t"].size)
    step = max(n // int(T), 1)
    frames = np.zeros((T, 2, H * W), dtype=np.float32)
    for ti in range(T):
        left = ti * step
        right = n if ti == T - 1 else min(left + step, n)
        x = np.asarray(events["x"][left:right], dtype=np.int64)
        y = np.asarray(events["y"][left:right], dtype=np.int64)
        p = np.asarray(events["p"][left:right], dtype=np.int64)
        x = np.clip(x, 0, W - 1)
        y = np.clip(y, 0, H - 1)
        for polarity in (0, 1):
            sel = p == polarity
            # 0.0.0.0.4 used y * height + x; Gesture is square so identical to y * W + x
            pos = y[sel] * H + x[sel]
            frames[ti, polarity] = np.bincount(pos, minlength=H * W).astype(np.float32)
    return frames.reshape(T, 2, H, W)


def _read_aedat(path: Path) -> dict:
    try:
        from spikingjelly.datasets import load_aedat_v3

        return load_aedat_v3(str(path))
    except Exception:
        pass
    # Fallback: SJ 0.0.0.0.4 DVS128Gesture.read_bin
    import struct

    txyp = {"t": [], "x": [], "y": [], "p": []}
    with path.open("rb") as bin_f:
        line = bin_f.readline()
        while line.startswith(b"#"):
            if line == b"#!END-HEADER\r\n":
                break
            line = bin_f.readline()
        while True:
            header = bin_f.read(28)
            if not header or len(header) == 0:
                break
            e_type = struct.unpack("H", header[0:2])[0]
            e_size = struct.unpack("I", header[4:8])[0]
            e_tsoverflow = struct.unpack("I", header[12:16])[0]
            e_capacity = struct.unpack("I", header[16:20])[0]
            data = bin_f.read(e_capacity * e_size)
            if e_type != 1:
                continue
            counter = 0
            while counter + e_size <= len(data):
                aer_data = struct.unpack("I", data[counter : counter + 4])[0]
                timestamp = struct.unpack("I", data[counter + 4 : counter + 8])[0] | (
                    e_tsoverflow << 31
                )
                txyp["x"].append((aer_data >> 17) & 0x00007FFF)
                txyp["y"].append((aer_data >> 2) & 0x00007FFF)
                txyp["p"].append((aer_data >> 1) & 0x00000001)
                txyp["t"].append(timestamp)
                counter += e_size
    return {k: np.asarray(v) for k, v in txyp.items()}


def _old_split_aedat(events: dict, csv_path: Path):
    """Reproduce SJ 0.0.0.0.4 sequential timestamp walk (not the modern mask)."""
    csv_data = np.loadtxt(str(csv_path), dtype=np.uint32, delimiter=",", skiprows=1)
    t = events["t"]
    index = 0
    out = []
    for i in range(csv_data.shape[0]):
        label = int(csv_data[i][0])  # 1..11 in the csv
        t_start = int(csv_data[i][1])
        t_end = int(csv_data[i][2])
        while index < t.size and t[index] < t_start:
            index += 1
        index_l = index
        while index < t.size and t[index] < t_end:
            index += 1
        index_r = index
        sample = {
            "t": events["t"][index_l:index_r],
            "x": events["x"][index_l:index_r],
            "y": events["y"][index_l:index_r],
            "p": events["p"][index_l:index_r],
        }
        out.append((label - 1, sample))
    return out


def _find_aedat_dir(dataset_dir: Path) -> Path | None:
    for cand in (
        dataset_dir / "extracted" / "DvsGesture",
        dataset_dir / "extract" / "DvsGesture",
        dataset_dir / "DvsGesture",
    ):
        if (cand / "trials_to_test.txt").is_file():
            return cand
    return None


class _MemoryFrames(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        frames, label = self.items[index]
        return torch.from_numpy(frames).float(), int(label)


def _balanced_indices(ds: Dataset, per_class: int, seed: int):
    buckets = {k: [] for k in range(11)}
    for i in range(len(ds)):
        _, y = ds[i]
        y = int(y)
        if y in buckets:
            buckets[y].append(i)
    rng = np.random.RandomState(seed)
    selected = []
    for y in range(11):
        ids = buckets[y]
        if len(ids) < per_class:
            raise RuntimeError("class {} has only {} samples".format(y, len(ids)))
        chosen = rng.choice(ids, size=per_class, replace=False)
        selected.extend(int(v) for v in chosen)
    return selected


def _transform(x: torch.Tensor, name: str) -> torch.Tensor:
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
    if name == "flip_x_swap_p":
        return torch.flip(x, dims=[-1])[:, :, [1, 0]]
    raise ValueError(name)


@torch.no_grad()
def _eval(net, functional, ds, batch_size, device, T, transform: str = "as_is"):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    correct = 0
    total = 0
    for x, y in loader:
        x = attack._ensure_btnchw(x.to(device).float(), T)
        x = _transform(x, transform)
        y = y.to(device)
        functional.reset_net(net)
        pred = net(x).argmax(1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    return correct / max(total, 1), total


def _build_legacy_from_aedat(aedat_dir: Path, T: int, list_name: str = "trials_to_test.txt"):
    list_path = aedat_dir / list_name
    if not list_path.is_file():
        raise FileNotFoundError(list_path)
    names = []
    with list_path.open() as f:
        for line in f:
            name = line.strip()
            if name:
                names.append(name)
    items = []
    n_files = len(names)
    for i, fname in enumerate(names, start=1):
        aedat = aedat_dir / fname
        csv_path = aedat_dir / (Path(fname).stem + "_labels.csv")
        if not aedat.is_file() or not csv_path.is_file():
            print("skip missing", aedat)
            continue
        if i == 1 or i % 50 == 0 or i == n_files:
            print("old-split", list_name, "{}/{}".format(i, n_files), fname)
        events = _read_aedat(aedat)
        for label, sample in _old_split_aedat(events, csv_path):
            if sample["t"].size == 0:
                continue
            frames = _integrate_number(sample, T)
            frames = frames[:, [1, 0]]  # PLIF polarity (swap ON/OFF)
            items.append((frames, label))
    if not items:
        raise RuntimeError("no samples from old aedat split {}".format(list_name))
    return _MemoryFrames(items)


def _write_split_npz(items, out_root: Path):
    for label in range(11):
        (out_root / str(label)).mkdir(parents=True, exist_ok=True)
    counts = {k: 0 for k in range(11)}
    for frames, label in items:
        dest = out_root / str(label) / "{}.npz".format(counts[label])
        np.savez_compressed(str(dest), frames=frames)
        counts[label] += 1
    print("wrote PLIF-matched frames:", out_root, "n={} counts={}".format(len(items), counts))
    return counts


def main():
    args = parse_args()
    dataset_dir = Path(attack._resolve_dvs128gesture_dir(args.data_root))
    _scan(dataset_dir)
    write_splits = [s.strip() for s in str(args.write_splits).split(",") if s.strip()]

    aedat_dir = _find_aedat_dir(dataset_dir)
    print("\naedat_dir:", aedat_dir)
    list_by_split = {
        "train": "trials_to_train.txt",
        "test": "trials_to_test.txt",
    }

    need_net = not (bool(write_splits) and bool(args.skip_eval))
    net = None
    functional = None
    device = torch.device(args.device)
    if need_net:
        plif_root = attack._resolve_plif_root(args.plif_root)
        functional = attack._setup_plif_imports(plif_root)
        net, meta = attack.load_plif_ckpt(
            args.checkpoint,
            device,
            plif_root,
            T=args.T,
            channels=128,
            number_layer=5,
            init_tau=2.0,
            use_plif=True,
            use_max_pool=True,
            detach_reset=True,
            dataset="DVS128Gesture",
        )
        net.eval()
        print("metrics:", meta.get("metrics"))
        print("net.training:", net.training)

    if write_splits:
        if aedat_dir is None:
            raise SystemExit("no DvsGesture/trials_to_test.txt; cannot rebuild old split")
        for split in write_splits:
            if split not in list_by_split:
                raise SystemExit("unknown split {!r}; use train and/or test".format(split))
            out_root = (
                dataset_dir
                / "frames_plif_oldsplit_swapp_{}".format(args.T)
                / split
            )
            n_exist = _count_ext(out_root, ".npz")
            if args.skip_existing_write and n_exist > 0:
                print("SKIP write", out_root, "npz={}".format(n_exist))
                continue
            print("rebuilding OLD aedat split + polarity swap ->", split)
            ds = _build_legacy_from_aedat(aedat_dir, args.T, list_by_split[split])
            if not args.skip_eval:
                acc, n = _eval(
                    net, functional, ds, args.batch_size, device, args.T, transform="as_is"
                )
                print("old_aedat swap_p {} n={} clean_acc={:.4f}".format(split, n, acc))
            _write_split_npz(ds.items, out_root)
        return

    if args.skip_eval:
        return

    sources = []
    modern = dataset_dir / "frames_number_{}_split_by_number".format(args.T)
    legacy_frames = dataset_dir / attack._plif_legacy_frames_dirname(
        args.T, "number", None
    )
    for tag, path, train in (
        ("modern_sj_frames", modern, False),
        ("legacy_plif_frames_test", legacy_frames / "test", False),
        ("legacy_events_npy_test", dataset_dir / "events_npy" / "test", False),
    ):
        if path.is_dir() and (_count_ext(path, ".npy") + _count_ext(path, ".npz")) > 0:
            sources.append((tag, path, train))

    print("\n=== EXISTING SOURCE CLEAN ACC ===")
    for tag, path, train in sources:
        try:
            if tag.startswith("legacy_plif_frames") or tag.startswith("legacy_events"):
                if tag.startswith("legacy_events"):
                    print(tag, "exists but is events not frames; skip direct eval")
                    continue
                ds = _NpyFlatFrames(path)
            else:
                ds = attack.make_dvs128gesture_loader(
                    str(dataset_dir),
                    args.batch_size,
                    T=args.T,
                    split_by="number",
                    normalization="None",
                    train=False,
                    balanced_per_class=0,
                    balanced_seed=args.seed,
                ).dataset
            idx = _balanced_indices(ds, args.per_class, args.seed)
            acc, n = _eval(
                net, functional, Subset(ds, idx), args.batch_size, device, args.T
            )
            print("{:28s} n={} clean_acc={:.4f} path={}".format(tag, n, acc, path))
        except Exception as e:
            print("{:28s} FAILED: {}".format(tag, e))

    events_npy = dataset_dir / "events_npy" / "test"
    if events_npy.is_dir() and _count_ext(events_npy, ".npy") > 0:
        print("\nre-integrating legacy events_npy ...")
        items = []
        for path in sorted(events_npy.glob("*.npy")):
            ev = np.load(str(path), allow_pickle=True).item()
            label = int(path.stem.split("_")[-2]) - 1
            items.append((_integrate_number(ev, args.T), label))
        ds = _MemoryFrames(items)
        idx = _balanced_indices(ds, args.per_class, args.seed)
        acc, n = _eval(net, functional, Subset(ds, idx), args.batch_size, device, args.T)
        print("legacy_events_npy_reint      n={} clean_acc={:.4f}".format(n, acc))

    aedat_dir = _find_aedat_dir(dataset_dir)
    print("\naedat_dir:", aedat_dir)
    if aedat_dir is not None:
        print("rebuilding OLD aedat split with polarity swap ...")
        full = _build_legacy_from_aedat(aedat_dir, args.T, "trials_to_test.txt")
        acc, n = _eval(
            net,
            functional,
            full,
            args.batch_size,
            device,
            args.T,
            transform="as_is",
        )
        print(
            "old_aedat swap_p baked-in FULL n={} clean_acc={:.4f} "
            "(checkpoint 255/264=0.9659)".format(n, acc)
        )
        idx = _balanced_indices(full, args.per_class, args.seed)
        acc33, n33 = _eval(
            net,
            functional,
            Subset(full, idx),
            args.batch_size,
            device,
            args.T,
            transform="as_is",
        )
        print("old_aedat swap_p baked-in subset n={} clean_acc={:.4f}".format(n33, acc33))
        out_root = dataset_dir / "frames_plif_oldsplit_swapp_{}".format(args.T) / "test"
        _write_split_npz(full.items, out_root)
    else:
        print("no extracted DvsGesture/trials_to_test.txt; cannot rebuild old split")


if __name__ == "__main__":
    main()
