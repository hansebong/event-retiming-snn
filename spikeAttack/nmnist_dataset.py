import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def resolve_nmnist_root(data_root_arg):
    """
    Resolve an N-MNIST root that contains Train/Train and Test/Test folders.

    Accepted examples:
      data/N-MNIST
      data/N-MNIST/Train/Train
      data/N-MNIST/Test/Test
    """
    if not data_root_arg or not str(data_root_arg).strip():
        here = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.normpath(os.path.join(here, "..", "..", "data", "N-MNIST")),
            os.path.normpath(os.path.join(here, "..", "..", "..", "data", "N-MNIST")),
        ]
    else:
        root = os.path.abspath(os.path.expanduser(str(data_root_arg).strip()))
        candidates = [
            root,
            os.path.dirname(root),
            os.path.dirname(os.path.dirname(root)),
        ]

    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if _split_dir(cand, train=True) and _split_dir(cand, train=False):
            return cand

    raise FileNotFoundError(
        "N-MNIST data not found. Expected Train/Train/<class>/*.bin and "
        "Test/Test/<class>/*.bin under --data_root."
    )


def _split_dir(root, train):
    split = "Train" if train else "Test"
    candidates = [
        os.path.join(root, split, split),
        os.path.join(root, split),
        root if os.path.basename(root).lower() == split.lower() else "",
    ]
    for cand in candidates:
        if not cand or not os.path.isdir(cand):
            continue
        if all(os.path.isdir(os.path.join(cand, str(i))) for i in range(10)):
            return cand
    return None


def read_nmnist_bin(path):
    """
    Read N-MNIST AER events from a .bin file.

    Returns numpy arrays x, y, polarity, timestamp. The first implementation uses
    accumulated frames, but timestamp parsing is kept here for later temporal bins.
    """
    raw = np.fromfile(path, dtype=np.uint8)
    raw = raw[: (raw.size // 5) * 5].reshape(-1, 5)
    if raw.size == 0:
        empty = np.asarray([], dtype=np.int64)
        return empty, empty, empty, empty

    x = raw[:, 0].astype(np.int64)
    y = raw[:, 1].astype(np.int64)
    polarity = ((raw[:, 2] >> 7) & 1).astype(np.int64)
    timestamp = (
        ((raw[:, 2].astype(np.int64) & 0x7F) << 16)
        | (raw[:, 3].astype(np.int64) << 8)
        | raw[:, 4].astype(np.int64)
    )
    valid = (x >= 0) & (x < 34) & (y >= 0) & (y < 34)
    return x[valid], y[valid], polarity[valid], timestamp[valid]


def _to_model_frame(frame, model_dataset):
    model_dataset = str(model_dataset).upper()
    if model_dataset in ("", "NMNIST", "RAW"):
        return torch.from_numpy(frame)

    tensor = torch.from_numpy(frame)
    if model_dataset == "MNIST":
        tensor = F.adaptive_avg_pool2d(tensor.unsqueeze(0), (28, 28)).squeeze(0)
        pos, neg = tensor[0], tensor[1]
        out = (pos - neg).unsqueeze(0)
    elif model_dataset == "CIFAR10":
        tensor = F.adaptive_avg_pool2d(tensor.unsqueeze(0), (32, 32)).squeeze(0)
        pos, neg = tensor[0], tensor[1]
        out = torch.stack([pos, neg, pos + neg], dim=0)
    else:
        raise ValueError("Unsupported N-MNIST model_dataset: {}".format(model_dataset))

    mean = out.mean(dim=(-2, -1), keepdim=True)
    std = out.std(dim=(-2, -1), keepdim=True).clamp_min(1e-4)
    return (out - mean) / std


class NMNISTDataset(Dataset):
    def __init__(self, root, train=False, image_size=34, clip_counts=True, model_dataset="NMNIST"):
        self.root = resolve_nmnist_root(root)
        self.train = train
        self.image_size = int(image_size)
        self.clip_counts = bool(clip_counts)
        self.model_dataset = str(model_dataset).upper()
        self.split_dir = _split_dir(self.root, train=train)
        if self.split_dir is None:
            split = "Train" if train else "Test"
            raise FileNotFoundError("N-MNIST {} split not found under {}".format(split, self.root))

        samples = []
        for label in range(10):
            class_dir = os.path.join(self.split_dir, str(label))
            for name in sorted(os.listdir(class_dir)):
                if name.lower().endswith(".bin"):
                    samples.append((os.path.join(class_dir, name), label))
        if not samples:
            raise FileNotFoundError("No N-MNIST .bin files found in {}".format(self.split_dir))
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        x, y, polarity, _ = read_nmnist_bin(path)
        frame = np.zeros((2, self.image_size, self.image_size), dtype=np.float32)
        if x.size:
            np.add.at(frame, (polarity, y, x), 1.0)
        if self.model_dataset in ("", "NMNIST", "RAW"):
            if self.clip_counts:
                frame = np.clip(frame, 0.0, 1.0)
            else:
                max_v = float(frame.max())
                if max_v > 0:
                    frame /= max_v
        return _to_model_frame(frame, self.model_dataset), int(label)
