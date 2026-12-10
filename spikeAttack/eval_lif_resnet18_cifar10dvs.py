"""Clean Acc for Spike-Retiming LIF ResNet18 on CIFAR10-DVS (T=10).

Matches ICLR 2026 Spike-Retiming test.py:
  integer encoder (B,T,C,H,W -> T,B,C,H,W), 10% class-wise test split,
  logits = net(x).mean(0). Paper clean Acc is about 78.3%.

Colab (data is on Drive; local machine has no CIFAR10-DVS):

  !pip -q install "spikingjelly==0.0.0.0.14"
  # upload ResNet18_CIFAR10DVS.pth (Downloads/Spike-Retiming-Attacks/checkpoints/)
  !python eval_lif_resnet18_cifar10dvs.py \\
      --checkpoint /content/ResNet18_CIFAR10DVS.pth \\
      --data_root "$DATA_ROOT" --T 10 --max_samples 0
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

from lif_resnet18 import ResNet18, load_resnet18_state  # noqa: E402


class DatasetSplitter(torch.utils.data.Dataset):
    """Same split as Spike-Retiming utils.DatasetSplitter (last 10% / class = test)."""

    def __init__(self, parent_dataset, rate=0.1, train=True):
        self.parent_dataset = parent_dataset
        self.rate = rate
        self.train = train
        self.it_of_original = len(parent_dataset) // 10
        self.it_of_split = int(self.it_of_original * rate)

    def __len__(self):
        return int(len(self.parent_dataset) * self.rate)

    def __getitem__(self, index):
        base = (index // self.it_of_split) * self.it_of_original
        off = index % self.it_of_split
        if not self.train:
            off = self.it_of_original - off - 1
        return self.parent_dataset[base + off]


class DVStransform:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img):
        img = torch.from_numpy(img).float()
        shape = [img.shape[0], img.shape[1]]
        img = img.flatten(0, 1)
        img = self.transform(img)
        shape.extend(img.shape[1:])
        return img.view(shape)


class DatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __getitem__(self, index):
        return self.transform(self.dataset[index][0]), self.dataset[index][1]

    def __len__(self):
        return len(self.dataset)


def _resolve_cifar10dvs_dir(data_root: str) -> str:
    root = os.path.abspath(data_root)
    if os.path.basename(root).upper() == "CIFAR10DVS":
        return root
    cand = os.path.join(root, "CIFAR10DVS")
    if os.path.isdir(cand):
        return cand
    return root


def parse_args():
    p = argparse.ArgumentParser(description="LIF ResNet18 CIFAR10-DVS clean Acc")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_root", default="", help="CIFAR10DVS folder or its parent")
    p.add_argument("--T", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max_samples", type=int, default=0, help="0 = full 10% test split")
    p.add_argument("--device", default="")
    p.add_argument("--load_only", action="store_true", help="Load weights and exit")
    return p.parse_args()


def main():
    args = parse_args()
    if args.T != 10:
        print("WARN: official ckpt is T=10; you passed T={}".format(args.T))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print("ckpt:", os.path.abspath(args.checkpoint))

    net = ResNet18(num_classes=10, img_size=(2, 128, 128))
    load_resnet18_state(net, args.checkpoint, map_location="cpu")
    n_param = sum(p.numel() for p in net.parameters())
    print("load_state_dict: strict OK  params={}".format(n_param))
    print("neuron: LIFNode tau=2.0  step_mode=m")
    if args.load_only:
        return

    if not args.data_root:
        raise SystemExit("Pass --data_root (or --load_only to skip Acc)")

    from spikingjelly.datasets.cifar10_dvs import CIFAR10DVS

    dataset_dir = _resolve_cifar10dvs_dir(args.data_root)
    print("data:", dataset_dir)
    raw = CIFAR10DVS(dataset_dir, data_type="frame", frames_number=args.T, split_by="number")
    test_set = DatasetSplitter(raw, 0.1, train=False)
    tfm = DVStransform(transform=transforms.Resize(size=(128, 128), antialias=True))
    test_set = DatasetWrapper(test_set, tfm)
    if args.max_samples > 0:
        n = min(args.max_samples, len(test_set))
        test_set = torch.utils.data.Subset(test_set, list(range(n)))
    print("test_len:", len(test_set))

    loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device == "cuda",
    )
    net.to(device)
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            # images: [B,T,2,H,W] -> [T,B,2,H,W]
            x = images.to(device).transpose(0, 1)
            labels = labels.to(device)
            logits = net(x).mean(0)
            pred = logits.argmax(1)
            total += int(labels.size(0))
            correct += int(pred.eq(labels).sum().item())
            print("running_acc: {:.4f}  ({}/{})".format(correct / total, correct, total))

    acc = correct / max(total, 1)
    print("clean_acc: {:.4f}  ({}/{})".format(acc, correct, total))
    print("expect ~0.783 if T=10 integer frames + official 10% test split")


if __name__ == "__main__":
    main()
