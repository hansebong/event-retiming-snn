"""Train Spike-Retiming-style LIF ResNet18 on DVS128 Gesture (11 classes).

No public Gesture ResNet18 ckpt exists. Same architecture as CIFAR10-DVS,
official train/test split (~1176 / 288).

T=20 retrain (match PLIF frames; do NOT resume the 81% T=10 ckpt):

  !python train_lif_resnet18_dvs128gesture.py \
      --data_root "$DATA_ROOT" \
      --out_dir /content/drive/MyDrive/spikeattack/spikeattack/spikeattack/resnet18/gesture_t20 \
      --T 20 --epochs 80 --batch_size 4 --accum_steps 2 \
      --lr 0.001 --label_smoothing 0.1 --warmup_epochs 5 \
      --target_acc 0.93
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.cuda import amp
from torch.utils.data import DataLoader
from torchvision import transforms

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from eval_lif_resnet18_cifar10dvs import DatasetWrapper, DVStransform  # noqa: E402
from lif_resnet18 import ResNet18  # noqa: E402


def _resolve_gesture_dir(data_root: str) -> str:
    root = os.path.abspath(data_root)
    if not os.path.isdir(root):
        raise FileNotFoundError("--data_root does not exist: {}".format(root))
    base = os.path.basename(root).replace("_", "").replace("-", "").upper()
    if "GESTURE" in base:
        return root
    for name in ("DVS128Gesture", "DVSGesture", "dvs128_gesture"):
        cand = os.path.join(root, name)
        if os.path.isdir(cand):
            return cand
    return root


class RandomFlipW:
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[-1])
        return x


class ComposeDVS:
    def __init__(self, *ops):
        self.ops = ops

    def __call__(self, x):
        for op in self.ops:
            x = op(x)
        return x


def parse_args():
    p = argparse.ArgumentParser(description="Train LIF ResNet18 on DVS128 Gesture")
    p.add_argument("--data_root", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--accum_steps", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--target_acc", type=float, default=0.93)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--resume", default="")
    p.add_argument("--device", default="")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--no_flip", action="store_true")
    return p.parse_args()


def _count_npz(root: str) -> int:
    if not os.path.isdir(root):
        return 0
    n = 0
    for dirpath, _, files in os.walk(root):
        n += sum(1 for fn in files if fn.endswith(".npz"))
    return n


def _ensure_modern_gesture_frames(dataset_dir: str, T: int) -> None:
    """SJ skips conversion if frames_number_* exists, even when train/ is missing."""
    frames = os.path.join(dataset_dir, "frames_number_{}_split_by_number".format(T))
    n_tr = _count_npz(os.path.join(frames, "train"))
    n_te = _count_npz(os.path.join(frames, "test"))
    print("frames cache:", frames, "train_npz=", n_tr, "test_npz=", n_te)
    if os.path.isdir(frames) and (n_tr == 0 or n_te == 0):
        dest = frames + ".broken"
        i = 0
        while os.path.exists(dest if i == 0 else dest + str(i)):
            i += 1
        dest = dest if i == 0 else dest + str(i)
        print("incomplete T={} cache; moving to {}".format(T, dest))
        os.rename(frames, dest)
    events = os.path.join(dataset_dir, "events_np")
    print("events_np:", events, "exists=", os.path.isdir(events))
    if os.path.isdir(dataset_dir):
        print("dataset children:", sorted(os.listdir(dataset_dir))[:20])


def make_loaders(data_root: str, T: int, batch_size: int, workers: int, flip: bool):
    from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

    dataset_dir = _resolve_gesture_dir(data_root)
    _ensure_modern_gesture_frames(dataset_dir, T)
    resize = DVStransform(transform=transforms.Resize(size=(128, 128), antialias=True))
    train_tfm = ComposeDVS(resize, RandomFlipW()) if flip else resize
    raw_tr = DVS128Gesture(
        dataset_dir, train=True, data_type="frame", frames_number=T, split_by="number"
    )
    raw_te = DVS128Gesture(
        dataset_dir, train=False, data_type="frame", frames_number=T, split_by="number"
    )
    train_set = DatasetWrapper(raw_tr, train_tfm)
    test_set = DatasetWrapper(raw_te, resize)
    loader_kw = dict(num_workers=workers, pin_memory=True)
    if workers > 0:
        loader_kw.update(persistent_workers=True, prefetch_factor=4)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        **loader_kw,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        **loader_kw,
    )
    return train_loader, test_loader, dataset_dir


def run_epoch(
    net,
    loader,
    device,
    optimizer=None,
    scaler=None,
    label_smoothing=0.0,
    accum_steps=1,
):
    train = optimizer is not None
    net.train(train)
    correct = 0
    total = 0
    loss_sum = 0.0
    accum_steps = max(int(accum_steps), 1)
    if train:
        optimizer.zero_grad(set_to_none=True)
    for step, (images, labels) in enumerate(loader):
        x = images.to(device, non_blocking=True).float().transpose(0, 1)
        y = labels.to(device, non_blocking=True)
        if train:
            if scaler is not None:
                with amp.autocast():
                    logits = net(x).mean(0)
                    loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
                    loss = loss / accum_steps
                scaler.scale(loss).backward()
                if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            else:
                logits = net(x).mean(0)
                loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
                (loss / accum_steps).backward()
                if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
        else:
            with torch.no_grad():
                logits = net(x).mean(0)
                loss = F.cross_entropy(logits, y)
        pred = logits.argmax(1)
        total += int(y.numel())
        correct += int(pred.eq(y).sum().item())
        logged = float(loss.item())
        if train:
            logged = logged * accum_steps
        loss_sum += logged * int(y.numel())
    return loss_sum / max(total, 1), correct / max(total, 1)


def save_ckpt(path, net, optimizer, epoch, best_acc, args):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_acc": best_acc,
            "args": vars(args),
        },
        path,
    )


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device == "cpu":
        print("WARN: CPU training will take many hours; use Colab GPU")
    print("device:", device)
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        print("gpu:", gpu)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        if args.batch_size <= 4 and any(tag in gpu for tag in ("A100", "L4", "A10", "V100")):
            print(
                "HINT: this GPU can take a larger batch. "
                "A100: --batch_size 16 --accum_steps 1 --workers 8. "
                "L4/A10: --batch_size 8 --accum_steps 1 --workers 4."
            )

    train_loader, test_loader, dataset_dir = make_loaders(
        args.data_root, args.T, args.batch_size, args.workers, flip=not args.no_flip
    )
    print(
        "data:",
        dataset_dir,
        "T=",
        args.T,
        "train",
        len(train_loader.dataset),
        "test",
        len(test_loader.dataset),
    )

    net = ResNet18(num_classes=11, img_size=(2, 128, 128)).to(device)
    optimizer = torch.optim.SGD(
        net.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(args.epochs) - int(args.warmup_epochs), 1)
    )
    scaler = None if args.no_amp or device == "cpu" else amp.GradScaler()
    start_epoch = 0
    best_acc = -1.0
    stale = 0
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train_log.jsonl")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        prev_t = None
        if isinstance(ckpt.get("args"), dict):
            prev_t = ckpt["args"].get("T")
        if prev_t is not None and int(prev_t) != int(args.T):
            raise ValueError(
                "resume ckpt T={} != --T {}. Start a new out_dir; do not resume T=10 into T=20.".format(
                    prev_t, args.T
                )
            )
        net.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_acc = float(ckpt.get("best_acc", -1.0))
        print("resume", args.resume, "next_epoch", start_epoch, "best_acc", best_acc)

    print(
        "plan: T={} max {} epochs, stop if test_acc>={:.2f} (patience={}). "
        "label_smoothing={} warmup={} batch={}xaccum={}. "
        "T=20 is ~2x T=10; T4 ~3-4 min/epoch, A100/L4 ~1-2 min/epoch. "
        "Do not resume the 81% T=10 ckpt.".format(
            args.T,
            args.epochs,
            args.target_acc,
            args.patience,
            args.label_smoothing,
            args.warmup_epochs,
            args.batch_size,
            args.accum_steps,
        )
    )

    t_all = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        t0 = time.perf_counter()
        if epoch < args.warmup_epochs:
            warm = float(epoch + 1) / max(int(args.warmup_epochs), 1)
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr * warm
        tr_loss, tr_acc = run_epoch(
            net,
            train_loader,
            device,
            optimizer,
            scaler,
            label_smoothing=args.label_smoothing,
            accum_steps=args.accum_steps,
        )
        te_loss, te_acc = run_epoch(net, test_loader, device, optimizer=None)
        if epoch >= args.warmup_epochs:
            scheduler.step()
        dt = time.perf_counter() - t0
        left = (args.epochs - epoch - 1) * dt
        rec = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "test_loss": te_loss,
            "test_acc": te_acc,
            "lr": optimizer.param_groups[0]["lr"],
            "sec": dt,
        }
        print(
            "epoch {:3d}/{}  train {:.3f}/{:.3f}  test {:.3f}/{:.3f}  "
            "lr {:.4g}  {:.1f}s  eta {:.0f}min".format(
                epoch + 1,
                args.epochs,
                tr_loss,
                tr_acc,
                te_loss,
                te_acc,
                rec["lr"],
                dt,
                left / 60.0,
            )
        )
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        latest = os.path.join(args.out_dir, "checkpoint_latest.pth")
        save_ckpt(latest, net, optimizer, epoch, best_acc, args)
        if te_acc > best_acc:
            best_acc = te_acc
            stale = 0
            best_path = os.path.join(args.out_dir, "ResNet18_DVSGesture.pth")
            save_ckpt(best_path, net, optimizer, epoch, best_acc, args)
            print("  saved best", best_path, "acc={:.4f}".format(best_acc))
        else:
            stale += 1

        if best_acc >= args.target_acc and stale >= args.patience:
            print(
                "early stop: best_acc={:.4f} >= {:.2f} and no improve for {} epochs".format(
                    best_acc, args.target_acc, args.patience
                )
            )
            break
        if best_acc >= 0.96:
            print("early stop: best_acc={:.4f} already at paper range".format(best_acc))
            break

    print(
        "done best_acc={:.4f} elapsed={:.1f}min  ckpt={}".format(
            best_acc,
            (time.perf_counter() - t_all) / 60.0,
            os.path.join(args.out_dir, "ResNet18_DVSGesture.pth"),
        )
    )


if __name__ == "__main__":
    main()
