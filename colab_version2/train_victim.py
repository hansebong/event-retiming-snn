"""Step 0. Train the LIF Spiking ResNet18 victim (fixed tau=2, V_th=1, V_reset=0).

Hyper-parameters follow SEW ResNet (Fang et al., arXiv:2102.04159, Tab. 7/8, A.1):
  all       : ArcTan surrogate alpha=2, detach reset, SGD momentum 0.9, wd 0, AMP, batch 16
  Gesture   : T=16, random temporal delete T_train=12, 192 ep, lr 0.1 (Spiking ResNet), StepLR(64, 0.1)
  CIFAR10DVS: T=16, no temporal delete, 64 ep, lr 0.01, CosineAnnealing(T_max=64)
Batch 16 is reached by gradient accumulation over --micro_batch.

  python train_victim.py --dataset DVS128Gesture --out_dir runs/victim_gesture
  python train_victim.py --dataset CIFAR10DVS   --out_dir runs/victim_cifar
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn.functional as F
from spikingjelly.activation_based import neuron, surrogate
from torch.utils.data import DataLoader, Subset

from data import NUM_CLASSES, add_common_args, make_dataset, per_class_indices
from lif_resnet18 import ResNet18

PRESETS = {
    "DVS128Gesture": dict(T=16, T_train=12, epochs=192, lr=0.1, sched="step", step=64, gamma=0.1),
    "CIFAR10DVS": dict(T=16, T_train=0, epochs=64, lr=0.01, sched="cos", t_max=64),
    # Static digits recorded by saccades. Same optimizer family as CIFAR10-DVS.
    "NMNIST": dict(T=16, T_train=0, epochs=32, lr=0.01, sched="cos", t_max=32),
    # Spoken digits on 700 cochlea channels, stored as a 1 x 700 frame.
    "SHD": dict(T=16, T_train=0, epochs=32, lr=0.01, sched="cos", t_max=32),
}


def build_net(num_classes: int) -> ResNet18:
    net = ResNet18(num_classes=num_classes, img_size=(2, 128, 128))
    for m in net.modules():
        if isinstance(m, neuron.LIFNode):
            m.surrogate_function = surrogate.ATan(alpha=2.0)
            m.detach_reset = True
    return net


@torch.no_grad()
def evaluate(net, loader, dev, amp):
    net.eval()
    correct = total = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast("cuda", enabled=amp):
            logits = net(x.transpose(0, 1)).mean(0)
        loss_sum += float(F.cross_entropy(logits.float(), y, reduction="sum"))
        correct += int((logits.argmax(1) == y).sum())
        total += int(y.numel())
    return correct / total, loss_sum / total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--micro_batch", type=int, default=4)
    p.add_argument("--epochs", type=int, default=0, help="0 = paper preset")
    p.add_argument("--lr", type=float, default=0.0, help="0 = paper preset")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--resume", default="")
    p.add_argument("--max_steps", type=int, default=0, help="debug: stop each epoch after N steps")
    p.add_argument("--max_test", type=int, default=0, help="debug: evaluate on first N test samples")
    p.add_argument("--per_class", type=int, default=0, help="if >0, train on this many samples from each class")
    a = p.parse_args()
    if a.dataset == "synthetic":
        cfg = dict(PRESETS["CIFAR10DVS"])
        cfg["T"] = a.T
    else:
        cfg = dict(PRESETS[a.dataset])
        if a.T != cfg["T"]:
            print("note: paper T={} for {}, using --T {}".format(cfg["T"], a.dataset, a.T))
    cfg["T"] = a.T
    if a.epochs:
        cfg["epochs"] = a.epochs
    if a.lr:
        cfg["lr"] = a.lr
    if a.batch_size % a.micro_batch:
        raise SystemExit("--batch_size must be a multiple of --micro_batch")
    amp = not a.no_amp and str(a.device).startswith("cuda")
    torch.manual_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    dev = a.device
    print("config:", cfg, "batch", a.batch_size, "micro", a.micro_batch, "amp", amp, flush=True)

    train_set = make_dataset(a, train=True)
    test_set = make_dataset(a, train=False)
    if a.per_class:
        train_set = Subset(train_set, per_class_indices(train_set.labels, a.per_class, a.seed))
    if a.max_test:
        test_set = Subset(test_set, range(min(a.max_test, len(test_set))))
    train_loader = DataLoader(train_set, batch_size=a.batch_size, shuffle=True, drop_last=True,
                              num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
    test_loader = DataLoader(test_set, batch_size=a.batch_size, shuffle=False,
                             num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
    print("train={} test={}".format(len(train_set), len(test_set)), flush=True)

    net = build_net(NUM_CLASSES[a.dataset]).to(dev)
    opt = torch.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=0.9)
    if cfg["sched"] == "step":
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg["step"], gamma=cfg["gamma"])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["t_max"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best = 0, 0.0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["lr_scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["max_test_acc"]
        print("resumed from epoch", ck["epoch"], flush=True)

    n_micro = a.batch_size // a.micro_batch
    for ep in range(start, cfg["epochs"]):
        net.train()
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        tot_loss = tot_correct = tot_n = 0
        for step, (x, y) in enumerate(train_loader):
            if a.max_steps and step >= a.max_steps:
                break
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if cfg["T_train"]:
                keep = torch.randperm(x.shape[1])[: cfg["T_train"]].sort().values
                x = x[:, keep.to(dev)]
            opt.zero_grad(set_to_none=True)
            for xm, ym in zip(x.chunk(n_micro), y.chunk(n_micro)):
                with torch.autocast("cuda", enabled=amp):
                    logits = net(xm.transpose(0, 1)).mean(0)
                    loss = F.cross_entropy(logits.float(), ym)
                scaler.scale(loss / n_micro).backward()
                tot_loss += float(loss) * ym.numel()
                tot_correct += int((logits.argmax(1) == ym).sum())
                tot_n += int(ym.numel())
            scaler.step(opt)
            scaler.update()
        sched.step()
        acc, te_loss = evaluate(net, test_loader, dev, amp)
        is_best = acc > best
        best = max(best, acc)
        ck = {
            "model": net.state_dict(),
            "optimizer": opt.state_dict(),
            "lr_scheduler": sched.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": ep,
            "max_test_acc": best,
            "test_acc": acc,
            "config": cfg,
            "dataset": a.dataset,
        }
        torch.save(ck, os.path.join(a.out_dir, "checkpoint_latest.pth"))
        if is_best:
            torch.save(ck, os.path.join(a.out_dir, "checkpoint_max.pth"))
        print("epoch {:03d} lr={:.2e} train_loss={:.4f} train_acc={:.4f} test_loss={:.4f} test_acc={:.4f} "
              "max={:.4f} ({:.0f}s){}".format(ep, lr, tot_loss / max(tot_n, 1),
                                               tot_correct / max(tot_n, 1), te_loss, acc, best, time.time() - t0,
                                               " *best" if is_best else ""), flush=True)


if __name__ == "__main__":
    main()
