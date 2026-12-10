"""
Train the tiny state-aware dest selector on collected oracle labels.

  python train_dest_selector.py \\
    --data_dir oracle_dest_gesture_train_smoke \\
    --out_ckpt dest_selector_gesture.pt \\
    --epochs 20
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from dest_selector import TinyDestSelector, count_params, save_selector  # noqa: E402


class ShardDataset(Dataset):
    def __init__(self, data_dir: str):
        self.paths = sorted(glob.glob(os.path.join(data_dir, "batch*.pt")))
        if not self.paths:
            raise SystemExit("no batch*.pt in {}".format(data_dir))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        blob = torch.load(self.paths[idx], map_location="cpu")
        score = blob.get("dest_score")
        if score is None:
            score = torch.zeros(0)
        return blob["feat"], blob["dest"].long(), blob["mask"], score


def parse_args():
    p = argparse.ArgumentParser(description="Train tiny dest selector")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out_ckpt", default="dest_selector.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--dest_balance",
        action="store_true",
        help="Inverse-frequency weights on dest timestep CE (stops t=0 collapse).",
    )
    p.add_argument(
        "--soft",
        action="store_true",
        help="KL to Adaptive pair-score softmax instead of hard dest CE.",
    )
    p.add_argument("--soft_temp", type=float, default=1.0)
    return p.parse_args()


def _dest_histogram(ds, t_len: int):
    counts = torch.zeros(t_len, dtype=torch.float64)
    for i in range(len(ds)):
        _feat, dest, mask, _score = ds[i]
        loc = mask.reshape(-1).bool()
        tgt = dest.reshape(-1)[loc].long()
        if tgt.numel() == 0:
            continue
        counts += torch.bincount(tgt.cpu(), minlength=t_len).to(counts.dtype)
    return counts


def batch_loss(model, feat, dest, mask, weight=None, dest_score=None, soft=False, temp=1.0):
    logits = model(feat)
    t_len = logits.shape[-1]
    loc = mask.reshape(-1)
    if int(loc.sum().item()) == 0:
        return logits.new_zeros(()), 0.0, 0
    pred = logits.reshape(-1, t_len)[loc]
    tgt = dest.reshape(-1)[loc]
    if soft:
        if dest_score is None:
            raise RuntimeError("--soft needs dest_score in shards; re-collect oracle dest")
        teacher = dest_score.reshape(-1, t_len)[loc].float() / float(max(temp, 1e-6))
        log_q = F.log_softmax(pred, dim=1)
        p = F.softmax(teacher, dim=1)
        loss = torch.mean(torch.sum(p * (p.clamp_min(1e-8).log() - log_q), dim=1))
    else:
        loss = F.cross_entropy(pred, tgt, weight=weight)
    acc = float((pred.argmax(dim=1) == tgt).float().mean().item())
    return loss, acc, int(tgt.numel())


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    ds = ShardDataset(args.data_dir)
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)

    feat0, dest0, _mask0, score0 = ds[0]
    if args.soft and (score0 is None or int(score0.numel()) == 0):
        raise SystemExit("--soft needs dest_score in {}; re-run collect".format(args.data_dir))
    t_len = int(feat0.shape[-2])
    fdim = int(feat0.shape[-1])
    model = TinyDestSelector(feat_dim=fdim, hidden=args.hidden, T=t_len).to(device)
    print("selector params={} T={} F={}".format(count_params(model), t_len, fdim))

    label_hist = _dest_histogram(ds, t_len)
    print("oracle dest_hist:", [int(v) for v in label_hist.tolist()], flush=True)
    ce_weight = None
    if args.dest_balance:
        # inverse frequency, mean(weight)=1
        freq = label_hist.clamp_min(1.0)
        w = freq.sum() / (float(t_len) * freq)
        ce_weight = w.to(device=device, dtype=torch.float32)
        print("dest_balance weights:", [round(float(v), 3) for v in ce_weight.tolist()], flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        tot_loss = 0.0
        tot_acc = 0.0
        tot_n = 0
        n_batch = 0
        for feat, dest, mask, dest_score in loader:
            feat = feat[0].to(device=device, dtype=torch.float32)
            dest = dest[0].to(device)
            mask = mask[0].to(device)
            score = dest_score[0].to(device=device, dtype=torch.float32)
            if int(score.numel()) == 0:
                score = None
            opt.zero_grad(set_to_none=True)
            loss, acc, n_loc = batch_loss(
                model,
                feat,
                dest,
                mask,
                weight=ce_weight,
                dest_score=score,
                soft=bool(args.soft),
                temp=args.soft_temp,
            )
            if n_loc <= 0:
                continue
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * n_loc
            tot_acc += acc * n_loc
            tot_n += n_loc
            n_batch += 1
        if tot_n == 0:
            raise SystemExit("no labeled locations in {}".format(args.data_dir))
        print(
            "epoch {:03d} loss={:.4f} dest_acc={:.4f} n_loc={} shards={}".format(
                epoch, tot_loss / tot_n, tot_acc / tot_n, tot_n, n_batch
            ),
            flush=True,
        )

    save_selector(
        args.out_ckpt,
        model.cpu(),
        extra={"data_dir": os.path.abspath(args.data_dir), "epochs": int(args.epochs)},
    )
    print("wrote", os.path.abspath(args.out_ckpt))


if __name__ == "__main__":
    main()
