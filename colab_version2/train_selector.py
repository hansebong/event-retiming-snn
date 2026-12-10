"""Step 2. Train the Tiny Selector on oracle shards; select by held-out decision quality.

Validation (held-out train samples, same rho as the attack):
  util  = U_true(selector plan) / U_true(oracle plan)   (oracle = Adaptive-1 decision)
  rand  = same ratio for a random plan
  match = fraction of oracle (t_s, j, t_d) moves reproduced by the selector

  python train_selector.py --data_dir runs/cifar/oracle --out runs/cifar/selector.pt
"""

from __future__ import annotations

import argparse
import glob
import os

import torch

from retiming import budget, plan_greedy, plan_overlap, plan_random, utility
from selector import TinySelector, masked_mse, save_selector, selector_loss

KEYS = ("x", "stem", "glob", "target")
OPTIONAL = ("deep",)


def load_shards(data_dir: str):
    paths = sorted(glob.glob(os.path.join(data_dir, "shard*.pt")))
    if not paths:
        raise SystemExit("no shard*.pt in {}".format(data_dir))
    blobs = [torch.load(q, map_location="cpu", weights_only=False) for q in paths]
    keys = list(KEYS) + [k for k in OPTIONAL if k in blobs[0]]
    return {k: torch.cat([b[k] for b in blobs]) for k in keys}


def batch(data, idx, dev):
    out = [data[k][idx].to(dev).float() for k in KEYS]
    deep = data["deep"][idx].to(dev).float() if "deep" in data else None
    return out + [deep]


@torch.no_grad()
def decision_metrics(model, data, idx, rho, dev, max_per_voxel=0):
    model.eval()
    gen = torch.Generator(device=dev).manual_seed(0)
    util, rand, match = [], [], []
    for i in idx:
        x, stem, glb, tgt, deep = batch(data, [i], dev)
        k = int(budget(x, rho)[0])
        if k <= 0:
            continue
        pred = model(x, stem, glb, deep)[0]
        po = plan_greedy(x[0], tgt[0], k, max_per_voxel)
        u_o = utility(tgt[0], po)
        if u_o <= 0:
            continue
        ps = plan_greedy(x[0], pred, k, max_per_voxel)
        util.append(utility(tgt[0], ps) / u_o)
        rand.append(utility(tgt[0], plan_random(x[0], k, gen)) / u_o)
        match.append(plan_overlap(po, ps, x.shape[1], x[0, 0].numel()))
    mean = lambda v: sum(v) / max(len(v), 1)
    return mean(util), mean(rand), mean(match)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--extra_dir", default="", help="optional extra shard dirs (DAgger), comma separated")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--hidden", type=int, default=24)
    p.add_argument("--n_deep", type=int, default=-1, help="-1 = use shard deep if present, else 0")
    p.add_argument("--wide_time", action="store_true", help="force temporal-dilation conv")
    p.add_argument("--no_wide_time", action="store_true")
    p.add_argument("--loss", choices=("mse", "spo", "spo+mse"), default="mse")
    p.add_argument("--mse_weight", type=float, default=0.1)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--rho", type=float, default=0.05)
    p.add_argument("--max_per_voxel", type=int, default=0, help="voxel cap for SPO+ plans and val util")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    dev = a.device

    data = load_shards(a.data_dir)
    for extra_dir in (d for d in a.extra_dir.split(",") if d.strip()):
        extra = load_shards(extra_dir.strip())
        if set(extra) != set(data):
            raise SystemExit("extra_dir keys {} != data_dir keys {}".format(sorted(extra), sorted(data)))
        data = {k: torch.cat([data[k], extra[k]]) for k in data}
    meta_path = os.path.join(a.data_dir, "meta.pt")
    meta = torch.load(meta_path, weights_only=False) if os.path.isfile(meta_path) else {}
    n = int(data["x"].shape[0])
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(a.seed)).tolist()
    n_val = max(1, int(round(a.val_frac * n))) if n > 1 else 0
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    if not tr_idx:
        raise SystemExit("need at least 2 samples")

    shard_deep = int(data["deep"].shape[1]) if "deep" in data else 0
    n_deep = shard_deep if a.n_deep < 0 else int(a.n_deep)
    if n_deep and "deep" not in data:
        raise SystemExit("n_deep={} but shards have no deep".format(n_deep))
    if n_deep == 0:
        data.pop("deep", None)
    wide = True if a.wide_time else (False if a.no_wide_time else None)

    model = TinySelector(n_glob=int(data["glob"].shape[1]), hidden=a.hidden, n_deep=n_deep, wide_time=wide).to(dev)
    print("selector params={} train={} val={} T={} n_deep={} wide={} loss={}".format(
        sum(q.numel() for q in model.parameters()), len(tr_idx), len(val_idx),
        int(data["x"].shape[1]), n_deep, model.wide_time, a.loss))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    best = -float("inf")
    for ep in range(1, a.epochs + 1):
        model.train()
        order = [tr_idx[j] for j in torch.randperm(len(tr_idx)).tolist()]
        tot, nb = 0.0, 0
        for s in range(0, len(order), a.batch_size):
            x, stem, glb, tgt, deep = batch(data, order[s : s + a.batch_size], dev)
            pred = model(x, stem, glb, deep)
            loss = selector_loss(pred, tgt, x, a.rho, a.loss, a.mse_weight, a.max_per_voxel)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        sched.step()
        msg = "epoch {:03d} train_loss={:.4f}".format(ep, tot / max(nb, 1))
        score = -tot / max(nb, 1)
        if val_idx:
            model.eval()
            with torch.no_grad():
                v_mse = 0.0
                for i in val_idx:
                    x, stem, glb, tgt, deep = batch(data, [i], dev)
                    v_mse += float(masked_mse(model(x, stem, glb, deep), tgt, x)) / len(val_idx)
            util, rand, match = decision_metrics(model, data, val_idx, a.rho, dev, a.max_per_voxel)
            msg += " val_mse={:.4f} util={:.3f} rand={:.3f} match={:.3f}".format(v_mse, util, rand, match)
            score = util
        if score > best:
            best = score
            save_selector(
                a.out, model.cpu(), T=int(data["x"].shape[1]), rho=a.rho, epoch=ep,
                val_score=score, dataset=meta.get("dataset", ""), checkpoint=meta.get("checkpoint", ""),
                loss=a.loss,
            )
            model.to(dev)
            msg += "  *saved"
        print(msg, flush=True)
    print("best={:.4f} -> {}".format(best, os.path.abspath(a.out)))


if __name__ == "__main__":
    main()
