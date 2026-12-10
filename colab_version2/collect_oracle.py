"""Step 1. Adaptive oracle labels on the TRAIN split.

Per sample: one forward -> selector state, one forward+BPTT -> dSynOps/dx.
--teacher_steps S averages normalized gradients along an Adaptive-S trajectory.
--dagger_selector applies the current selector first (DAgger visited states).

  python collect_oracle.py --dataset CIFAR10DVS --data_root $ROOT \
      --checkpoint ResNet18_CIFAR10DVS.pth --n 400 --out_dir runs/cifar/oracle
"""

from __future__ import annotations

import argparse
import os

import torch
from torch.utils.data import DataLoader, Subset

from data import NUM_CLASSES, add_common_args, check_common_args, make_dataset
from retiming import apply_plan, budget, plan_greedy, retime, retime_verified
from selector import load_selector, normalize_target
from victim import WorkloadMeter, build_victim, extract_state, synops_grad


def path_avg_target(victim, meter, x, steps: int, rho: float, max_per_voxel: int = 0):
    """Mean of per-step normalize_target(dSynOps/dx) along Adaptive-S moves."""
    steps = max(int(steps), 1)
    x_cur = x.clone()
    acc = None
    ks = budget(x, rho)
    for s in range(steps):
        g = synops_grad(victim, meter, x_cur)
        tgt = normalize_target(g, x)
        acc = tgt if acc is None else acc + tgt
        if s + 1 < steps:
            for b, k in enumerate(ks.tolist()):
                k_s = k * (s + 1) // steps - k * s // steps
                if k_s > 0:
                    x_cur[b] = apply_plan(x_cur[b], plan_greedy(x_cur[b], g[b], k_s, max_per_voxel))
    return acc / float(steps)


@torch.no_grad()
def dagger_roll(x, victim, meter, selector, rho: float, steps: int, verified: bool = False, max_per_voxel: int = 0):
    def score_fn(xc):
        st = extract_state(victim, meter, xc)
        return selector(xc, st["stem"], st["glob"], st.get("deep"))

    if not verified:
        return retime(x, rho, "greedy", steps=max(int(steps), 1), score_fn=score_fn, max_per_voxel=max_per_voxel)

    def synops_fn(xc):
        with meter.record():
            victim(xc)
        return meter.synops.detach()

    return retime_verified(x, rho, steps, score_fn=score_fn, synops_fn=synops_fn, max_per_voxel=max_per_voxel)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--n", type=int, default=400, help="train samples")
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--rho", type=float, default=0.05)
    p.add_argument("--alpha", type=float, default=2.0)
    p.add_argument("--teacher_steps", type=int, default=1, help="path-avg Adaptive-S (1 = Adaptive-1)")
    p.add_argument("--dagger_selector", default="", help="selector.pt: collect on rolled-out states")
    p.add_argument("--dagger_frac", type=float, default=1.0)
    p.add_argument("--dagger_steps", type=int, default=4)
    p.add_argument("--dagger_verified", action="store_true", help="roll out with SynOps-verified chunks (v-cell)")
    p.add_argument("--dagger_rho", type=float, default=-1.0, help="rollout budget (<0 = --rho)")
    p.add_argument("--max_per_voxel", type=int, default=0, help="voxel cap for teacher path and rollout (0 = none)")
    a = p.parse_args()
    dagger_rho = a.rho if a.dagger_rho < 0 else a.dagger_rho
    check_common_args(a)
    torch.manual_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)

    victim = build_victim(a.checkpoint, NUM_CLASSES[a.dataset], a.device, alpha=a.alpha)
    meter = WorkloadMeter(victim)
    selector = load_selector(a.dagger_selector, a.device) if a.dagger_selector else None
    ds = make_dataset(a, train=True)
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(a.seed))[: a.n].tolist()
    loader = DataLoader(Subset(ds, idx), batch_size=a.batch_size, num_workers=a.workers)

    n_done, n_glob, n_deep = 0, None, None
    for bi, (x, y) in enumerate(loader):
        x = x.to(a.device)
        if float(x.max()) > 32767:
            raise ValueError("event count exceeds int16")
        if selector is not None:
            use = torch.rand(x.shape[0], device=x.device) < float(a.dagger_frac)
            if bool(use.any()):
                x_roll = dagger_roll(x, victim, meter, selector, dagger_rho, a.dagger_steps, a.dagger_verified,
                                     a.max_per_voxel)
                x = torch.where(use.view(-1, 1, 1, 1, 1), x_roll, x)
        st = extract_state(victim, meter, x)
        target = path_avg_target(victim, meter, x, a.teacher_steps, a.rho, a.max_per_voxel)
        n_glob = int(st["glob"].shape[1])
        n_deep = int(st["deep"].shape[1])
        torch.save(
            {
                "x": x.to(torch.int16).cpu(),
                "stem": st["stem"].half().cpu(),
                "glob": st["glob"].float().cpu(),
                "deep": st["deep"].half().cpu(),
                "target": target.half().cpu(),
                "y": y.clone(),
            },
            os.path.join(a.out_dir, "shard{:05d}.pt".format(bi)),
        )
        n_done += int(x.shape[0])
        print("shard {} n={} synops={:.3e} events={:.0f}".format(
            bi, n_done, float(st["synops"].mean()), float(x.flatten(1).sum(1).mean())), flush=True)

    torch.save(
        {
            "dataset": a.dataset,
            "T": a.T,
            "n": n_done,
            "n_glob": n_glob,
            "n_deep": n_deep,
            "alpha": a.alpha,
            "teacher_steps": a.teacher_steps,
            "rho": a.rho,
            "dagger": bool(a.dagger_selector),
            "dagger_verified": bool(a.dagger_verified),
            "dagger_rho": dagger_rho,
            "dagger_steps": a.dagger_steps,
            "max_per_voxel": a.max_per_voxel,
            "checkpoint": os.path.abspath(a.checkpoint) if a.checkpoint else "",
        },
        os.path.join(a.out_dir, "meta.pt"),
    )
    print("wrote {} samples -> {}".format(n_done, os.path.abspath(a.out_dir)))


if __name__ == "__main__":
    main()
