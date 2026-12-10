"""Mass-conserving event retiming: (x,y,p,t_s) -> (x,y,p,t_d).

Frames x[t,p,h,w] are integer event counts. One move relocates exactly one
event of one site j=(p,h,w) to another timestep. Budget K = round(rho * N_events).
A plan is (src, dst, amt): flat indices into x.reshape(-1) (= t*N + j) and
event counts.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import torch

Plan = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def budget(x: torch.Tensor, rho: float) -> torch.Tensor:
    """x [B,T,...] -> K per sample (long)."""
    return torch.round(float(rho) * x.flatten(1).sum(1)).long()


def _units(flat: torch.Tensor) -> torch.Tensor:
    """Flat voxel index of every single event."""
    cap = flat.round().long()
    return torch.repeat_interleave(torch.arange(cap.numel(), device=flat.device), cap)


def _dest_indices(sf: torch.Tensor, dest_rank: int) -> torch.Tensor:
    """Per (t_s, j), dest timestep of rank dest_rank among t != t_s. [T, n_site]."""
    t_len = sf.shape[0]
    if t_len < 2:
        return torch.zeros_like(sf, dtype=torch.long)
    dest_rank = min(max(int(dest_rank), 0), t_len - 2)
    k_top = min(t_len, dest_rank + 2)
    top = sf.topk(k_top, dim=0).indices
    ts = torch.arange(t_len, device=sf.device)[:, None, None]
    other = top[None] != ts
    pick = other & (other.long().cumsum(1) == dest_rank + 1)
    return (top[None] * pick).sum(1)


def _dest_local(sf: torch.Tensor, max_dt: int, dest_rank: int):
    """Destination within ±max_dt frames. Returns td [T,N] and ok [T,N]."""
    t_len, n_site = sf.shape
    ts = torch.arange(t_len, device=sf.device)
    dist = (ts[:, None] - ts[None, :]).abs()
    allow = (dist > 0) & (dist <= int(max_dt))
    cand = sf.unsqueeze(0).expand(t_len, -1, n_site).clone()
    cand.masked_fill_(~allow[:, :, None], float("-inf"))
    rank = min(max(int(dest_rank), 0), max(int(max_dt), 1) - 1)
    td = cand.topk(rank + 1, dim=1).indices[:, rank]
    ok = torch.isfinite(cand).any(dim=1)
    return td, ok


def plan_greedy(
    x: torch.Tensor,
    score: torch.Tensor,
    k: int,
    max_per_voxel: int = 0,
    dest_rank: int = 0,
    max_dt: int = 0,
) -> Plan:
    """Top-k events under the linear utility score[t_d,j] - score[t_s,j].

    x, score: [T,...] for one sample. Per (t_s,j): t_d = argmax_{t != t_s} score[t,j].
    dest_rank=1 uses the second-best destination. Same rule for Adaptive and Selector.
    max_dt>0 keeps the destination inside ±max_dt frames of the source time.
    """
    t_len = x.shape[0]
    xf = x.reshape(t_len, -1)
    sf = score.reshape(t_len, -1).float()
    n_site = xf.shape[1]
    if int(max_dt) > 0:
        td, ok = _dest_local(sf, max_dt, dest_rank)
    else:
        td = _dest_indices(sf, dest_rank)
        ok = torch.ones_like(td, dtype=torch.bool)
    gain = sf.gather(0, td) - sf
    gain = gain.masked_fill(~ok, float("-inf"))
    cap = xf.round().long()
    if max_per_voxel > 0:
        cap = cap.clamp(max=int(max_per_voxel))
    gain = gain.masked_fill(cap <= 0, float("-inf")).flatten()
    order = torch.argsort(gain, descending=True)
    c = cap.flatten()[order] * torch.isfinite(gain[order])
    take = (int(k) - (c.cumsum(0) - c)).clamp(min=0).minimum(c)
    sel = take > 0
    src = order[sel]
    dst = td.flatten()[src] * n_site + src % n_site
    return src, dst, take[sel]


def plan_vector(plan: Plan, like: torch.Tensor) -> torch.Tensor:
    """Displacement w = x_adv - x with the same shape as like."""
    w = torch.zeros(like.shape, dtype=torch.float32, device=like.device)
    src, dst, amt = plan
    if src.numel() == 0:
        return w
    flat = w.reshape(-1)
    a = amt.to(flat.dtype)
    flat.index_add_(0, src, -a)
    flat.index_add_(0, dst, a)
    return w


def plan_random(x: torch.Tensor, k: int, gen: torch.Generator) -> Plan:
    """k events uniformly at random, each to a uniform t_d != t_s."""
    t_len = x.shape[0]
    n_site = x[0].numel()
    u = _units(x.reshape(-1))
    src = u[torch.randperm(u.numel(), generator=gen, device=u.device)[: int(k)]]
    ts = src // n_site
    td = torch.randint(0, t_len - 1, src.shape, generator=gen, device=src.device)
    td = td + (td >= ts).long()
    return src, td * n_site + src % n_site, torch.ones_like(src)


def plan_fixed(x: torch.Tensor, k: int, t_star: int, gen: torch.Generator) -> Plan:
    """Static baseline: k random events with t_s != t_star, all moved to t_star."""
    n_site = x[0].numel()
    u = _units(x.reshape(-1))
    u = u[u // n_site != int(t_star)]
    src = u[torch.randperm(u.numel(), generator=gen, device=u.device)[: int(k)]]
    return src, int(t_star) * n_site + src % n_site, torch.ones_like(src)


def apply_plan(x: torch.Tensor, plan: Plan) -> torch.Tensor:
    src, dst, amt = plan
    flat = x.reshape(-1).clone()
    a = amt.to(flat.dtype)
    flat.index_add_(0, src, -a)
    flat.index_add_(0, dst, a)
    return flat.view_as(x)


def utility(g: torch.Tensor, plan: Plan) -> float:
    """First-order objective change of a plan under the true gradient g."""
    src, dst, amt = plan
    gf = g.reshape(-1).float()
    return float((amt.float() * (gf[dst] - gf[src])).sum().item())


def plan_overlap(a: Plan, b: Plan, t_len: int, n_site: int) -> float:
    """Fraction of events of plan a moved by b with the same (t_s, j, t_d)."""

    def dense(p: Plan) -> torch.Tensor:
        src, dst, amt = p
        key = src * t_len + dst // n_site
        out = torch.zeros(t_len * t_len * n_site, dtype=torch.long, device=src.device)
        return out.index_add_(0, key, amt.long())

    da, db = dense(a), dense(b)
    return float(torch.minimum(da, db).sum().item()) / max(float(da.sum().item()), 1.0)


def retime(
    x: torch.Tensor,
    rho: float,
    policy: str,
    steps: int = 1,
    score_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    t_star: Optional[int] = None,
    gen: Optional[torch.Generator] = None,
    max_per_voxel: int = 0,
    max_dt: int = 0,
) -> torch.Tensor:
    """x [B,T,C,H,W] -> retimed x. policy: random | fixed | greedy (score_fn)."""
    ks: List[int] = budget(x, rho).tolist()
    x_cur = x.clone()
    if policy in ("random", "fixed"):
        for b, k in enumerate(ks):
            if k <= 0:
                continue
            if policy == "random":
                plan = plan_random(x_cur[b], k, gen)
            else:
                plan = plan_fixed(x_cur[b], k, t_star, gen)
            x_cur[b] = apply_plan(x_cur[b], plan)
        return x_cur
    if policy != "greedy" or score_fn is None:
        raise ValueError("policy must be random | fixed | greedy(score_fn)")
    steps = max(int(steps), 1)
    for s in range(steps):
        score = score_fn(x_cur)
        for b, k in enumerate(ks):
            k_s = k * (s + 1) // steps - k * s // steps
            if k_s > 0:
                x_cur[b] = apply_plan(
                    x_cur[b], plan_greedy(x_cur[b], score[b], k_s, max_per_voxel, max_dt=max_dt)
                )
    return x_cur


def retime_keep(
    x: torch.Tensor,
    rho: float,
    steps: int,
    score_fn: Callable[[torch.Tensor], torch.Tensor],
    pred_fn: Callable[[torch.Tensor], torch.Tensor],
    max_per_voxel: int = 0,
    max_dt: int = 0,
) -> Tuple[torch.Tensor, int]:
    """Greedy chunks. Drop a chunk when the predicted class changes.

    pred_fn(x [B,T,...]) -> class index [B]. Returns (x_adv, n_pred_forward).
    """
    ks: List[int] = budget(x, rho).tolist()
    x_cur = x.clone()
    base = pred_fn(x_cur)
    n_pred = 1
    steps = max(int(steps), 1)
    for s in range(steps):
        score = score_fn(x_cur)
        for b, k in enumerate(ks):
            k_s = k * (s + 1) // steps - k * s // steps
            if k_s <= 0:
                continue
            trial = apply_plan(
                x_cur[b], plan_greedy(x_cur[b], score[b], k_s, max_per_voxel, max_dt=max_dt)
            )
            pred = pred_fn(trial.unsqueeze(0))
            n_pred += 1
            if int(pred.view(-1)[0]) == int(base[b]):
                x_cur[b] = trial
    return x_cur, n_pred


def _verify_cands(t_len: int, max_per_voxel: int, extra: bool) -> List[Tuple[int, int]]:
    """(dest_rank, cap) candidates tried per score field."""
    cands = [(0, max_per_voxel)]
    if max_per_voxel != 1:
        cands.append((0, 1))
    if t_len >= 3:
        cands.append((1, max_per_voxel))
    if extra:
        if t_len >= 4:
            cands.append((2, max_per_voxel))
        if max_per_voxel not in (1, 2):
            cands.append((0, 2))
    return cands


def retime_verified(
    x: torch.Tensor,
    rho: float,
    steps: int,
    score_fn: Callable[[torch.Tensor], object],
    synops_fn: Callable[[torch.Tensor], torch.Tensor],
    max_per_voxel: int = 0,
    carry: bool = False,
    extra_cands: bool = False,
    halve_on_reject: bool = False,
) -> Tuple[torch.Tensor, int]:
    """Greedy chunks with SynOps accept/reject. Returns (x_adv, n_forward).

    Each step: one score_fn call, then per sample try dest_rank=0, dest_rank=1,
    and max_per_voxel=1. Keep a candidate only if SynOps does not decrease.
    score_fn may return a tuple of score fields; every field yields candidates.
    carry: a step's unspent budget moves to the next step (total moves <= K).
    extra_cands: also dest_rank=2 and max_per_voxel=2.
    halve_on_reject: if every candidate is rejected, retry once with half the chunk.
    """
    ks: List[int] = budget(x, rho).tolist()
    x_cur = x.clone()
    so_cur = synops_fn(x_cur)
    n_fwd = 1
    steps = max(int(steps), 1)
    spent = [0] * len(ks)
    cands = _verify_cands(x_cur.shape[1], max_per_voxel, extra_cands)
    for s in range(steps):
        out = score_fn(x_cur)
        fields = list(out) if isinstance(out, (tuple, list)) else [out]
        n_fwd += 1
        for b, k in enumerate(ks):
            if carry:
                k_s = k * (s + 1) // steps - spent[b]
            else:
                k_s = k * (s + 1) // steps - k * s // steps
            tries = 2 if halve_on_reject else 1
            for _ in range(tries):
                if k_s <= 0:
                    break
                best_x, best_so, best_amt = None, so_cur[b], 0
                for score in fields:
                    for dest_rank, cap in cands:
                        plan = plan_greedy(x_cur[b], score[b], k_s, cap, dest_rank=dest_rank)
                        if plan[2].numel() == 0:
                            continue
                        x_try = apply_plan(x_cur[b], plan)
                        so_try = synops_fn(x_try.unsqueeze(0))[0]
                        n_fwd += 1
                        if so_try >= best_so:
                            best_x, best_so, best_amt = x_try, so_try, int(plan[2].sum())
                if best_x is not None:
                    x_cur[b] = best_x
                    so_cur[b] = best_so
                    spent[b] += best_amt
                    break
                k_s //= 2
    return x_cur, n_fwd


def rho_eff(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Events whose timestamp actually changed / total events (per sample)."""
    moved = (x0 - x1).clamp(min=0).flatten(1).sum(1)
    return moved / x0.flatten(1).sum(1).clamp_min(1.0)


def check_retiming(x0: torch.Tensor, x1: torch.Tensor) -> None:
    """Non-negative integer counts; per-site event count over T unchanged."""
    if not bool((x1 >= 0).all()):
        raise AssertionError("negative event count")
    if not torch.equal(x1, x1.round()):
        raise AssertionError("non-integer event count")
    if not torch.equal(x0.sum(1), x1.sum(1)):
        raise AssertionError("per-site event count changed")
