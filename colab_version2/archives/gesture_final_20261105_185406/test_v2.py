"""Offline checks (no dataset / ckpt needed):  python test_v2.py"""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn as nn

from retiming import (
    _dest_indices,
    apply_plan,
    budget,
    check_retiming,
    plan_fixed,
    plan_greedy,
    plan_random,
    plan_vector,
    retime,
    retime_verified,
    rho_eff,
    utility,
)
from selector import TinySelector, masked_mse, normalize_target, spo_plus_loss
from victim import N_DEEP, WorkloadMeter, build_victim, evaluate, extract_state, synops_grad

DEV = "cuda" if torch.cuda.is_available() else "cpu"
HERE = os.path.dirname(os.path.abspath(__file__))


def _x(t=4, hw=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.poisson(torch.rand(t, 2, hw, hw, generator=g) * 1.5, generator=g)


def test_fanout():
    victim = build_victim("", 10, "cpu")
    meter = WorkloadMeter(victim)
    conv = nn.Conv2d(1, 5, 3, stride=1, padding=1)
    fan = meter._fanout(conv, 4, 4, "cpu") / 5
    assert fan[0, 0] == 4 and fan[0, 1] == 6 and fan[1, 1] == 9
    conv = nn.Conv2d(1, 7, 1, stride=2)
    fan = meter._fanout(conv, 4, 4, "cpu") / 7
    assert torch.equal(fan, torch.tensor([[1.0, 0, 1, 0], [0, 0, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]]))


def test_meter_and_stem():
    victim = build_victim("", 10, DEV)
    meter = WorkloadMeter(victim)
    assert len(meter.groups) == 5
    x = torch.stack([_x(4, 32, s) for s in range(2)]).to(DEV)
    box = {}
    h = meter.stem_lif.register_forward_hook(lambda _m, _i, o: box.__setitem__("s", o))
    st = extract_state(victim, meter, x)
    h.remove()
    assert torch.equal(st["stem"][:, 1], box["s"].mean(2).permute(1, 0, 2, 3)), "stem LIF recompute mismatch"
    assert st["glob"].shape == (2, 7, 4)
    assert st["deep"].shape == (2, N_DEEP, 4, 32, 32)
    assert bool((st["deep"][:, 0::2] >= 0).all()) and bool((st["deep"][:, 1::2] >= 0).all())
    _, sp, so = evaluate(victim, meter, x)
    assert torch.allclose(so, st["synops"]) and torch.allclose(sp, st["spikes"])
    assert bool((so > 0).all())
    g = synops_grad(victim, meter, x)
    assert g.shape == x.shape and float(g.abs().max()) > 0
    g4 = synops_grad(victim, meter, x, alpha=4.0)
    assert g4.shape == x.shape


def test_greedy_is_optimal():
    torch.manual_seed(0)
    t_len = 3
    x = torch.tensor([[2.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    g = torch.randn(t_len, 2)
    k = 3
    units = [(t, j) for t in range(t_len) for j in range(2) for _ in range(int(x[t, j]))]
    best = -1e9
    for combo in itertools.combinations(range(len(units)), k):
        val = 0.0
        for c in combo:
            t, j = units[c]
            val += max(float(g[d, j] - g[t, j]) for d in range(t_len) if d != t)
        best = max(best, val)
    plan = plan_greedy(x, g, k)
    assert int(plan[2].sum()) == k
    assert abs(utility(g, plan) - best) < 1e-5
    check_retiming(x[None], apply_plan(x, plan)[None])


def test_budget_and_conservation():
    x = torch.stack([_x(5, 8, s) for s in range(3)])
    k = budget(x, 0.1)
    gen = torch.Generator().manual_seed(0)
    moved = lambda xa: rho_eff(x, xa) * x.flatten(1).sum(1)
    xa = retime(x, 0.1, "fixed", t_star=2, gen=gen)
    check_retiming(x, xa)
    assert torch.allclose(moved(xa), k.float())
    xa = retime(x, 0.1, "random", gen=gen)
    check_retiming(x, xa)
    assert bool((moved(xa) <= k.float() + 1e-6).all())
    for b in range(3):
        n_site = x[b, 0].numel()
        src, dst, amt = plan_fixed(x[b], int(k[b]), 2, gen)
        assert int(amt.sum()) == int(k[b]) and bool((dst // n_site == 2).all())
        src, dst, amt = plan_random(x[b], int(k[b]), gen)
        assert int(amt.sum()) == int(k[b]) and bool((src // n_site != dst // n_site).all())
        assert bool((src % n_site == dst % n_site).all())
    score = torch.randn_like(x)
    for steps in (1, 3):
        xa = retime(x, 0.1, "greedy", steps=steps, score_fn=lambda _xc: score)
        check_retiming(x, xa)
        assert bool((rho_eff(x, xa) * x.flatten(1).sum(1) <= k.float() + 1e-6).all())


def test_selector_target():
    x = torch.stack([_x(4, 8, s) for s in range(2)])
    g = torch.randn_like(x)
    tgt = normalize_target(g, x)
    assert torch.allclose(tgt.mean(1), torch.zeros_like(tgt.mean(1)), atol=1e-5)
    k = int(budget(x[:1], 0.1)[0])
    u_raw = utility(g[0], plan_greedy(x[0], g[0], k))
    u_norm = utility(g[0], plan_greedy(x[0], tgt[0], k))
    assert abs(u_raw - u_norm) <= 1e-4 * abs(u_raw) + 1e-5, "normalization changed the oracle decision"
    assert float(masked_mse(tgt + 3.0, tgt, x)) < 1e-8
    model = TinySelector(n_glob=7)
    out = model(x, torch.randn(2, 3, 4, 8, 8), torch.rand(2, 7, 4))
    assert out.shape == x.shape
    model_d = TinySelector(n_glob=7, n_deep=8)
    out_d = model_d(x, torch.randn(2, 3, 4, 8, 8), torch.rand(2, 7, 4), torch.rand(2, 8, 4, 8, 8))
    assert out_d.shape == x.shape and model_d.wide_time


def test_spo_plus():
    torch.manual_seed(0)
    x = torch.stack([_x(4, 6, s) for s in range(2)])
    g = torch.randn_like(x)
    tgt = normalize_target(g, x)
    assert float(spo_plus_loss(tgt, tgt, x, 0.1)) < 1e-5
    pred = tgt + torch.randn_like(tgt)
    assert float(spo_plus_loss(pred, tgt, x, 0.1)) >= -1e-6
    pred = tgt.clone().requires_grad_(True)
    spo_plus_loss(pred, tgt.detach(), x, 0.1).backward()
    assert pred.grad is not None
    k = int(budget(x[:1], 0.2)[0])
    w = plan_vector(plan_greedy(x[0], tgt[0], k), x[0])
    xa = apply_plan(x[0], plan_greedy(x[0], tgt[0], k))
    assert torch.allclose(w, xa - x[0])


def test_retime_verified():
    torch.manual_seed(0)
    x = torch.stack([_x(5, 8, s) + 1 for s in range(2)])
    field = torch.randn(x.shape[1:])

    def score_fn(xc):
        return field.expand_as(xc)

    def synops_fn(xc):
        return (xc.float() * field).flatten(1).sum(1)

    xa, n_fwd = retime_verified(x, 0.1, steps=3, score_fn=score_fn, synops_fn=synops_fn)
    check_retiming(x, xa)
    assert n_fwd >= 1 + 3
    assert bool((synops_fn(xa) + 1e-5 >= synops_fn(x)).all())

    k = budget(x, 0.1).float()
    field2 = torch.randn(x.shape[1:])
    multi = lambda xc: (field.expand_as(xc), field2.expand_as(xc))
    for kw in (dict(carry=True), dict(extra_cands=True), dict(halve_on_reject=True),
               dict(carry=True, extra_cands=True, halve_on_reject=True, max_per_voxel=2)):
        for fn in (score_fn, multi):
            xb, n_b = retime_verified(x, 0.1, steps=4, score_fn=fn, synops_fn=synops_fn, **kw)
            check_retiming(x, xb)
            assert bool((synops_fn(xb) + 1e-5 >= synops_fn(x)).all()), kw
            assert bool((rho_eff(x, xb) * x.flatten(1).sum(1) <= k + 1e-6).all()), kw
            assert n_b >= 1 + 4


def test_dest_rank():
    torch.manual_seed(0)
    for t_len in (2, 3, 5, 8):
        s = torch.randn(t_len, 7)
        for r in range(t_len - 1):
            td = _dest_indices(s, r)
            for ts in range(t_len):
                for j in range(7):
                    order = [t for t in s[:, j].argsort(descending=True).tolist() if t != ts]
                    assert int(td[ts, j]) == order[r], (t_len, r, ts, j)


def test_pipeline_synthetic():
    with tempfile.TemporaryDirectory() as d:
        common = ["--dataset", "synthetic", "--synthetic_n", "6", "--synthetic_hw", "32", "--T", "4", "--workers", "0"]
        run = lambda *args: subprocess.run([sys.executable, *args], cwd=HERE, check=True, capture_output=True, text=True)
        run("collect_oracle.py", *common, "--n", "6", "--out_dir", os.path.join(d, "oracle"))
        run("train_selector.py", "--data_dir", os.path.join(d, "oracle"), "--out", os.path.join(d, "sel.pt"), "--epochs", "2", "--val_frac", "0.34")
        out = run("attack_eval.py", *common, "--selector", os.path.join(d, "sel.pt"), "--n", "3", "--rho", "0.1",
                  "--selector_cells", "s1,v2", "--adaptive_steps", "1,2", "--fixed",
                  "--out_dir", os.path.join(d, "atk")).stdout
        for cell in ("random", "fixed_t0", "selector_s1", "selector_v2", "adaptive_s1", "adaptive_s2", "[RQ1]"):
            assert cell in out, out
        assert os.path.isfile(os.path.join(d, "atk", "summary.csv"))
        run("collect_oracle.py", *common, "--n", "4", "--dagger_selector", os.path.join(d, "sel.pt"),
            "--dagger_verified", "--dagger_steps", "2", "--dagger_rho", "0.2", "--out_dir", os.path.join(d, "dag"))
        run("train_selector.py", "--data_dir", os.path.join(d, "oracle"),
            "--extra_dir", os.path.join(d, "oracle") + "," + os.path.join(d, "dag"),
            "--out", os.path.join(d, "sel2.pt"), "--epochs", "1", "--val_frac", "0.2")
        out = run("attack_eval.py", *common, "--selector", os.path.join(d, "sel.pt"),
                  "--selector2", os.path.join(d, "sel2.pt"), "--n", "2", "--rho", "0.2",
                  "--selector_cells", "v2,es2,ev2", "--adaptive_steps", "",
                  "--verify_carry", "--verify_extra", "--verify_halve",
                  "--out_dir", os.path.join(d, "atk2")).stdout
        for cell in ("selector_v2", "ens_s2", "ens_v2"):
            assert cell in out, out


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except subprocess.CalledProcessError as e:
                print(e.stdout, e.stderr)
                raise
            print("OK", name, flush=True)
    print("ALL OK")
