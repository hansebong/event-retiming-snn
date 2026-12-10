"""Offline checks for forward-only S_t (no dataset / no PLIF net)."""

from __future__ import annotations

import math

import torch

from plif_state_score import (
    atan_surrogate_grad,
    next_spike_time,
    persistence_truncated_st,
    score_to_input_shape,
)


def test_next_spike_time():
    spikes = torch.zeros(5, 1, 1, 1, 1)
    spikes[2, 0, 0, 0, 0] = 1.0
    spikes[4, 0, 0, 0, 0] = 1.0
    hit = next_spike_time(spikes).view(-1).tolist()
    assert hit == [2.0, 2.0, 2.0, 4.0, 4.0], hit


def test_persist_identity():
    # no spike: n_terms = T-t, persist = 1 - beta**(T-t)
    t_len = 4
    v = torch.zeros(t_len, 1, 1, 1, 1)
    s = torch.zeros_like(v)
    beta = 0.5
    out = persistence_truncated_st(
        v, s, beta=beta, v_threshold=1.0, alpha=2.0, use_persist=True, silent_only=False
    )
    sg0 = float(atan_surrogate_grad(torch.tensor(-1.0), alpha=2.0).item())
    for t in range(t_len):
        expect = sg0 * (1.0 - beta ** (t_len - t))
        got = float(out[t, 0, 0, 0, 0].item())
        assert abs(got - expect) < 1e-5, (t, got, expect)


def test_spike_truncates_persist():
    t_len = 4
    v = torch.zeros(t_len, 1, 1, 1, 1)
    s = torch.zeros_like(v)
    s[1] = 1.0  # first spike at t=1
    beta = 0.5
    out = persistence_truncated_st(v, s, beta=beta, silent_only=True, use_persist=False)
    sg0 = float(atan_surrogate_grad(torch.tensor(-1.0)).item())
    assert abs(float(out[0]) - sg0) < 1e-5
    assert abs(float(out[1])) < 1e-8
    out_all = persistence_truncated_st(
        v, s, beta=beta, silent_only=False, use_persist=True
    )
    assert abs(float(out_all[1]) - sg0 * (1.0 - beta)) < 1e-5


def test_broadcast_to_input():
    s = torch.ones(20, 2, 8, 4, 4)
    x_shape = (2, 20, 2, 4, 4)
    score, tmap = score_to_input_shape(s, x_shape, reduce="temporal")
    assert tuple(score.shape) == x_shape
    # mean over H,W of channel-sum 8 -> 8, same at every spatial / polarity
    assert abs(float(score[0, 3, 0, 1, 1].item()) - 8.0) < 1e-5
    assert abs(float(score[0, 3, 1, 2, 2].item()) - 8.0) < 1e-5
    score_s, _ = score_to_input_shape(s, x_shape, reduce="spatial")
    assert abs(float(score_s[0, 3, 0, 1, 1].item()) - 8.0) < 1e-5


def test_atan_matches_formula():
    x = torch.tensor(0.0)
    got = float(atan_surrogate_grad(x, alpha=2.0).item())
    expect = 2.0 / (2.0 * (1.0 + 0.0))
    assert abs(got - expect) < 1e-8
    x = torch.tensor(1.0)
    coef = math.pi
    got = float(atan_surrogate_grad(x, alpha=2.0).item())
    expect = 2.0 / (2.0 * (1.0 + coef**2))
    assert abs(got - expect) < 1e-6


if __name__ == "__main__":
    test_next_spike_time()
    test_persist_identity()
    test_spike_truncates_persist()
    test_broadcast_to_input()
    test_atan_matches_formula()
    print("OK test_plif_state_score")
