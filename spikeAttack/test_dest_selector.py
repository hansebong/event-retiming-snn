"""Offline checks for tiny dest selector (no dataset)."""

from __future__ import annotations

import torch

from dest_selector import TinyDestSelector, oracle_dest_from_grad


def test_oracle_dest_prefers_high_grad():
    x = torch.zeros(1, 4, 2, 2, 2)
    x[0, 0, 0, 0, 0] = 1.0
    g = torch.zeros_like(x)
    g[0, 3, 0, 0, 0] = 5.0
    dest, mask, _score = oracle_dest_from_grad(x, g)
    assert bool(mask[0, 0, 0, 0].item())
    assert int(dest[0, 0, 0, 0].item()) == 3


def test_selector_shapes():
    model = TinyDestSelector(feat_dim=6, hidden=8, T=20)
    feat = torch.randn(2, 2, 4, 4, 20, 6)
    logits = model(feat)
    assert tuple(logits.shape) == (2, 2, 4, 4, 20)
    score = model.dest_score(feat)
    assert tuple(score.shape) == (2, 20, 2, 4, 4)


if __name__ == "__main__":
    test_oracle_dest_prefers_high_grad()
    test_selector_shapes()
    print("OK test_dest_selector")
