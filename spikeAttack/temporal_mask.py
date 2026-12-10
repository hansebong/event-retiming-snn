"""
Temporal band helpers for Phase-1 Temporal Sparse attacks.

Used by attack_plif_temporal_sparse_cifar10dvs.py.
Does not implement relocation / Gumbel / weighted objectives.
"""

from __future__ import annotations

import math
from typing import List, Sequence

import torch


def default_window_size(num_frames: int, window_size: int = 0) -> int:
    """If window_size<=0, use ~25% of T (at least 1)."""
    t = int(num_frames)
    if t <= 0:
        raise ValueError("num_frames must be >= 1")
    if window_size is not None and int(window_size) > 0:
        return max(1, min(int(window_size), t))
    return max(1, int(math.ceil(t / 4.0)))


def get_temporal_indices(
    num_frames: int,
    mode: str,
    window_size: int = 0,
    seed: int = 0,
) -> List[int]:
    """
    Return sorted unique frame indices in [0, T) for the given temporal mode.
    """
    t = int(num_frames)
    mode = str(mode).lower().strip()
    w = default_window_size(t, window_size)

    if mode == "all":
        return list(range(t))
    if mode == "early":
        return list(range(0, min(w, t)))
    if mode == "late":
        return list(range(max(0, t - w), t))
    if mode == "middle":
        start = max(0, (t - w) // 2)
        return list(range(start, min(t, start + w)))
    if mode == "random":
        g = torch.Generator()
        g.manual_seed(int(seed))
        perm = torch.randperm(t, generator=g).tolist()
        return sorted(perm[: min(w, t)])
    raise ValueError(
        "temporal_mode must be all|early|middle|late|random, got {!r}".format(mode)
    )


def build_temporal_mask(
    num_frames: int,
    selected_indices: Sequence[int],
    device=None,
    dtype=torch.bool,
) -> torch.Tensor:
    """
    Boolean mask shaped [1, T, 1, 1, 1] for broadcasting over [B,T,C,H,W].
    """
    t = int(num_frames)
    mask = torch.zeros(1, t, 1, 1, 1, dtype=dtype, device=device)
    idx = [int(i) for i in selected_indices]
    for i in idx:
        if i < 0 or i >= t:
            raise ValueError("temporal index {} out of range for T={}".format(i, t))
        mask[0, i, 0, 0, 0] = True
    return mask
