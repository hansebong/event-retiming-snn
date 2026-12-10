# State-aware tiny dest selector (TA md sections 5-6, 7.3).
#
# Features at each (polarity, h, w, t):
#   event_this, event_other, first-layer mean v_pre, mean spike, tau, V_th
# Label: oracle Adaptive dest t*(j) = argmax_{t != t_src} (g_t - g_src)
# Model: tiny 1D CNN over the timestep axis, weights shared across space.

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from plif_state_score import (
    first_spatial_plif,
    install_plif_v_pre_cache,
    plif_beta_from_w,
    set_v_pre_recording,
    stack_recorded_seq,
)

FEAT_DIM = 6


class TinyDestSelector(nn.Module):
    """1D CNN over T: [B, C, H, W, T, F] -> dest logits [B, C, H, W, T]."""

    def __init__(self, feat_dim: int = FEAT_DIM, hidden: int = 32, T: int = 20):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.hidden = int(hidden)
        self.T = int(T)
        self.net = nn.Sequential(
            nn.Conv1d(self.feat_dim, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=3, padding=1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.dim() != 6:
            raise ValueError("expected feat [B,C,H,W,T,F], got {}".format(tuple(feat.shape)))
        bsz, ch, h, w, t_len, fdim = feat.shape
        z = feat.reshape(bsz * ch * h * w, t_len, fdim).permute(0, 2, 1).contiguous()
        logits = self.net(z).squeeze(1)
        return logits.view(bsz, ch, h, w, t_len)

    def dest_score(self, feat: torch.Tensor) -> torch.Tensor:
        """Logits as [B, T, C, H, W] for relocation enforce."""
        logits = self.forward(feat)
        return logits.permute(0, 4, 1, 2, 3).contiguous()


def count_params(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


@torch.no_grad()
def extract_selector_features(net, x: torch.Tensor, functional) -> torch.Tensor:
    """
    One victim forward, no backward.
    Returns feat [B, 2, H, W, T, F] on x.device.
    """
    install_plif_v_pre_cache()
    _name, plif = first_spatial_plif(net)
    set_v_pre_recording(plif, True)
    functional.reset_net(net)
    try:
        _ = net(x)
        v_pre = stack_recorded_seq(plif._v_pre_seq)
        spikes = stack_recorded_seq(plif._spike_seq)
    finally:
        set_v_pre_recording(plif, False)
        functional.reset_net(net)

    bsz, t_x, c_in, h, w = x.shape
    if int(v_pre.shape[0]) != t_x:
        raise RuntimeError("feature T={} != input T={}".format(int(v_pre.shape[0]), t_x))
    v_map = v_pre.mean(dim=2).permute(1, 0, 2, 3).contiguous()
    s_map = spikes.mean(dim=2).permute(1, 0, 2, 3).contiguous()
    if v_map.shape[-2:] != (h, w):
        v_map = F.interpolate(v_map, size=(h, w), mode="bilinear", align_corners=False)
        s_map = F.interpolate(s_map, size=(h, w), mode="bilinear", align_corners=False)

    beta = plif_beta_from_w(plif)
    tau = (1.0 / (1.0 - beta)) if (1.0 - beta) > 1e-8 else 0.0
    v_th = float(getattr(plif, "v_threshold", 1.0))

    x_t = x.permute(0, 2, 3, 4, 1).contiguous()
    x_other = torch.flip(x_t, dims=[1])
    v_b = v_map.unsqueeze(1).expand(bsz, c_in, t_x, h, w).permute(0, 1, 3, 4, 2)
    s_b = s_map.unsqueeze(1).expand(bsz, c_in, t_x, h, w).permute(0, 1, 3, 4, 2)
    tau_b = torch.full((bsz, c_in, h, w, t_x), tau, device=x.device, dtype=x.dtype)
    vth_b = torch.full((bsz, c_in, h, w, t_x), v_th, device=x.device, dtype=x.dtype)
    feat = torch.stack(
        [x_t, x_other, v_b, s_b, tau_b, vth_b],
        dim=-1,
    )
    return feat


def oracle_dest_from_grad(
    x: torch.Tensor,
    grad: torch.Tensor,
    thr: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Per-spatial Adaptive dest:
      t_src = argmax_t x_t
      t_dst = argmax_{t != t_src} (g_t - g_src)
    Returns dest [B,C,H,W], mask [B,C,H,W], score [B,C,H,W,T] (g_t-g_src, src=-inf).
    """
    bsz, t_len, ch, h, w = x.shape
    n_spatial = ch * h * w
    fx = x.reshape(bsz, t_len, n_spatial)
    fg = grad.reshape(bsz, t_len, n_spatial)
    t_src = fx.argmax(dim=1)
    g_src = fg.gather(1, t_src.unsqueeze(1)).squeeze(1)
    score = fg - g_src.unsqueeze(1)
    src_mask = torch.zeros_like(score, dtype=torch.bool)
    src_mask.scatter_(1, t_src.unsqueeze(1), True)
    score = score.masked_fill(src_mask, float("-inf"))
    t_dst = score.argmax(dim=1)
    has = fx.max(dim=1).values > float(thr)
    dest = t_dst.view(bsz, ch, h, w)
    mask = has.view(bsz, ch, h, w)
    # [B,C,H,W,T] pair scores Adaptive uses; src timestep is masked.
    score_bchwt = score.view(bsz, t_len, ch, h, w).permute(0, 2, 3, 4, 1).contiguous()
    score_bchwt = score_bchwt.masked_fill(~torch.isfinite(score_bchwt), -30.0)
    return dest, mask, score_bchwt


def save_selector(path: str, model: TinyDestSelector, extra: Optional[Dict] = None) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "feat_dim": int(model.feat_dim),
        "hidden": int(model.hidden),
        "T": int(model.T),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_selector(path: str, device) -> TinyDestSelector:
    ckpt = torch.load(path, map_location=device)
    model = TinyDestSelector(
        feat_dim=int(ckpt.get("feat_dim", FEAT_DIM)),
        hidden=int(ckpt.get("hidden", 32)),
        T=int(ckpt.get("T", 20)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model
