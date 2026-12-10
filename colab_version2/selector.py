"""Tiny Selector: predicts the Adaptive oracle score field without victim backward.

Target = d SynOps / dx, centered over T per site and scaled by its per-sample
std on event sites. plan_greedy only uses within-site differences and a
per-sample ranking, so this target loses nothing the oracle decision needs and
Selector and Adaptive share the exact same move rule.

Input per polarity p (F = 5 + G + D):
  local  : log1p x_p, log1p x_{1-p}, stem pre-reset h, stem spike, near-threshold
  deep   : 4 ResidualBlock maps x (spike rate, ATan σ')
  global : per-stage SynOps share over t, event share over t, t/(T-1)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from retiming import budget, plan_greedy, plan_vector

N_LOCAL = 5
N_DEEP = 8


def site_mask(x: torch.Tensor) -> torch.Tensor:
    """[B,T,C,H,W] -> [B,1,C,H,W], 1 where the site has any event."""
    return (x.sum(1, keepdim=True) > 0).float()


def center(s: torch.Tensor) -> torch.Tensor:
    return s - s.mean(1, keepdim=True)


def normalize_target(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    gc = center(g.float())
    m = site_mask(x)
    denom = (m.flatten(1).sum(1) * g.shape[1]).clamp_min(1.0)
    std = ((gc.pow(2) * m).flatten(1).sum(1) / denom).sqrt().clamp_min(1e-12)
    return gc / std.view(-1, 1, 1, 1, 1)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    m = site_mask(x)
    err = (center(pred) - target).pow(2) * m
    return err.sum() / (m.sum() * pred.shape[1]).clamp_min(1.0)


def spo_plus_loss(pred: torch.Tensor, target: torch.Tensor, x: torch.Tensor, rho: float,
                  max_per_voxel: int = 0) -> torch.Tensor:
    """SPO+ for max c^T w, w = x_adv - x from plan_greedy.

    ℓ = (2ĉ − c)^T w*(2ĉ − c) − 2 ĉ^T w*(c) + c^T w*(c).
    Plans are detached; gradient is 2 (w_{2ĉ−c} − w*_c).
    """
    pred = pred.float()
    target = target.float()
    ks = budget(x, rho)
    tot = pred.new_zeros(())
    n = 0
    for b, k in enumerate(ks.tolist()):
        if k <= 0:
            continue
        w_star = plan_vector(plan_greedy(x[b], target[b], k, max_per_voxel), x[b]).detach()
        w_alt = plan_vector(plan_greedy(x[b], (2.0 * pred[b] - target[b]).detach(), k, max_per_voxel), x[b]).detach()
        pb, tb = pred[b], target[b]
        tot = tot + (2.0 * pb - tb).mul(w_alt).sum() - 2.0 * pb.mul(w_star).sum() + tb.mul(w_star).sum()
        n += 1
    return tot / max(n, 1)


def selector_loss(pred, target, x, rho, kind: str = "mse", mse_weight: float = 0.1, max_per_voxel: int = 0):
    if kind == "mse":
        return masked_mse(pred, target, x)
    spo = spo_plus_loss(pred, target, x, rho, max_per_voxel)
    if kind == "spo":
        return spo
    if kind == "spo+mse":
        return spo + float(mse_weight) * masked_mse(pred, target, x)
    raise ValueError("unknown loss {}".format(kind))


def build_features(
    x: torch.Tensor,
    stem: torch.Tensor,
    glob: torch.Tensor,
    deep: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """x [B,T,C,H,W], stem [B,3,T,H,W], glob [B,G,T], deep [B,D,T,H,W] -> [B*C, F, T, H, W]."""
    bsz, t_len, ch, h, w = x.shape
    ev = torch.log1p(x.float()).permute(0, 2, 1, 3, 4)
    this = ev.unsqueeze(2)
    other = ev.flip(1).unsqueeze(2)
    stem_b = stem.float().unsqueeze(1).expand(bsz, ch, -1, t_len, h, w)
    g = glob.shape[1]
    glob_b = glob.float()[:, None, :, :, None, None].expand(bsz, ch, g, t_len, h, w)
    parts = [this, other, stem_b, glob_b]
    if deep is not None:
        deep_b = deep.float().unsqueeze(1).expand(bsz, ch, -1, t_len, h, w)
        parts.append(deep_b)
    feat = torch.cat(parts, dim=2)
    return feat.reshape(bsz * ch, feat.shape[2], t_len, h, w)


class TinySelector(nn.Module):
    """3D conv over (t,h,w), shared across polarities. Output [B,T,C,H,W]."""

    def __init__(self, n_glob: int, hidden: int = 24, n_deep: int = 0, wide_time: Optional[bool] = None):
        super().__init__()
        self.n_glob = int(n_glob)
        self.hidden = int(hidden)
        self.n_deep = int(n_deep)
        self.wide_time = bool(self.n_deep > 0 if wide_time is None else wide_time)
        f = N_LOCAL + self.n_glob + self.n_deep
        layers = [
            nn.Conv3d(f, hidden, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden, hidden, 3, padding=(1, 2, 2), dilation=(1, 2, 2)),
            nn.ReLU(inplace=True),
        ]
        if self.wide_time:
            layers += [
                nn.Conv3d(hidden, hidden, 3, padding=(4, 1, 1), dilation=(4, 1, 1)),
                nn.ReLU(inplace=True),
            ]
        layers.append(nn.Conv3d(hidden, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
        stem: torch.Tensor,
        glob: torch.Tensor,
        deep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, t_len, ch, h, w = x.shape
        if self.n_deep and deep is None:
            raise ValueError("selector n_deep={} needs deep features".format(self.n_deep))
        if not self.n_deep:
            deep = None
        out = self.net(build_features(x, stem, glob, deep))
        return out.view(bsz, ch, t_len, h, w).transpose(1, 2).contiguous()


def save_selector(path: str, model: TinySelector, **extra) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_glob": model.n_glob,
            "hidden": model.hidden,
            "n_deep": model.n_deep,
            "wide_time": model.wide_time,
            **extra,
        },
        path,
    )


def load_selector(path: str, device) -> TinySelector:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = TinySelector(
        ckpt["n_glob"],
        ckpt["hidden"],
        n_deep=int(ckpt.get("n_deep", 0)),
        wide_time=ckpt.get("wide_time"),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model.to(device).eval()
