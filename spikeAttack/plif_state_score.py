# Forward-only PLIF timestep score S_t (no victim backward).
#
# PLIF in this repo:
#   v_pre = beta * v_prev + (1-beta) * dv
#   beta = 1 - sigmoid(w) = 1 - 1/tau
#   spike surrogate = ATan (alpha=2 by default)
#   hard reset cuts the leak chain at the next spike
#
# S_t(n) = atan'(v_pre - V_th) * (1 - beta**n_terms)
# n_terms = timesteps from t through first spike at/after t, else through T-1
#
# Channel-summed first-layer map is broadcast to both input polarities so dest
# can reuse adaptive move: t_dst*(j) = argmax_{t != t_src} (S_t(j) - S_src(j))

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

_PRINTED_LAYER = False


def atan_surrogate_grad(x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    """SpikingJelly ATan backward: alpha / (2 (1 + (pi * alpha * x / 2)^2))."""
    a = float(alpha)
    coef = (math.pi / 2.0) * a
    return x.new_tensor(a) / (2.0 * (1.0 + (coef * x).pow(2)))


def next_spike_time(spikes: torch.Tensor) -> torch.Tensor:
    """
    spikes: [T, ...] binary/float. Returns [T, ...] with values in {0..T}.
    next_hit[t] = min {k >= t : spikes[k] > 0.5}, or T if none.
    """
    fired = spikes > 0.5
    t_len = int(fired.shape[0])
    view = (t_len,) + (1,) * (fired.dim() - 1)
    times = torch.arange(t_len, device=fired.device, dtype=torch.float32).view(view)
    times = times.expand_as(fired)
    hit = torch.where(fired, times, torch.full_like(times, float(t_len)))
    rev_min = torch.cummin(torch.flip(hit, dims=[0]), dim=0)[0]
    return torch.flip(rev_min, dims=[0])


def persistence_truncated_st(
    v_pre: torch.Tensor,
    spikes: torch.Tensor,
    beta: float,
    v_threshold: float = 1.0,
    alpha: float = 2.0,
    silent_only: bool = True,
    use_persist: bool = False,
) -> torch.Tensor:
    """
    v_pre, spikes: [T, B, C, H, W]
    returns S: [T, B, C, H, W]

    Default is threshold proximity of silent neurons (S^{(1)}).
    Persistence (1 - beta**n_terms) is an early-t prior on this PLIF and
    empirically moved mass the wrong way on Gesture SpikeMax.
    """
    if v_pre.shape != spikes.shape:
        raise ValueError(
            "v_pre shape {} != spikes shape {}".format(tuple(v_pre.shape), tuple(spikes.shape))
        )
    sg = atan_surrogate_grad(v_pre - float(v_threshold), alpha=alpha)
    score = sg
    if use_persist:
        t_len = int(v_pre.shape[0])
        next_hit = next_spike_time(spikes)
        t_idx = torch.arange(t_len, device=v_pre.device, dtype=next_hit.dtype)
        t_idx = t_idx.view((t_len,) + (1,) * (v_pre.dim() - 1))
        end = next_hit.clamp(max=float(t_len - 1))
        n_terms = (end - t_idx + 1.0).clamp(min=1.0)
        b = float(beta)
        b = min(max(b, 0.0), 1.0)
        if abs(1.0 - b) < 1e-8:
            persist = n_terms
        else:
            persist = 1.0 - (v_pre.new_tensor(b) ** n_terms)
        score = score * persist
    if silent_only:
        score = score * (spikes <= 0.5).to(dtype=score.dtype)
    return score


def stack_recorded_seq(seq) -> torch.Tensor:
    if not seq:
        raise RuntimeError("empty v_pre/spike recording; enable _record_v_pre before forward")
    return torch.stack(list(seq), dim=0)


def plif_beta_from_w(module) -> float:
    w = module.w
    decay = torch.sigmoid(w.detach().reshape(()).float())
    return float((1.0 - decay).item())


def plif_atan_alpha(module) -> float:
    sf = getattr(module, "surrogate_function", None)
    if sf is None:
        return 2.0
    return float(getattr(sf, "alpha", 2.0))


def first_spatial_plif(net) -> Tuple[str, torch.nn.Module]:
    for name, module in net.named_modules():
        if module.__class__.__name__ == "PLIFNode":
            return name, module
    raise RuntimeError("no PLIFNode on net; state_aware dest requires PLIF")


def _plif_forward_with_v_pre(self, dv: torch.Tensor):
    if self.v_reset is None:
        self.v += (dv - self.v) * self.w.sigmoid()
    else:
        self.v += (dv - (self.v - self.v_reset)) * self.w.sigmoid()
    if getattr(self, "_record_v_pre", False):
        if not hasattr(self, "_v_pre_seq") or self._v_pre_seq is None:
            self._v_pre_seq = []
            self._spike_seq = []
        self._v_pre_seq.append(self.v.detach().clone())
    spike = self.neuronal_fire()
    if getattr(self, "_record_v_pre", False):
        self._spike_seq.append(spike.detach().clone())
    self.neuronal_reset(spike)
    return spike


def install_plif_v_pre_cache() -> None:
    """Patch models.PLIFNode.forward so pre-reset v can be read (idempotent)."""
    try:
        import models
    except ImportError as e:
        raise RuntimeError("models.PLIFNode not importable; set plif_root first") from e
    cls = models.PLIFNode
    if getattr(cls, "_v_pre_cache_installed", False):
        return
    cls.forward = _plif_forward_with_v_pre
    cls._v_pre_cache_installed = True


def set_v_pre_recording(module, enabled: bool) -> None:
    module._record_v_pre = bool(enabled)
    module._v_pre_seq = []
    module._spike_seq = []


def score_to_input_shape(
    s_tchw: torch.Tensor,
    x_shape,
    reduce: str = "temporal",
) -> torch.Tensor:
    """
    s_tchw: [T, B, C_hid, H', W'] first-layer neuron scores.
    x_shape: [B, T, C_in, H, W]
    reduce=temporal: one S_t per sample (TA: t* = argmax_t S_t), broadcast spatially.
    reduce=spatial: channel-sum, keep (h,w).
    """
    t_len, bsz, _c, hs, ws = s_tchw.shape
    _b, t_x, c_in, h, w = x_shape
    spatial = s_tchw.sum(dim=2)  # [T, B, H', W']
    mode = str(reduce).lower().strip()
    if mode == "temporal":
        tmap = spatial.mean(dim=(2, 3))  # [T, B]
        score = tmap.permute(1, 0).contiguous()  # [B, T]
        score = score[:, :, None, None, None].expand(bsz, t_x, c_in, h, w).contiguous()
        return score, tmap
    spatial = spatial.permute(1, 0, 2, 3).contiguous()  # [B, T, H', W']
    if hs != h or ws != w:
        spatial = F.interpolate(
            spatial.reshape(bsz * t_len, 1, hs, ws),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        ).reshape(bsz, t_len, h, w)
    score = spatial.unsqueeze(2).expand(bsz, t_x, c_in, h, w).contiguous()
    tmap = spatial.mean(dim=(2, 3)).permute(1, 0).contiguous()  # [T, B]
    return score, tmap


@torch.no_grad()
def first_layer_state_score(
    net,
    x: torch.Tensor,
    functional,
    layer_name: Optional[str] = None,
) -> torch.Tensor:
    """
    One victim forward, no backward. Returns score [B, T, C, H, W] aligned to x.
    """
    global _PRINTED_LAYER
    install_plif_v_pre_cache()
    if layer_name:
        matches = [(n, m) for n, m in net.named_modules() if n == layer_name]
        if not matches:
            raise RuntimeError("PLIF layer {!r} not found".format(layer_name))
        name, plif = matches[0]
    else:
        name, plif = first_spatial_plif(net)

    set_v_pre_recording(plif, True)
    functional.reset_net(net)
    try:
        _ = net(x)
        v_pre = stack_recorded_seq(plif._v_pre_seq)
        spikes = stack_recorded_seq(plif._spike_seq)
    finally:
        set_v_pre_recording(plif, False)
        functional.reset_net(net)

    if int(v_pre.shape[0]) != int(x.shape[1]):
        raise RuntimeError(
            "recorded T={} != input T={} on layer {}".format(
                int(v_pre.shape[0]), int(x.shape[1]), name
            )
        )

    beta = plif_beta_from_w(plif)
    alpha = plif_atan_alpha(plif)
    v_th = float(getattr(plif, "v_threshold", 1.0))
    s_neuron = persistence_truncated_st(
        v_pre, spikes, beta=beta, v_threshold=v_th, alpha=alpha,
        silent_only=True, use_persist=False,
    )
    score, tmap = score_to_input_shape(s_neuron, tuple(x.shape), reduce="spatial")
    if not _PRINTED_LAYER:
        tau = (1.0 / (1.0 - beta)) if (1.0 - beta) > 1e-8 else float("inf")
        print(
            "state_aware dest: layer={} beta={:.4f} tau={:.4f} v_th={:.3f} "
            "alpha={:.3f} silent_only=1 persist=0 reduce=spatial".format(
                name, beta, tau, v_th, alpha
            )
        )
        prof = tmap.mean(dim=1).detach().cpu().tolist()
        arg = int(max(range(len(prof)), key=lambda i: prof[i])) if prof else -1
        print(
            "state_aware S_t profile (batch mean): [{}] argmax_t={}".format(
                ", ".join("{:.4f}".format(v) for v in prof), arg
            )
        )
        _PRINTED_LAYER = True
    score = score.to(device=x.device, dtype=x.dtype)
    return score
