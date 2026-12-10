"""
NeuSpike: neuromorphic spike-amplification objective (draft v0).

Motivation
----------
On event streams (e.g. N-MNIST + PLIF), plain SpikeMax
    L_sm = sum_{l,t} spike_{l,t}
can *decrease* internal spikes under FGSM/PGD: the signed step often erases
sparse events, which lowers activity while still hurting accuracy.

NeuSpike targets that failure mode with three ideas:

1) Event-density temporal weights
       ?_t = mean(x_t) over channels/spatial  (or soft-normalized density)
   so empty frames do not dominate the gradient budget.

2) Layer-balanced activity
       a_{l,t} = sum(spike_{l,t}) / capacity_l
       L = mean_l ( sum_t ?_t * a_{l,t} )
   so a single early high-fanout layer cannot monopolize the objective.

3) Optional event-preserving projection (attack-side, not loss-side)
       x_adv = clamp(max(x_clean, x_adv), 0, 1)
   which blocks the "delete events" escape observed with SpikeMax.

Variants (``mode``)
--------------------
- ``density_layer`` (default): (1)+(2) above
- ``density_total``: sum_t ?_t * sum_{l} a_{l,t}  (no layer mean)
- ``layer_only``: mean_l sum_t a_{l,t}             (ignore ?_t)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def event_density_per_timestep(x_btnchw: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    x: [B, T, C, H, W] neuromorphic frames in [0, 1] (or binary events).
    Returns ?: [T] batch-averaged spatial/channel density, L1-normalized over T.
    """
    if x_btnchw.dim() != 5:
        raise ValueError("expected x shaped [B, T, C, H, W], got {}".format(tuple(x_btnchw.shape)))
    # [T]
    dens = x_btnchw.mean(dim=(0, 2, 3, 4))
    dens = dens / (dens.sum() + float(eps))
    return dens


def soft_event_density_per_timestep(
    x_btnchw: torch.Tensor,
    temperature: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Differentiable soft density weights (still detached for ? in v0 by default)."""
    dens = x_btnchw.mean(dim=(0, 2, 3, 4))
    logits = dens / max(float(temperature), eps)
    return torch.softmax(logits, dim=0)


def layer_capacity(spike: torch.Tensor) -> float:
    """Per-sample capacity = number of spike sites (C*H*W or features)."""
    if spike.dim() < 2:
        return float(spike.numel())
    return float(spike[0].numel())


def aggregate_neuspike_loss(
    layer_timestep_spikes: Dict[str, List[torch.Tensor]],
    alpha_t: torch.Tensor,
    eps: float = 1e-8,
    mode: str = "density_layer",
) -> torch.Tensor:
    """
    Build NeuSpike scalar from hooked per-layer per-timestep spike tensors.

    layer_timestep_spikes[name][t] : spike tensor at timestep t (any shape with batch dim 0)
    alpha_t : [T]
    """
    if mode not in ("density_layer", "density_total", "layer_only"):
        raise ValueError("unknown NeuSpike mode: {}".format(mode))
    if len(layer_timestep_spikes) == 0:
        raise ValueError("no spike layers recorded")

    T = int(alpha_t.numel())
    device = alpha_t.device
    dtype = alpha_t.dtype

    layer_scores: List[torch.Tensor] = []
    total_score = torch.zeros((), device=device, dtype=dtype)

    for _name, spikes_t in layer_timestep_spikes.items():
        if len(spikes_t) == 0:
            continue
        cap = max(layer_capacity(spikes_t[0]), eps)
        layer_acc = torch.zeros((), device=device, dtype=dtype)
        for t_idx, spk in enumerate(spikes_t):
            if t_idx >= T:
                break
            a_lt = spk.sum() / cap
            if mode == "layer_only":
                w = torch.ones((), device=device, dtype=dtype)
            else:
                w = alpha_t[t_idx]
            term = w * a_lt
            layer_acc = layer_acc + term
            total_score = total_score + term
        layer_scores.append(layer_acc)

    if not layer_scores:
        return torch.zeros((), device=device, dtype=dtype)

    if mode == "density_layer":
        return torch.stack(layer_scores).mean()
    # density_total / layer_only both reduce to summed (weighted) activity here;
    # layer_only already used w=1; density_total keeps ?_t on the sum.
    return total_score


class SpikeHookTracker:
    """
    Forward hooks on spiking neuron modules (PLIFNode / LIFNode / similar).

    Call ``start()`` before a forward, then ``stop()`` / ``clear()`` after.
    With ``detach=False``, hooked spikes stay in the autograd graph for attacks.
    """

    def __init__(self, modules: Sequence[Tuple[str, nn.Module]], detach: bool = False):
        self.modules = list(modules)
        self.detach = detach
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self.layer_timestep_spikes: Dict[str, List[torch.Tensor]] = {}
        self._t_counters: Dict[str, int] = {}

    def _make_hook(self, name: str):
        def hook(_module, _inp, out):
            spk = out.detach() if self.detach else out
            if name not in self.layer_timestep_spikes:
                self.layer_timestep_spikes[name] = []
            self.layer_timestep_spikes[name].append(spk)
            self._t_counters[name] = self._t_counters.get(name, 0) + 1
            return None

        return hook

    def start(self):
        self.clear()
        for name, module in self.modules:
            self.handles.append(module.register_forward_hook(self._make_hook(name)))

    def stop(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def clear(self):
        self.layer_timestep_spikes = {}
        self._t_counters = {}

    def total_spike_sum(self) -> torch.Tensor:
        total = None
        for spikes_t in self.layer_timestep_spikes.values():
            for spk in spikes_t:
                s = spk.sum()
                total = s if total is None else total + s
        if total is None:
            raise RuntimeError("no spikes captured")
        return total


def find_spiking_modules(net: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Collect modules whose class name looks like a spiking neuron."""
    out: List[Tuple[str, nn.Module]] = []
    for name, module in net.named_modules():
        cls = module.__class__.__name__.lower()
        if "plif" in cls or cls.endswith("lifnode") or "spiking" in cls and "neuron" in cls:
            out.append((name, module))
        elif cls in ("plifnode", "lifnode", "ifnode", "parametricslifnode"):
            out.append((name, module))
    return out


def project_event_preserve(
    x_adv: torch.Tensor,
    x_clean: torch.Tensor,
    clip_min: float = 0.0,
    clip_max: float | None = 1.0,
) -> torch.Tensor:
    """Only allow adding / strengthening events; never erase existing mass."""
    out = torch.maximum(x_adv, x_clean)
    if clip_min is not None:
        out = torch.clamp(out, min=clip_min)
    if clip_max is not None:
        out = torch.clamp(out, max=clip_max)
    return out


def project_support_only(
    x_adv: torch.Tensor,
    x_clean: torch.Tensor,
    clip_min: float = 0.0,
    clip_max: float | None = 1.0,
    thr: float = 0.0,
) -> torch.Tensor:
    """
    Only strengthen existing nonzero event locations; do not create new events.
    x_adv = where(x_clean > thr, max(x_adv, x_clean), x_clean)
    """
    support = x_clean > thr
    strengthened = torch.maximum(x_adv, x_clean)
    out = torch.where(support, strengthened, x_clean)
    if clip_min is not None:
        out = torch.clamp(out, min=clip_min)
    if clip_max is not None:
        out = torch.clamp(out, max=clip_max)
    return out


def project_linf_box(
    x_adv: torch.Tensor,
    x_clean: torch.Tensor,
    eps: float,
    clip_min: float = 0.0,
    clip_max: float | None = 1.0,
) -> torch.Tensor:
    out = torch.min(torch.max(x_adv, x_clean - eps), x_clean + eps)
    if clip_min is not None:
        out = torch.clamp(out, min=clip_min)
    if clip_max is not None:
        out = torch.clamp(out, max=clip_max)
    return out


@torch.no_grad()
def summarize_spike_dict(layer_timestep_spikes: Dict[str, List[torch.Tensor]]) -> Dict[str, float]:
    per_layer = {}
    total = 0.0
    for name, spikes_t in layer_timestep_spikes.items():
        s = float(sum(spk.detach().sum().item() for spk in spikes_t))
        per_layer[name] = s
        total += s
    return {"total": total, "per_layer": per_layer}
