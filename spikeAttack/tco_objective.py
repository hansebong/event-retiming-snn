"""
Temporal Compression Objective (TCO)

L_TCO = sum_t w_t * spike_t,  w_t = (T - t + 1) / T  with t = 1 .. T (1-indexed).
In code we use zero-based t_idx (0 .. T-1): w = (T - t_idx) / T.

Normalized TCO (NTCO / TCO v2):

L_NTCO = (sum_t w_t * spike_t) / (sum_t spike_t + eps)

This removes the easiest spike-count-only escape route from vanilla TCO. Maximizing
L_NTCO is equivalent to minimizing SCM, up to a linear transformation.

Layer-balanced NTCO:

L_LB_NTCO = mean_l (sum_t w_t * spike_{l,t}) / (sum_t spike_{l,t} + eps)

This prevents a high-spike layer from dominating the global temporal objective.
"""

import torch


def tco_weight(t_idx, timesteps, gamma=1.0):
    """Weight for zero-based timestep index t_idx in [0, T-1].

    Default gamma=1 matches historical TCO / TW-early:
        w = (T - t_idx) / T
    General TW-early used on CIFAR10-DVS:
        w = ((T - t_idx) / T) ** gamma
    gamma=0 => all weights 1 (equivalent to unweighted SpikeMax).
    """
    T = float(timesteps)
    base = (T - float(t_idx)) / T
    g = float(gamma)
    if g == 1.0:
        return base
    return base ** g


def aggregate_spikes_per_timestep(timestep_by_layer):
    """Sum spike counts across layers for each timestep index."""
    per_t = {}
    for _, by_t in timestep_by_layer.items():
        for t_idx, count in by_t.items():
            per_t[t_idx] = per_t.get(t_idx, 0.0) + float(count)
    return per_t


def temporal_metrics(timestep_by_layer, timesteps):
    """
    Returns total_spikes, weighted_spikes (TCO score), peak_timestep (1-indexed),
    and scm (Spike Center of Mass, 1-indexed timesteps).
    """
    per_t = aggregate_spikes_per_timestep(timestep_by_layer)
    T = float(timesteps)
    total = sum(per_t.values())
    if total <= 0:
        return {
            "total_spikes": 0.0,
            "weighted_spikes": 0.0,
            "normalized_tco": 0.0,
            "peak_timestep": 0,
            "scm": 0.0,
        }
    weighted = sum(tco_weight(t_idx, T) * v for t_idx, v in per_t.items())
    peak_idx = max(per_t, key=lambda k: per_t[k])
    scm = sum((t_idx + 1) * per_t[t_idx] for t_idx in per_t) / total
    return {
        "total_spikes": total,
        "weighted_spikes": weighted,
        "normalized_tco": weighted / total,
        "peak_timestep": int(peak_idx) + 1,
        "scm": scm,
    }


def layer_temporal_metrics(timestep_by_layer, layer, timesteps):
    """Per-layer peak timestep and SCM."""
    by_t = timestep_by_layer.get(layer, {})
    return temporal_metrics({layer: by_t}, timesteps)


def layer_balanced_temporal_metrics(timestep_by_layer, timesteps):
    """
    Mean of per-layer normalized TCO and SCM over layers that emitted spikes.
    This is a reporting metric, not a differentiable loss.
    """
    layers = sorted(timestep_by_layer.keys())
    vals = []
    for layer in layers:
        m = layer_temporal_metrics(timestep_by_layer, layer, timesteps)
        if m["total_spikes"] > 0:
            vals.append(m)
    if not vals:
        return {"layer_count": 0, "normalized_tco": 0.0, "scm": 0.0}
    return {
        "layer_count": len(vals),
        "normalized_tco": sum(v["normalized_tco"] for v in vals) / float(len(vals)),
        "scm": sum(v["scm"] for v in vals) / float(len(vals)),
    }


class _IdentityInput(torch.nn.Module):
    def forward(self, x):
        return x


def forward_with_tco_spike_tracking(
    mod, x, normalized=False, layer_balanced=False, eps=1e-8, gamma=1.0
):
    """
    Differentiable TCO / TW-early loss for hybrid SNN (VGG_SNN_STDB / RESNET_SNN_STDB).
    Uses deterministic input (no Poisson) for stable gradients.

    gamma=1: classic TCO weights (T-t)/T
    gamma>1: sharpened early emphasis (matches DVS TW-early)
    gamma=0: all weights 1 => unweighted total spikes (SpikeMax-equivalent score)
    """
    T = float(mod.timesteps)
    weighted_spikes = x.new_tensor(0.0)
    total_spikes = x.new_tensor(0.0)
    layer_keys = []
    if hasattr(mod, "threshold") and isinstance(mod.threshold, dict) and len(mod.threshold) > 0:
        layer_keys = sorted(mod.threshold.keys())
    else:
        layer_keys = list(range(64))
    n_layers = max(1, len(layer_keys))
    layer_pos = {k: i for i, k in enumerate(layer_keys)}
    layer_weighted = [x.new_tensor(0.0) for _ in layer_keys]
    layer_total = [x.new_tensor(0.0) for _ in layer_keys]
    call_idx = 0
    orig_act = mod.act_func
    orig_input = getattr(mod, "input_layer", None)
    gamma = float(gamma)

    def tracked_act(mem_thr, last_spike):
        out = orig_act(mem_thr, last_spike)
        nonlocal weighted_spikes, total_spikes, call_idx
        t_idx = call_idx // n_layers
        layer_id = layer_keys[call_idx % n_layers]
        w_t = tco_weight(t_idx, T, gamma=gamma)
        s_t = out.sum()
        total_spikes = total_spikes + s_t
        weighted_spikes = weighted_spikes + w_t * s_t
        pos = layer_pos[layer_id]
        layer_total[pos] = layer_total[pos] + s_t
        layer_weighted[pos] = layer_weighted[pos] + w_t * s_t
        call_idx += 1
        return out

    mod.act_func = tracked_act
    if orig_input is not None:
        mod.input_layer = _IdentityInput()
    try:
        logits = mod(x)
    finally:
        mod.act_func = orig_act
        if orig_input is not None:
            mod.input_layer = orig_input
    if layer_balanced:
        ratios = [
            layer_weighted[i] / (layer_total[i] + float(eps))
            for i in range(len(layer_keys))
        ]
        return logits, torch.stack(ratios).mean()
    if normalized:
        return logits, weighted_spikes / (total_spikes + float(eps))
    return logits, weighted_spikes
