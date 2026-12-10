"""
Cost-aware spike objective.

L_cost = sum_l normalized_cost_l * spike_l
normalized_cost_l = layer_cost_l / max_j(layer_cost_j)

The cost-only attack objective is:

L = cost_lambda * L_cost

A hybrid variant is also supported:

L = L_spike + cost_lambda * L_cost

Supported cost definitions:
- dense: dense SynOP/MAC-style layer cost
- event: event-driven fan-out SynOP proxy to the next weighted layer
"""

import torch
import torch.nn as nn


class _IdentityInput(nn.Module):
    def forward(self, x):
        return x


def _conv_dense_synop_cost(conv, out_shape):
    if len(out_shape) < 4:
        return 0.0
    _, cout, hout, wout = out_shape[:4]
    kh, kw = conv.kernel_size
    cin_per_group = conv.in_channels // conv.groups
    return float(hout * wout * cout * cin_per_group * kh * kw)


def _linear_dense_synop_cost(linear, out_shape):
    del out_shape
    return float(linear.in_features * linear.out_features)


def _module_fanout_cost(module):
    """Event-driven fan-out cost of one input spike into this weighted module."""
    if isinstance(module, nn.Conv2d):
        kh, kw = module.kernel_size
        return float(module.out_channels * kh * kw)
    if isinstance(module, nn.Linear):
        return float(module.out_features)
    return 0.0


def _vgg_module_by_threshold_key(mod, layer_id):
    if hasattr(mod, "features") and layer_id < len(mod.features):
        return mod.features[layer_id]
    if hasattr(mod, "features") and hasattr(mod, "classifier") and layer_id >= len(mod.features):
        local_idx = layer_id - len(mod.features)
        if 0 <= local_idx < len(mod.classifier):
            return mod.classifier[local_idx]
    return None


def _resnet_threshold_module_map(mod):
    out = {}
    if hasattr(mod, "pre_process"):
        for pos in range(len(mod.pre_process)):
            if isinstance(mod.pre_process[pos], nn.Conv2d):
                out[pos] = mod.pre_process[pos]
    if hasattr(mod, "layers") and hasattr(mod, "pre_process"):
        pos = len(mod.pre_process)
        for block_group in range(1, 5):
            layer = mod.layers.get(block_group)
            if layer is None:
                continue
            for block in layer:
                residual = getattr(block, "residual", [])
                for l_idx in range(len(residual)):
                    if isinstance(residual[l_idx], nn.Conv2d):
                        out[pos] = residual[l_idx]
                        pos += 1
    return out


def _vgg_weighted_sequence(mod):
    seq = []
    if hasattr(mod, "features"):
        for idx in range(len(mod.features)):
            if isinstance(mod.features[idx], nn.Conv2d):
                seq.append({"key": idx, "module": mod.features[idx], "incoming_extra": None})
    if hasattr(mod, "features") and hasattr(mod, "classifier"):
        prev = len(mod.features)
        for idx in range(len(mod.classifier)):
            if isinstance(mod.classifier[idx], nn.Linear):
                seq.append({"key": prev + idx, "module": mod.classifier[idx], "incoming_extra": None})
    return seq


def _resnet_weighted_sequence(mod):
    seq = []
    if hasattr(mod, "pre_process"):
        for pos in range(len(mod.pre_process)):
            if isinstance(mod.pre_process[pos], nn.Conv2d):
                seq.append({"key": pos, "module": mod.pre_process[pos], "incoming_extra": None})
    if hasattr(mod, "layers") and hasattr(mod, "pre_process"):
        pos = len(mod.pre_process)
        for block_group in range(1, 5):
            layer = mod.layers.get(block_group)
            if layer is None:
                continue
            for block in layer:
                residual = getattr(block, "residual", [])
                identity = getattr(block, "identity", [])
                incoming_extra = identity[0] if len(identity) > 0 and isinstance(identity[0], nn.Conv2d) else None
                for l_idx in range(len(residual)):
                    if isinstance(residual[l_idx], nn.Conv2d):
                        seq.append(
                            {
                                "key": pos,
                                "module": residual[l_idx],
                                # A block input spike can fan out to both residual[0] and downsample identity.
                                "incoming_extra": incoming_extra if l_idx == 0 else None,
                            }
                        )
                        pos += 1
    if hasattr(mod, "classifier") and len(mod.classifier) > 0 and isinstance(mod.classifier[0], nn.Linear):
        seq.append({"key": pos, "module": mod.classifier[0], "incoming_extra": None})
    return seq


def _weighted_sequence(mod):
    if hasattr(mod, "features"):
        return _vgg_weighted_sequence(mod)
    if hasattr(mod, "pre_process"):
        return _resnet_weighted_sequence(mod)
    return []


def _event_cost_by_key(mod):
    """
    Event cost of a spike emitted by threshold layer k.
    It is the fan-out into the next weighted layer. For ResNet downsample blocks,
    the incoming identity conv fan-out is added to the next block's first conv fan-out.
    """
    seq = _weighted_sequence(mod)
    out = {}
    for i, item in enumerate(seq):
        # Final classifier output is not a spiking threshold layer in the hybrid models.
        if i + 1 >= len(seq):
            out[item["key"]] = 0.0
            continue
        nxt = seq[i + 1]
        cost = _module_fanout_cost(nxt["module"])
        if nxt.get("incoming_extra") is not None:
            cost += _module_fanout_cost(nxt["incoming_extra"])
        out[item["key"]] = cost
    return out


def _module_by_threshold_key(mod, layer_id, resnet_modules):
    module = _vgg_module_by_threshold_key(mod, layer_id)
    if module is not None:
        return module
    return resnet_modules.get(layer_id)


def _layer_cost(module, out_shape):
    if isinstance(module, nn.Conv2d):
        return _conv_dense_synop_cost(module, out_shape)
    if isinstance(module, nn.Linear):
        return _linear_dense_synop_cost(module, out_shape)
    return 0.0


def forward_with_cost_aware_spike_tracking(
    mod,
    x,
    cost_lambda=1.0,
    include_spike=False,
    cost_type="dense",
    eps=1e-8,
):
    """
    Differentiable hybrid SNN objective for VGG_SNN_STDB / RESNET_SNN_STDB.

    Uses deterministic input and accumulates one differentiable spike sum per
    threshold layer. Layer costs are computed from the first observed output shape
    and normalized by the max layer cost in the current model.
    """
    layer_keys = []
    if hasattr(mod, "threshold") and isinstance(mod.threshold, dict) and len(mod.threshold) > 0:
        layer_keys = sorted(mod.threshold.keys())
    else:
        layer_keys = list(range(64))
    n_layers = max(1, len(layer_keys))
    layer_pos = {k: i for i, k in enumerate(layer_keys)}
    layer_spikes = [x.new_tensor(0.0) for _ in layer_keys]
    raw_costs = [0.0 for _ in layer_keys]
    seen_cost = [False for _ in layer_keys]
    resnet_modules = _resnet_threshold_module_map(mod)
    event_costs = _event_cost_by_key(mod)

    call_idx = 0
    orig_act = mod.act_func
    orig_input = getattr(mod, "input_layer", None)

    def tracked_act(mem_thr, last_spike):
        out = orig_act(mem_thr, last_spike)
        nonlocal call_idx
        layer_id = layer_keys[call_idx % n_layers]
        pos = layer_pos[layer_id]
        layer_spikes[pos] = layer_spikes[pos] + out.sum()
        if not seen_cost[pos]:
            if cost_type == "event":
                raw_costs[pos] = float(event_costs.get(layer_id, 0.0))
            else:
                module = _module_by_threshold_key(mod, layer_id, resnet_modules)
                raw_costs[pos] = _layer_cost(module, tuple(out.shape))
            seen_cost[pos] = True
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

    spike_loss = torch.stack(layer_spikes).sum()
    max_cost = max(raw_costs) if raw_costs else 0.0
    if max_cost <= 0:
        cost_loss = x.new_tensor(0.0)
    else:
        norm_costs = x.new_tensor([c / (max_cost + float(eps)) for c in raw_costs])
        cost_loss = (torch.stack(layer_spikes) * norm_costs).sum()
    if include_spike:
        return logits, spike_loss + float(cost_lambda) * cost_loss
    return logits, float(cost_lambda) * cost_loss
