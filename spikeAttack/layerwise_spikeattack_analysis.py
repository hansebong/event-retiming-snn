import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data.dataloader import DataLoader
try:
    from torchvision import datasets, transforms
except ImportError:
    datasets = None
    transforms = None

import model_loader
from fgsm import FastGradientSign
from nmnist_dataset import NMNISTDataset, resolve_nmnist_root
from pgd import ProjectedGradientDescent
from sparse import SparseGradientAttack
from tco_objective import (
    layer_balanced_temporal_metrics,
    layer_temporal_metrics,
    temporal_metrics,
    tco_weight,
)
from utils import Accuracy, normalization_function

try:
    from utils import normalization_defaults, resolve_cifar_root
except ImportError:
    # Colab Drive may still have an older utils.py — keep CIFAR-100 runs working.
    from utils import resolve_cifar10_root

    def resolve_cifar_root(data_root_arg, dataset="CIFAR10"):
        dataset = str(dataset).upper()
        if dataset == "CIFAR10":
            return resolve_cifar10_root(data_root_arg)
        import os
        from os.path import expanduser

        batch_dir = "cifar-100-python"
        if not data_root_arg or not str(data_root_arg).strip():
            return expanduser("~"), True
        root = os.path.abspath(os.path.expanduser(str(data_root_arg).strip()))
        if os.path.isdir(os.path.join(root, batch_dir)):
            return root, False
        nested = os.path.join(root, "CIFAR-100Dataset", batch_dir)
        if os.path.isdir(nested):
            return os.path.join(root, "CIFAR-100Dataset"), False
        raise FileNotFoundError(
            "CIFAR-100 data not found under --data_root={}. "
            "Need {}/{}".format(data_root_arg, root, batch_dir)
        )

    def normalization_defaults(dataset="CIFAR10"):
        dataset = str(dataset).upper()
        if dataset == "CIFAR100":
            return [0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]
        if dataset == "NMNIST":
            return [0.0, 0.0], [1.0, 1.0]
        return [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Layer-wise SpikeAttack effect analysis on CIFAR10 / CIFAR100 / NMNIST",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seed", default=2, type=int)
    parser.add_argument("--dataset", default="CIFAR10", type=str)
    parser.add_argument("--arch", default="VGG5", type=str)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--num_batches", default=20, type=int, help="-1 means full test set")

    parser.add_argument(
        "--mean",
        default="",
        type=str,
        help="channel means (empty: CIFAR10 0.5 or CIFAR100 hybrid defaults)",
    )
    parser.add_argument(
        "--std",
        default="",
        type=str,
        help="channel stds (empty: CIFAR10 0.5 or CIFAR100 hybrid defaults)",
    )

    parser.add_argument("--epsilon", default=8, type=int)
    parser.add_argument("--eps_iter", default=2, type=int)
    parser.add_argument("--pgd_steps", default=7, type=int)
    parser.add_argument("--rand_init", default=1, type=int)
    parser.add_argument(
        "--preset",
        default="default",
        type=str,
        choices=["default", "strong", "extreme"],
        help="strong: eps=16, PGD steps=20; extreme: eps=32, PGD steps=50 (larger spike/acc drop)",
    )
    parser.add_argument("--source", default="snnbp", type=str)
    parser.add_argument("--target", default="snnbp", type=str)
    parser.add_argument("--attack", default="pgd", type=str, help="fgsm|pgd|sparse")
    parser.add_argument(
        "--sparsity_ratio",
        default=0.01,
        type=float,
        help="For --attack sparse: fraction of input elements editable per sample.",
    )
    parser.add_argument(
        "--top_k",
        default=0,
        type=int,
        help="For --attack sparse: absolute editable elements per sample. "
             "If >0, overrides --sparsity_ratio.",
    )
    parser.add_argument(
        "--sparse_steps",
        default=0,
        type=int,
        help="For --attack sparse: optimization steps. 0 means use --pgd_steps.",
    )
    parser.add_argument(
        "--paired_eval_seed",
        default=-1,
        type=int,
        help=(
            "If >=0, reset torch RNG to this seed before clean eval and again before "
            "adv eval so both use the same RNG stream (evaluation fairness). "
            "Does not change FGSM/PGD/Sparse optimization internals. "
            "Default -1: no paired reset. Note: VGG11 layerwise spike tracking already "
            "uses IdentityInput (Poisson off)."
        ),
    )
    parser.add_argument(
        "--objective",
        default="spike_max",
        type=str,
        choices=[
            "spike_max",
            "tw_early",
            "ce",
            "temporal_compression",
            "temporal_compression_norm",
            "layer_balanced_temporal_compression",
            "cost_aware_spike",
            "cost_aware_spike_hybrid",
        ],
        help=(
            "spike_max: Eq.7 total spikes; tw_early: sum_t ((T-t)/T)^tw_gamma * spike_t; "
            "temporal_compression: sum_t w_t*spike_t; "
            "temporal_compression_norm: normalized TCO = weighted/total; "
            "layer_balanced_temporal_compression: mean layer-wise normalized TCO; "
            "cost_aware_spike: cost_lambda * normalized cost-weighted spikes (cost-only); "
            "cost_aware_spike_hybrid: total spikes + cost_lambda * normalized cost-weighted spikes; "
            "ce: cross-entropy"
        ),
    )
    parser.add_argument(
        "--tw_gamma",
        default=1.0,
        type=float,
        help="Gamma for --objective tw_early: w_t=((T-t)/T)^tw_gamma. gamma=0 ~= SpikeMax weights.",
    )
    parser.add_argument(
        "--metrics_csv",
        default="",
        type=str,
        help="Optional one-row run metrics CSV (for static TW control runner).",
    )
    parser.add_argument(
        "--cost_lambda",
        default=1.0,
        type=float,
        help=(
            "Weight for cost-aware objectives. cost_aware_spike uses "
            "L = cost_lambda * L_cost; cost_aware_spike_hybrid uses "
            "L = L_spike + cost_lambda * L_cost."
        ),
    )
    parser.add_argument(
        "--cost_type",
        default="dense",
        type=str,
        choices=["dense", "event"],
        help=(
            "Cost model for cost-aware objectives and cost-weighted reports. "
            "dense: layer dense SynOP/MAC proxy; event: next-layer fan-out SynOP proxy."
        ),
    )
    parser.add_argument(
        "--spike_form",
        default="eq7",
        type=str,
        choices=["eq7", "eq8", "eq9"],
        help="Spike objective form used when --objective spike_max (paper Eq.7/8/9).",
    )
    parser.add_argument("--type", default="wb", type=str, help="wb|bb")
    parser.add_argument("--targeted", default="False", type=str)

    parser.add_argument("--source_ckpt", default="", type=str, help="override source checkpoint path")
    parser.add_argument("--target_ckpt", default="", type=str, help="override target checkpoint path")
    parser.add_argument("--out_csv", default="layerwise_spikeattack_analysis.csv", type=str)
    parser.add_argument(
        "--save_timestep_spikes",
        action="store_true",
        help="save timestep-by-layer spike table (clean/adv) to CSV",
    )
    parser.add_argument(
        "--timestep_out_csv",
        default="",
        type=str,
        help="optional output CSV for timestep-by-layer spikes; default: <out_csv>_timestep.csv",
    )
    parser.add_argument(
        "--ntr_alpha",
        default=0.9,
        type=float,
        help="Near-threshold lower bound as fraction of theta: alpha*theta <= V < theta",
    )
    parser.add_argument(
        "--data_root",
        default="",
        type=str,
        help="CIFAR root (contains cifar-10-batches-py or cifar-100-python). "
        "For NMNIST, root contains Train/Train and Test/Test. Empty: use default data root.",
    )
    parser.add_argument(
        "--nmnist_model_dataset",
        default="auto",
        type=str,
        choices=["auto", "NMNIST", "MNIST", "CIFAR10"],
        help=(
            "Frame convention for --dataset NMNIST. auto reads checkpoint model_dataset; "
            "MNIST matches neuromorphic checkpoints that use 1x28 input."
        ),
    )
    args = parser.parse_args()
    # Stronger L_inf attacks so layer-wise spike deltas are more visible (accuracy will drop more).
    if args.preset == "strong":
        args.epsilon = 16
        args.eps_iter = max(args.eps_iter, 4)
        args.pgd_steps = max(args.pgd_steps, 20)
    elif args.preset == "extreme":
        args.epsilon = 32
        args.eps_iter = max(args.eps_iter, 4)
        args.pgd_steps = max(args.pgd_steps, 50)
    return args


def build_model_paths(attack_type, source_override, target_override, architecture="VGG5", dataset="CIFAR10"):
    model_dir = os.getcwd()
    _hybrid_snn_ckpt = model_loader.hybrid_snn_ckpt_path(architecture, dataset=dataset)
    default_paths = {
        "ann_wb": model_dir + "/ann_checkpoint1.pt",
        "ann_bb": model_dir + "/ann_checkpoint2.pt",
        "snnconv_wb": model_dir + "/ann_checkpoint1.pt",
        "snnconv_bb": model_dir + "/ann_checkpoint2.pt",
        "snnbp_wb": _hybrid_snn_ckpt,
        "snnbp_bb": model_dir + "/snnbp_checkpoint2.pt",
    }

    source_path = source_override if source_override else default_paths
    target_path = target_override if target_override else default_paths
    if isinstance(source_path, dict):
        source_path = source_path
    else:
        source_path = {"_override": source_path}
    if isinstance(target_path, dict):
        target_path = target_path
    else:
        target_path = {"_override": target_path}
    return default_paths, source_path, target_path


def resolve_ckpt(default_paths, override_map, model_name, side_type):
    if "_override" in override_map:
        return override_map["_override"]
    return default_paths[model_name + "_" + side_type]


def checkpoint_model_dataset(path, fallback="NMNIST"):
    if not path or not os.path.isfile(path):
        return fallback
    try:
        stored = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        stored = torch.load(path, map_location="cpu")
    except Exception:
        return fallback
    if isinstance(stored, dict) and stored.get("model_dataset"):
        return str(stored.get("model_dataset")).upper()
    return fallback


def near_threshold_from_mem_thr(mem_thr, alpha=0.9):
    """mem_thr = V/theta - 1; near-threshold iff alpha*theta <= V < theta."""
    lo = alpha - 1.0
    near = ((mem_thr >= lo) & (mem_thr < 0)).float().sum().item()
    return near, float(mem_thr.numel())


def get_snn_layer_ntr_counts(model):
    """Per-layer near-threshold counts and denominators from the last forward pass."""
    mod = model.module
    near = getattr(mod, "layer_near_threshold_near", None)
    denom = getattr(mod, "layer_near_threshold_denom", None)
    if isinstance(near, dict) and isinstance(denom, dict) and near:
        return dict(near), dict(denom)
    return {}, {}


def layer_spike_capacity_stats(denom_map, sample_count, timesteps, layer):
    """
    Binary SNN: at most one spike per neuron per timestep.
    max_spikes_per_sample = neurons * timesteps
    max_spikes_run = neurons * timesteps * sample_count (matches accumulated denom_map).
    """
    if layer == "total_spikes":
        return 0.0, 0.0, 0.0
    max_run = float(denom_map.get(layer, 0.0))
    t_steps = float(timesteps)
    n_samples = float(sample_count)
    if max_run <= 0 or n_samples <= 0 or t_steps <= 0:
        return 0.0, 0.0, 0.0
    neurons = max_run / (n_samples * t_steps)
    max_per_sample = neurons * t_steps
    return neurons, max_per_sample, max_run


def merge_timestep_spikes(total_map, batch_map):
    for layer, by_t in batch_map.items():
        cur = total_map.setdefault(layer, {})
        for t_idx, v in by_t.items():
            cur[t_idx] = cur.get(t_idx, 0.0) + float(v)


def get_snn_layer_metrics(model):
    metrics = {}
    if hasattr(model.module, "layer_spike_sums"):
        metrics = dict(model.module.layer_spike_sums)
    if metrics:
        return metrics
    # Fallback for models that do not expose per-timestep spike sums
    # (e.g. hybrid RESNET20 path): count neurons that fired at least once.
    if hasattr(model.module, "spike") and isinstance(model.module.spike, dict):
        for k, v in sorted(model.module.spike.items()):
            if not torch.is_tensor(v):
                continue
            if v.dim() == 2 and k == max(model.module.spike.keys()):
                # final classifier membrane output, not a spiking layer
                continue
            fired_once = (v > -1000).float().sum().item()
            metrics["spike_proxy_{}".format(k)] = float(fired_once)
    return metrics


def _layer_name_from_index(mod, idx):
    if hasattr(mod, "features") and idx < len(mod.features):
        return "features_{}".format(idx)
    if hasattr(mod, "features") and hasattr(mod, "classifier") and idx >= len(mod.features):
        return "classifier_{}".format(idx)
    # For non-VGG models (e.g. RESNET20 fallback), spike-report keys are built as
    # features_<threshold_key>. Align membrane/PD keys to the same namespace.
    if hasattr(mod, "threshold") and isinstance(mod.threshold, dict) and idx in mod.threshold:
        return "features_{}".format(idx)
    return "classifier_{}".format(idx)


def get_membrane_metrics(model):
    metrics = {}
    mod = model.module
    if not hasattr(mod, "mem") or not isinstance(mod.mem, dict):
        return metrics
    for k, v in sorted(mod.mem.items()):
        if not torch.is_tensor(v):
            continue
        # report per-layer absolute membrane magnitude (batch-averaged proxy)
        metrics[_layer_name_from_index(mod, k)] = float(v.detach().abs().mean().item())
    return metrics


def get_membrane_tensors(model):
    tensors = {}
    mod = model.module
    if not hasattr(mod, "mem") or not isinstance(mod.mem, dict):
        return tensors
    for k, v in sorted(mod.mem.items()):
        if not torch.is_tensor(v):
            continue
        tensors[_layer_name_from_index(mod, k)] = v.detach()
    return tensors


def get_layerwise_pd(clean_mem_tensors, adv_mem_tensors):
    out = {}
    layers = set(clean_mem_tensors.keys()) & set(adv_mem_tensors.keys())
    for layer in sorted(layers):
        c = clean_mem_tensors[layer]
        a = adv_mem_tensors[layer]
        if c.shape != a.shape:
            continue
        d = (a - c).reshape(a.size(0), -1)
        out[layer] = {
            "linf": float(d.abs().max(dim=1)[0].mean().item()),
            "l2": float(torch.norm(d, p=2, dim=1).mean().item()),
            "l1": float(torch.norm(d, p=1, dim=1).mean().item()),
        }
    return out


def _record_layer_shapes(shape_map, tensor_map):
    """Remember one representative activation/membrane shape per reported layer."""
    for layer, tensor in tensor_map.items():
        if layer not in shape_map and torch.is_tensor(tensor):
            shape_map[layer] = tuple(tensor.shape)


def _conv_dense_synop_cost(conv, shape):
    """
    Dense conv synaptic operation cost for one timestep / one sample:
      Hout * Wout * Cout * (Cin/groups) * Kh * Kw

    This is a layer cost used for analysis only. We multiply observed spike counts
    by this value to get cost-weighted spikes.
    """
    if len(shape) < 4:
        return 0.0
    _, cout, hout, wout = shape[:4]
    kh, kw = conv.kernel_size
    cin_per_group = conv.in_channels // conv.groups
    return float(hout * wout * cout * cin_per_group * kh * kw)


def _linear_dense_synop_cost(linear, shape):
    """Dense linear synaptic operation cost for one timestep / one sample."""
    del shape
    return float(linear.in_features * linear.out_features)


def _module_fanout_cost(module):
    """Event-driven fan-out cost of one input spike into this weighted module."""
    if isinstance(module, nn.Conv2d):
        kh, kw = module.kernel_size
        return float(module.out_channels * kh * kw)
    if isinstance(module, nn.Linear):
        return float(module.out_features)
    return 0.0


def _vgg_layer_module_by_report_name(mod, layer):
    if layer.startswith("features_") and hasattr(mod, "features"):
        idx = int(layer.split("_", 1)[1])
        if 0 <= idx < len(mod.features):
            return mod.features[idx]
    if layer.startswith("classifier_") and hasattr(mod, "classifier"):
        idx = int(layer.split("_", 1)[1])
        prev = len(mod.features) if hasattr(mod, "features") else 0
        local_idx = idx - prev
        if 0 <= local_idx < len(mod.classifier):
            return mod.classifier[local_idx]
    return None


def _resnet_threshold_module_map(mod):
    """
    Map RESNET_SNN_STDB threshold keys to actual Conv2d modules.
    Report names are features_<threshold_key> in this script.
    """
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
    seq = _weighted_sequence(mod)
    out = {}
    for i, item in enumerate(seq):
        if i + 1 >= len(seq):
            out[item["key"]] = 0.0
            continue
        nxt = seq[i + 1]
        cost = _module_fanout_cost(nxt["module"])
        if nxt.get("incoming_extra") is not None:
            cost += _module_fanout_cost(nxt["incoming_extra"])
        out[item["key"]] = cost
    return out


def _threshold_key_from_report_name(layer):
    if layer.startswith("features_") or layer.startswith("classifier_"):
        try:
            return int(layer.split("_", 1)[1])
        except ValueError:
            return None
    return None


def build_layer_cost_map(mod, layer_shape_map, cost_type="dense"):
    """
    Returns {reported_layer_name: synaptic operation cost}.

    dense: output feature map size * dense Conv/Linear operation size.
    event: next weighted layer fan-out caused by one emitted spike.
    """
    costs = {}
    resnet_modules = _resnet_threshold_module_map(mod)
    event_costs = _event_cost_by_key(mod)
    for layer, shape in layer_shape_map.items():
        if cost_type == "event":
            key = _threshold_key_from_report_name(layer)
            costs[layer] = float(event_costs.get(key, 0.0)) if key is not None else 0.0
            continue
        module = _vgg_layer_module_by_report_name(mod, layer)
        if module is None and layer.startswith("features_"):
            try:
                idx = int(layer.split("_", 1)[1])
                module = resnet_modules.get(idx)
            except ValueError:
                module = None
        if isinstance(module, nn.Conv2d):
            costs[layer] = _conv_dense_synop_cost(module, shape)
        elif isinstance(module, nn.Linear):
            costs[layer] = _linear_dense_synop_cost(module, shape)
        else:
            costs[layer] = 0.0
    return costs


class _IdentityInput(nn.Module):
    def forward(self, x):
        return x


def forward_with_total_spike_tracking(model, x_norm, ntr_alpha=0.9, collect_timestep=False):
    """
    Generic SNN fallback: deterministic input + exact total emitted spikes
    accumulated from act_func outputs across all layers/timesteps.
    Also accumulates near-threshold counts (NTR numerator/denominator) per layer.
    """
    mod = model.module
    total_spikes = x_norm.new_tensor(0.0)
    layer_spike_sums = {}
    layer_ntr_near = {}
    layer_ntr_denom = {}
    layer_timestep_spikes = {}
    layer_keys = []
    if hasattr(mod, "threshold") and isinstance(mod.threshold, dict) and len(mod.threshold) > 0:
        layer_keys = sorted(mod.threshold.keys())
    else:
        layer_keys = list(range(64))
    n_layers = max(1, len(layer_keys))
    call_idx = 0
    orig_act = mod.act_func
    orig_input = getattr(mod, "input_layer", None)

    def tracked_act(mem_thr, last_spike):
        out = orig_act(mem_thr, last_spike)
        nonlocal total_spikes, call_idx
        total_spikes = total_spikes + out.sum()
        layer_id = layer_keys[call_idx % n_layers]
        layer_name = _layer_name_from_index(mod, layer_id)
        layer_spike_sums[layer_name] = layer_spike_sums.get(layer_name, 0.0) + float(out.sum().detach().item())
        if collect_timestep:
            t_idx = call_idx // n_layers
            per_layer = layer_timestep_spikes.setdefault(layer_name, {})
            per_layer[t_idx] = per_layer.get(t_idx, 0.0) + float(out.sum().detach().item())
        near, denom = near_threshold_from_mem_thr(mem_thr, alpha=ntr_alpha)
        layer_ntr_near[layer_name] = layer_ntr_near.get(layer_name, 0.0) + near
        layer_ntr_denom[layer_name] = layer_ntr_denom.get(layer_name, 0.0) + denom
        call_idx += 1
        return out

    mod.act_func = tracked_act
    if orig_input is not None:
        mod.input_layer = _IdentityInput()
    try:
        logits = model(x_norm)
    finally:
        mod.act_func = orig_act
        if orig_input is not None:
            mod.input_layer = orig_input
    layer_spike_sums["total_spikes"] = float(total_spikes.detach().item())
    return logits, layer_spike_sums, layer_ntr_near, layer_ntr_denom, layer_timestep_spikes


def forward_with_vgg_spike_tracking(model, x_norm, ntr_alpha=0.9, collect_timestep=False):
    mod = model.module
    layer_spike_sums = {}
    layer_ntr_near = {}
    layer_ntr_denom = {}
    layer_timestep_spikes = {}
    layer_keys = sorted(mod.threshold.keys()) if hasattr(mod, "threshold") else []
    n_layers = max(1, len(layer_keys))
    call_idx = 0
    orig_act = mod.act_func

    def tracked_act(mem_thr):
        out = orig_act(mem_thr)
        nonlocal call_idx
        layer_id = layer_keys[call_idx % n_layers] if layer_keys else call_idx
        layer_name = _layer_name_from_index(mod, layer_id)
        s = float(out.sum().detach().item())
        layer_spike_sums[layer_name] = layer_spike_sums.get(layer_name, 0.0) + s
        if collect_timestep:
            t_idx = call_idx // n_layers
            per_layer = layer_timestep_spikes.setdefault(layer_name, {})
            per_layer[t_idx] = per_layer.get(t_idx, 0.0) + s
        near, denom = near_threshold_from_mem_thr(mem_thr, alpha=ntr_alpha)
        layer_ntr_near[layer_name] = layer_ntr_near.get(layer_name, 0.0) + near
        layer_ntr_denom[layer_name] = layer_ntr_denom.get(layer_name, 0.0) + denom
        call_idx += 1
        return out

    mod.act_func = tracked_act
    try:
        logits, _, _, _ = model(x_norm, 0, False)
    finally:
        mod.act_func = orig_act
    layer_spike_sums["total_spikes"] = sum(v for k, v in layer_spike_sums.items() if k != "total_spikes")
    return logits, layer_spike_sums, layer_ntr_near, layer_ntr_denom, layer_timestep_spikes


def run():
    args = parse_args()
    args.dataset = str(args.dataset).upper()
    if args.spike_form in ("eq8", "eq9") and args.arch.upper() != "VGG5":
        raise ValueError("--spike_form eq8/eq9 is currently supported for VGG5 only.")
    if args.dataset == "NMNIST" and args.spike_form in ("eq8", "eq9"):
        raise ValueError("N-MNIST VGG5 uses the hybrid SNN path; use --spike_form eq7.")
    temporal_objectives = (
        "tw_early",
        "temporal_compression",
        "temporal_compression_norm",
        "layer_balanced_temporal_compression",
    )
    if args.objective in temporal_objectives and args.spike_form != "eq7":
        print("Note: --spike_form is ignored for temporal compression objectives.")
    collect_timestep = args.save_timestep_spikes or args.objective in temporal_objectives
    if torch.cuda.is_available():
        # hybrid-snn model code allocates runtime tensors with torch.zeros(...)
        torch.set_default_dtype(torch.float32)
        if hasattr(torch, "set_default_device"):
            torch.set_default_device("cuda")
        else:
            # PyTorch < 2.0 (common Colab pin): set_default_device does not exist
            torch.set_default_tensor_type("torch.cuda.FloatTensor")
    _hybrid_ckpt = model_loader.hybrid_snn_ckpt_path(args.arch, dataset=args.dataset)
    if not os.path.isfile(_hybrid_ckpt):
        print(
            "Warning: default hybrid checkpoint not found for arch={}: {}".format(
                args.arch, _hybrid_ckpt
            )
        )
    else:
        print("Default hybrid SNN checkpoint: {}".format(_hybrid_ckpt))
    if args.preset != "default":
        print("Attack preset '{}': epsilon={} eps_iter={} pgd_steps={}".format(
            args.preset, args.epsilon, args.eps_iter, args.pgd_steps))

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dataset not in ("CIFAR10", "CIFAR100", "NMNIST"):
        raise ValueError("--dataset must be CIFAR10, CIFAR100, or NMNIST, got {}".format(args.dataset))

    default_paths, source_override_map, target_override_map = build_model_paths(
        args.type, args.source_ckpt, args.target_ckpt, architecture=args.arch, dataset=args.dataset
    )
    snn_thresholds = [[20.76, 2.69, 2.33, 0.28, 1.14], [20.86, 2.74, 2.21, 0.38, 0.99]]
    threshold_id = 0 if args.type == "wb" else 1

    source_ckpt = resolve_ckpt(default_paths, source_override_map, args.source, args.type)
    target_ckpt = resolve_ckpt(default_paths, target_override_map, args.target, "wb")

    nmnist_model_dataset = str(args.nmnist_model_dataset).upper()
    if args.dataset == "NMNIST" and nmnist_model_dataset == "AUTO":
        nmnist_model_dataset = checkpoint_model_dataset(source_ckpt, fallback="NMNIST")
    if args.dataset == "NMNIST":
        print("NMNIST frame model_dataset: {}".format(nmnist_model_dataset))

    if args.dataset == "NMNIST" and nmnist_model_dataset == "MNIST":
        def_mean, def_std = [0.0], [1.0]
    elif args.dataset == "NMNIST" and nmnist_model_dataset == "CIFAR10":
        def_mean, def_std = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    else:
        def_mean, def_std = normalization_defaults(args.dataset)
    if not str(args.mean).strip():
        args.mean = ",".join(str(x) for x in def_mean)
    if not str(args.std).strip():
        args.std = ",".join(str(x) for x in def_std)
    mean = [float(a) for a in args.mean.split(",") if str(a).strip()]
    std = [float(a) for a in args.std.split(",") if str(a).strip()]
    print("{} normalization mean={} std={}".format(args.dataset, mean, std))

    if args.dataset == "NMNIST":
        data_root = resolve_nmnist_root(args.data_root)
        testset = NMNISTDataset(root=data_root, train=False, model_dataset=nmnist_model_dataset)
        print("{} root: {}".format(args.dataset, data_root))
    else:
        if datasets is None or transforms is None:
            raise ImportError("torchvision is required for CIFAR10/CIFAR100 datasets.")
        data_root, cifar_download = resolve_cifar_root(args.data_root, dataset=args.dataset)
        transform_test = transforms.Compose([transforms.ToTensor()])
        if args.dataset == "CIFAR100":
            testset = datasets.CIFAR100(
                root=data_root, train=False, download=cifar_download, transform=transform_test
            )
        else:
            testset = datasets.CIFAR10(
                root=data_root, train=False, download=cifar_download, transform=transform_test
            )
        print("{} root: {} (download={})".format(args.dataset, data_root, cifar_download))
    if len(mean) != testset[0][0].shape[0] or len(std) != testset[0][0].shape[0]:
        raise ValueError(
            "Normalization length mismatch for {}: input has {} channels, mean={}, std={}".format(
                args.dataset, testset[0][0].shape[0], mean, std
            )
        )
    testloader = DataLoader(testset, batch_size=args.batch_size, shuffle=False, drop_last=True)
    for label, path in (("source_ckpt", source_ckpt), ("target_ckpt", target_ckpt)):
        if not path or not str(path).strip():
            raise FileNotFoundError(
                "{} is empty. Set CKPT in Colab (e.g. snn_vgg11_cifar100_100.pth) "
                "or omit --source_ckpt to use the default hybrid path.".format(label)
            )
        if not os.path.isfile(path):
            raise FileNotFoundError("{} does not exist: {}".format(label, os.path.abspath(path)))

    model_source = model_loader.load(
        args.source,
        args.batch_size,
        source_ckpt,
        snn_thresholds[threshold_id][0:],
        architecture=args.arch,
        dataset=args.dataset,
    )
    model_target = model_loader.load(
        args.target,
        args.batch_size,
        target_ckpt,
        snn_thresholds[0][0:],
        architecture=args.arch,
        dataset=args.dataset,
    )

    # Static CIFAR encoding / timestep log (control experiment documentation)
    _mod = model_target.module
    print("----- static SNN temporal encoding (from code) -----")
    print("arch={} type={} timesteps={}".format(
        args.arch, getattr(_mod, "type", None), getattr(_mod, "timesteps", None)
    ))
    print(
        "input_layer={} (SpikeAttack analysis uses IdentityInput during spike "
        "objectives => same static image repeated each timestep; Poisson OFF)".format(
            type(getattr(_mod, "input_layer", None)).__name__
        )
    )
    print(
        "VGG_SNN_STDB.forward loops t in range(timesteps) and calls "
        "input_layer(x) each step with the SAME x (no rate/Poisson when Identity)."
    )
    if args.objective == "tw_early":
        Tdbg = int(getattr(_mod, "timesteps", 0))
        g = float(args.tw_gamma)
        ws = [tco_weight(t, Tdbg, gamma=g) for t in range(min(Tdbg, 8))]
        print(
            "tw_early gamma={} first_weights(t=0..{})={}".format(
                g, len(ws) - 1, [round(w, 6) for w in ws]
            )
        )
        if Tdbg > 0:
            print(
                "tw_early last_weight(t={})={:.6g}".format(
                    Tdbg - 1, tco_weight(Tdbg - 1, Tdbg, gamma=g)
                )
            )
    print("----------------------------------------------------")

    clip_min, clip_max = 0.0, 1.0
    if args.attack == "fgsm":
        attack_model = FastGradientSign(
            args.epsilon * 1.0 / 255.0,
            clip_min,
            clip_max,
            args.targeted,
            objective=args.objective,
            spike_form=args.spike_form,
            cost_lambda=args.cost_lambda,
            cost_type=args.cost_type,
            tw_gamma=args.tw_gamma,
        )
    elif args.attack == "pgd":
        attack_model = ProjectedGradientDescent(
            args.pgd_steps,
            args.epsilon * 1.0 / 255.0,
            args.eps_iter * 1.0 / 255.0,
            clip_min,
            clip_max,
            args.targeted,
            args.rand_init,
            args.seed,
            objective=args.objective,
            spike_form=args.spike_form,
            cost_lambda=args.cost_lambda,
            cost_type=args.cost_type,
            tw_gamma=args.tw_gamma,
        )
    elif args.attack == "sparse":
        sparse_steps = args.sparse_steps if args.sparse_steps > 0 else args.pgd_steps
        top_k = args.top_k if args.top_k > 0 else None
        attack_model = SparseGradientAttack(
            sparse_steps,
            args.epsilon * 1.0 / 255.0,
            args.eps_iter * 1.0 / 255.0,
            clip_min,
            clip_max,
            args.targeted,
            sparsity_ratio=args.sparsity_ratio,
            top_k=top_k,
            objective=args.objective,
            spike_form=args.spike_form,
            cost_lambda=args.cost_lambda,
            cost_type=args.cost_type,
            seed=args.seed,
            tw_gamma=args.tw_gamma,
        )
    else:
        raise ValueError("attack must be fgsm, pgd, or sparse")

    loss_func = nn.CrossEntropyLoss().to(device)
    clean_correct = 0.0
    adv_correct = 0.0
    sample_count = 0
    processed_batches = 0
    sparse_modified_sum = 0.0
    sparse_elems_sum = 0.0
    sparse_batches = 0

    layer_sums_clean = {}
    layer_sums_adv = {}
    mem_sums_clean = {}
    mem_sums_adv = {}
    layer_pd_linf_sums = {}
    layer_pd_l2_sums = {}
    layer_pd_l1_sums = {}
    ntr_near_clean = {}
    ntr_denom_clean = {}
    ntr_near_adv = {}
    ntr_denom_adv = {}
    timestep_spikes_clean = {}
    timestep_spikes_adv = {}
    layer_shape_map = {}
    pd_linf_sum = 0.0
    pd_l2_sum = 0.0
    pd_l1_sum = 0.0

    for batch_id, (images, labels) in enumerate(testloader):
        if args.num_batches > 0 and batch_id >= args.num_batches:
            break

        images = images.to(device)
        labels = labels.to(device)
        x_norm = normalization_function(images, mean, std)

        def _maybe_pair_seed():
            if getattr(args, "paired_eval_seed", -1) is not None and int(args.paired_eval_seed) >= 0:
                s = int(args.paired_eval_seed)
                torch.manual_seed(s)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(s)

        model_target.eval()
        if model_target.module.type == "SNN":
            model_target.module.ntr_alpha = args.ntr_alpha
        _maybe_pair_seed()
        with torch.no_grad():
            if model_target.module.type == "SNN":
                if hasattr(model_target.module, "leak_mem"):
                    clean_output, clean_layer_metrics, clean_ntr_near, clean_ntr_denom, clean_ts_spikes = (
                        forward_with_vgg_spike_tracking(
                            model_target, x_norm, ntr_alpha=args.ntr_alpha, collect_timestep=collect_timestep
                        )
                    )
                    clean_output = clean_output / model_target.module.timesteps
                else:
                    clean_output, clean_layer_metrics, clean_ntr_near, clean_ntr_denom, clean_ts_spikes = (
                        forward_with_total_spike_tracking(
                            model_target, x_norm, ntr_alpha=args.ntr_alpha, collect_timestep=collect_timestep
                        )
                    )
                clean_mem_metrics = get_membrane_metrics(model_target)
                clean_mem_tensors = get_membrane_tensors(model_target)
            else:
                clean_output = model_target(x_norm)
                clean_layer_metrics = {}
                clean_mem_metrics = {}
                clean_mem_tensors = {}
                clean_ntr_near, clean_ntr_denom = {}, {}
                clean_ts_spikes = {}

        clean_correct += Accuracy(clean_output, labels).item()

        images_adv = attack_model.generate(images, labels, model_source, loss_func, mean, std)
        if args.attack == "sparse" and getattr(attack_model, "last_stats", None):
            st = attack_model.last_stats
            sparse_modified_sum += float(st.get("modified_elements_mean", 0.0)) * images.size(0)
            sparse_elems_sum += float(st.get("elements_per_sample", images[0].numel())) * images.size(0)
            sparse_batches += 1
        x_adv_norm = normalization_function(images_adv, mean, std)
        delta = (images_adv - images).detach().reshape(images.size(0), -1)
        pd_linf_sum += float(delta.abs().max(dim=1)[0].sum().item())
        pd_l2_sum += float(torch.norm(delta, p=2, dim=1).sum().item())
        pd_l1_sum += float(torch.norm(delta, p=1, dim=1).sum().item())

        _maybe_pair_seed()
        with torch.no_grad():
            if model_target.module.type == "SNN":
                if hasattr(model_target.module, "leak_mem"):
                    adv_output, adv_layer_metrics, adv_ntr_near, adv_ntr_denom, adv_ts_spikes = (
                        forward_with_vgg_spike_tracking(
                            model_target, x_adv_norm, ntr_alpha=args.ntr_alpha, collect_timestep=collect_timestep
                        )
                    )
                    adv_output = adv_output / model_target.module.timesteps
                else:
                    adv_output, adv_layer_metrics, adv_ntr_near, adv_ntr_denom, adv_ts_spikes = (
                        forward_with_total_spike_tracking(
                            model_target, x_adv_norm, ntr_alpha=args.ntr_alpha, collect_timestep=collect_timestep
                        )
                    )
                adv_mem_metrics = get_membrane_metrics(model_target)
                adv_mem_tensors = get_membrane_tensors(model_target)
            else:
                adv_output = model_target(x_adv_norm)
                adv_layer_metrics = {}
                adv_mem_metrics = {}
                adv_mem_tensors = {}
                adv_ntr_near, adv_ntr_denom = {}, {}
                adv_ts_spikes = {}

        adv_correct += Accuracy(adv_output, labels).item()
        sample_count += labels.size(0)

        for k, v in clean_layer_metrics.items():
            layer_sums_clean[k] = layer_sums_clean.get(k, 0.0) + float(v)
        for k, v in adv_layer_metrics.items():
            layer_sums_adv[k] = layer_sums_adv.get(k, 0.0) + float(v)
        for k, v in clean_mem_metrics.items():
            mem_sums_clean[k] = mem_sums_clean.get(k, 0.0) + float(v)
        for k, v in adv_mem_metrics.items():
            mem_sums_adv[k] = mem_sums_adv.get(k, 0.0) + float(v)
        for k, v in clean_ntr_near.items():
            ntr_near_clean[k] = ntr_near_clean.get(k, 0.0) + float(v)
        for k, v in clean_ntr_denom.items():
            ntr_denom_clean[k] = ntr_denom_clean.get(k, 0.0) + float(v)
        for k, v in adv_ntr_near.items():
            ntr_near_adv[k] = ntr_near_adv.get(k, 0.0) + float(v)
        for k, v in adv_ntr_denom.items():
            ntr_denom_adv[k] = ntr_denom_adv.get(k, 0.0) + float(v)
        if collect_timestep:
            merge_timestep_spikes(timestep_spikes_clean, clean_ts_spikes)
            merge_timestep_spikes(timestep_spikes_adv, adv_ts_spikes)
        _record_layer_shapes(layer_shape_map, clean_mem_tensors)
        _record_layer_shapes(layer_shape_map, adv_mem_tensors)
        layer_pd = get_layerwise_pd(clean_mem_tensors, adv_mem_tensors)
        for layer, vals in layer_pd.items():
            layer_pd_linf_sums[layer] = layer_pd_linf_sums.get(layer, 0.0) + vals["linf"]
            layer_pd_l2_sums[layer] = layer_pd_l2_sums.get(layer, 0.0) + vals["l2"]
            layer_pd_l1_sums[layer] = layer_pd_l1_sums.get(layer, 0.0) + vals["l1"]
        processed_batches += 1

        if batch_id % 5 == 0:
            print("Processed batch {}".format(batch_id))

    clean_acc = (clean_correct * 100.0 / sample_count) if sample_count > 0 else 0.0
    adv_acc = (adv_correct * 100.0 / sample_count) if sample_count > 0 else 0.0
    adv_loss = clean_acc - adv_acc

    def _layer_ntr(near_map, denom_map, layer):
        denom = denom_map.get(layer, 0.0)
        if denom <= 0:
            return 0.0
        return near_map.get(layer, 0.0) / denom

    print("==============================================================")
    print("dataset:{} arch:{} attack:{} objective:{} spike_form:{} cost_lambda:{} cost_type:{} source:{} target:{} ntr_alpha:{}".format(
        args.dataset,
        args.arch,
        args.attack,
        args.objective,
        args.spike_form,
        args.cost_lambda,
        args.cost_type,
        args.source,
        args.target,
        args.ntr_alpha,
    ))
    print("clean_acc:{:.3f} adv_acc:{:.3f} adv_loss:{:.3f}".format(clean_acc, adv_acc, adv_loss))
    if sample_count > 0:
        print(
            "PD(mean per sample): Linf={:.6f}, L2={:.6f}, L1={:.6f}".format(
                pd_linf_sum / sample_count, pd_l2_sum / sample_count, pd_l1_sum / sample_count
            )
        )

    total_c = sum(v for k, v in layer_sums_clean.items() if k != "total_spikes")
    total_a = sum(v for k, v in layer_sums_adv.items() if k != "total_spikes")
    print(
        "TOTAL spikes (sum over layers, same units as per-layer CSV): clean={:.1f} adv={:.1f} delta={:.1f} ({:.4f}%)".format(
            total_c,
            total_a,
            total_a - total_c,
            (total_a - total_c) * 100.0 / total_c if total_c else 0.0,
        )
    )
    spike_inc_pct = (total_a - total_c) * 100.0 / total_c if total_c else 0.0
    if getattr(args, "metrics_csv", ""):
        import csv as _csv

        metrics_path = args.metrics_csv
        os.makedirs(os.path.dirname(os.path.abspath(metrics_path)) or ".", exist_ok=True)
        row = {
            "objective": args.objective,
            "tw_gamma": float(getattr(args, "tw_gamma", 1.0)),
            "arch": args.arch,
            "dataset": args.dataset,
            "attack": args.attack,
            "epsilon": args.epsilon,
            "eps_iter": args.eps_iter,
            "pgd_steps": args.pgd_steps,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "num_batches": args.num_batches,
            "timesteps": int(getattr(model_target.module, "timesteps", 0)),
            "clean_accuracy": clean_acc,
            "adv_accuracy": adv_acc,
            "accuracy_drop": clean_acc - adv_acc,
            "clean_total_spikes": total_c,
            "adv_total_spikes": total_a,
            "spike_delta": total_a - total_c,
            "spike_increase_percent": spike_inc_pct,
            "perturbation_linf_mean": (pd_linf_sum / sample_count) if sample_count else 0.0,
            "perturbation_l2_mean": (pd_l2_sum / sample_count) if sample_count else 0.0,
            "perturbation_l1_mean": (pd_l1_sum / sample_count) if sample_count else 0.0,
            "sample_count": sample_count,
        }
        with open(metrics_path, "w", newline="", encoding="utf-8") as mf:
            w = _csv.DictWriter(mf, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerow(row)
        print("Saved metrics CSV to: {}".format(metrics_path))
    if args.attack == "sparse":
        mod_mean = (sparse_modified_sum / sample_count) if sample_count else 0.0
        elems_mean = (sparse_elems_sum / sample_count) if sample_count else 0.0
        pert_ratio = (100.0 * mod_mean / elems_mean) if elems_mean else 0.0
        spike_inc = ((total_a - total_c) * 100.0 / total_c) if total_c else 0.0
        print("---------- Sparse Attack Summary ----------")
        print("Clean Accuracy: {:.4f}".format(clean_acc / 100.0))
        print("Adversarial Accuracy: {:.4f}".format(adv_acc / 100.0))
        print("Accuracy Drop: {:.4f}".format((clean_acc - adv_acc) / 100.0))
        print("Clean Total Spikes: {:.1f}".format(total_c))
        print("Adversarial Total Spikes: {:.1f}".format(total_a))
        print("Spike Increase (%): {:.4f}".format(spike_inc))
        print("Modified Input Elements: {:.1f}".format(mod_mean))
        print("Perturbation Ratio (%): {:.4f}".format(pert_ratio))
        print("-------------------------------------------")
    total_ntr_near_c = sum(ntr_near_clean.values())
    total_ntr_denom_c = sum(ntr_denom_clean.values())
    total_ntr_near_a = sum(ntr_near_adv.values())
    total_ntr_denom_a = sum(ntr_denom_adv.values())
    total_ntr_c = (total_ntr_near_c / total_ntr_denom_c) if total_ntr_denom_c else 0.0
    total_ntr_a = (total_ntr_near_a / total_ntr_denom_a) if total_ntr_denom_a else 0.0
    print(
        "TOTAL NTR (pooled over all spiking states): clean={:.6f} adv={:.6f} delta={:.6f} ({:.4f}%)".format(
            total_ntr_c,
            total_ntr_a,
            total_ntr_a - total_ntr_c,
            ((total_ntr_a - total_ntr_c) * 100.0 / total_ntr_c) if total_ntr_c else 0.0,
        )
    )

    layers = sorted(
        set(
            list(layer_sums_clean.keys())
            + list(layer_sums_adv.keys())
            + list(ntr_near_clean.keys())
            + list(ntr_near_adv.keys())
        )
    )
    lines = [
        "layer,clean_total_spikes,adv_total_spikes,delta,delta_ratio_percent,"
        "layer_cost,clean_cost_weighted_spike,adv_cost_weighted_spike,delta_cost_weighted_spike,"
        "clean_tasa,adv_tasa,clean_mem_abs_mean,adv_mem_abs_mean,mem_change_rate_percent,"
        "clean_ntr,adv_ntr,ntr_delta,ntr_increase_rate_percent,"
        "neurons_per_sample,timesteps,max_spikes_per_sample,max_spikes_run,"
        "clean_spike_util_percent,adv_spike_util_percent,"
        "layer_pd_linf,layer_pd_l2,layer_pd_l1",
    ]
    t_steps = float(getattr(model_target.module, "timesteps", 1))
    print(
        "Spike capacity: max spikes per sample = neurons * timesteps; "
        "max_spikes_run = max_per_sample * num_samples ({}).".format(int(sample_count))
    )

    layer_costs = build_layer_cost_map(model_target.module, layer_shape_map, cost_type=args.cost_type)
    total_cost_clean = 0.0
    total_cost_adv = 0.0

    for layer in layers:
        clean_v = layer_sums_clean.get(layer, 0.0)
        adv_v = layer_sums_adv.get(layer, 0.0)
        delta = adv_v - clean_v
        ratio = (delta * 100.0 / clean_v) if clean_v != 0 else 0.0
        layer_cost = float(layer_costs.get(layer, 0.0))
        clean_cost_weighted = clean_v * layer_cost
        adv_cost_weighted = adv_v * layer_cost
        delta_cost_weighted = adv_cost_weighted - clean_cost_weighted
        total_cost_clean += clean_cost_weighted
        total_cost_adv += adv_cost_weighted
        clean_tasa = clean_v / (sample_count * t_steps) if sample_count > 0 else 0.0
        adv_tasa = adv_v / (sample_count * t_steps) if sample_count > 0 else 0.0
        clean_mem = (mem_sums_clean.get(layer, 0.0) / processed_batches) if processed_batches > 0 else 0.0
        adv_mem = (mem_sums_adv.get(layer, 0.0) / processed_batches) if processed_batches > 0 else 0.0
        mem_rate = ((adv_mem - clean_mem) * 100.0 / abs(clean_mem)) if clean_mem != 0 else 0.0
        layer_pd_linf = (layer_pd_linf_sums.get(layer, 0.0) / processed_batches) if processed_batches > 0 else 0.0
        layer_pd_l2 = (layer_pd_l2_sums.get(layer, 0.0) / processed_batches) if processed_batches > 0 else 0.0
        layer_pd_l1 = (layer_pd_l1_sums.get(layer, 0.0) / processed_batches) if processed_batches > 0 else 0.0
        clean_ntr = _layer_ntr(ntr_near_clean, ntr_denom_clean, layer)
        adv_ntr = _layer_ntr(ntr_near_adv, ntr_denom_adv, layer)
        ntr_delta = adv_ntr - clean_ntr
        ntr_rate = (ntr_delta * 100.0 / clean_ntr) if clean_ntr != 0 else 0.0
        denom_ref = ntr_denom_clean if ntr_denom_clean.get(layer, 0) > 0 else ntr_denom_adv
        neurons, max_per_sample, max_run = layer_spike_capacity_stats(
            denom_ref, sample_count, t_steps, layer
        )
        clean_util = (clean_v * 100.0 / max_run) if max_run > 0 else 0.0
        adv_util = (adv_v * 100.0 / max_run) if max_run > 0 else 0.0
        lines.append(
            "{},{:.6f},{:.6f},{:.6f},{:.6f},{:.0f},{:.6f},{:.6f},{:.6f},"
            "{:.8f},{:.8f},{:.8f},{:.8f},{:.6f},"
            "{:.8f},{:.8f},{:.8f},{:.6f},{:.0f},{:.0f},{:.0f},{:.0f},{:.6f},{:.6f},"
            "{:.8f},{:.8f},{:.8f}".format(
                layer,
                clean_v,
                adv_v,
                delta,
                ratio,
                layer_cost,
                clean_cost_weighted,
                adv_cost_weighted,
                delta_cost_weighted,
                clean_tasa,
                adv_tasa,
                clean_mem,
                adv_mem,
                mem_rate,
                clean_ntr,
                adv_ntr,
                ntr_delta,
                ntr_rate,
                neurons,
                t_steps,
                max_per_sample,
                max_run,
                clean_util,
                adv_util,
                layer_pd_linf,
                layer_pd_l2,
                layer_pd_l1,
            )
        )
        cap_msg = ""
        if max_run > 0:
            cap_msg = (
                " | max/sample:{:.0f} (N={:.0f}*T={:.0f}) util c/a:{:.3f}%/{:.3f}%".format(
                    max_per_sample, neurons, t_steps, clean_util, adv_util
                )
            )
        print(
            "{} | clean:{:.2f} adv:{:.2f} delta:{:.2f} ({:.3f}%) | TASA c/a:{:.6f}/{:.6f} | "
            "Cost({}):{:.0f} costWeighted c/a:{:.3e}/{:.3e} | "
            "Mem(abs) c/a:{:.6f}/{:.6f} rate:{:.3f}% | NTR c/a:{:.6f}/{:.6f} ({:.3f}%){} | "
            "layerPD(Linf/L2/L1):{:.6f}/{:.6f}/{:.6f}".format(
                layer,
                clean_v,
                adv_v,
                delta,
                ratio,
                clean_tasa,
                adv_tasa,
                args.cost_type,
                layer_cost,
                clean_cost_weighted,
                adv_cost_weighted,
                clean_mem,
                adv_mem,
                mem_rate,
                clean_ntr,
                adv_ntr,
                ntr_rate,
                cap_msg,
                layer_pd_linf,
                layer_pd_l2,
                layer_pd_l1,
            )
        )

    total_cost_delta = total_cost_adv - total_cost_clean
    total_cost_delta_pct = (
        total_cost_delta * 100.0 / total_cost_clean if total_cost_clean != 0 else 0.0
    )
    print("==============================================================")
    print(
        "TOTAL Cost-weighted Spike (cost_type={}): clean={:.6e} adv={:.6e} delta={:.6e} ({:.4f}%)".format(
            args.cost_type,
            total_cost_clean,
            total_cost_adv,
            total_cost_delta,
            total_cost_delta_pct,
        )
    )

    with open(args.out_csv, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("Saved layer-wise report to: {}".format(args.out_csv))

    t_steps_int = int(getattr(model_target.module, "timesteps", 100))

    if collect_timestep and timestep_spikes_clean and timestep_spikes_adv:
        clean_tm = temporal_metrics(timestep_spikes_clean, t_steps_int)
        adv_tm = temporal_metrics(timestep_spikes_adv, t_steps_int)
        clean_lb_tm = layer_balanced_temporal_metrics(timestep_spikes_clean, t_steps_int)
        adv_lb_tm = layer_balanced_temporal_metrics(timestep_spikes_adv, t_steps_int)
        print("==============================================================")
        print("Temporal metrics (aggregated over all layers, t=1..T 1-indexed)")
        print(
            "CLEAN | Total Spikes: {:.1f} | Weighted (TCO): {:.1f} | "
            "Normalized TCO: {:.6f} | Peak timestep: {} | SCM: {:.3f}".format(
                clean_tm["total_spikes"],
                clean_tm["weighted_spikes"],
                clean_tm["normalized_tco"],
                clean_tm["peak_timestep"],
                clean_tm["scm"],
            )
        )
        print(
            "ADV   | Total Spikes: {:.1f} | Weighted (TCO): {:.1f} | "
            "Normalized TCO: {:.6f} | Peak timestep: {} | SCM: {:.3f}".format(
                adv_tm["total_spikes"],
                adv_tm["weighted_spikes"],
                adv_tm["normalized_tco"],
                adv_tm["peak_timestep"],
                adv_tm["scm"],
            )
        )
        print(
            "DELTA | Total: {:.1f} | Weighted: {:.1f} | Normalized TCO: {:.6f} | "
            "Peak: {} | SCM: {:.3f}".format(
                adv_tm["total_spikes"] - clean_tm["total_spikes"],
                adv_tm["weighted_spikes"] - clean_tm["weighted_spikes"],
                adv_tm["normalized_tco"] - clean_tm["normalized_tco"],
                adv_tm["peak_timestep"] - clean_tm["peak_timestep"],
                adv_tm["scm"] - clean_tm["scm"],
            )
        )
        print(
            "Layer-balanced | layers:{} | Normalized TCO: {:.6f} -> {:.6f} "
            "(delta {:.6f}) | SCM: {:.3f} -> {:.3f} (delta {:.3f})".format(
                adv_lb_tm["layer_count"],
                clean_lb_tm["normalized_tco"],
                adv_lb_tm["normalized_tco"],
                adv_lb_tm["normalized_tco"] - clean_lb_tm["normalized_tco"],
                clean_lb_tm["scm"],
                adv_lb_tm["scm"],
                adv_lb_tm["scm"] - clean_lb_tm["scm"],
            )
        )
        ts_layers = sorted(
            set(list(timestep_spikes_clean.keys()) + list(timestep_spikes_adv.keys()))
        )
        print("Per-layer peak timestep (clean -> adv):")
        for layer in ts_layers:
            c_layer = layer_temporal_metrics(timestep_spikes_clean, layer, t_steps_int)
            a_layer = layer_temporal_metrics(timestep_spikes_adv, layer, t_steps_int)
            if c_layer["total_spikes"] > 0 or a_layer["total_spikes"] > 0:
                print(
                    "  {} | peak {} -> {} | SCM {:.2f} -> {:.2f}".format(
                        layer,
                        c_layer["peak_timestep"],
                        a_layer["peak_timestep"],
                        c_layer["scm"],
                        a_layer["scm"],
                    )
                )

    if args.save_timestep_spikes or collect_timestep:
        ts_path = args.timestep_out_csv.strip()
        if not ts_path:
            root, ext = os.path.splitext(args.out_csv)
            ts_path = root + "_timestep" + (ext if ext else ".csv")
        ts_layers = sorted(set(list(timestep_spikes_clean.keys()) + list(timestep_spikes_adv.keys())))
        all_t = set()
        for d in (timestep_spikes_clean, timestep_spikes_adv):
            for _, by_t in d.items():
                all_t.update(by_t.keys())
        ts_lines = [
            "timestep,layer,clean_spikes,adv_spikes,delta,delta_ratio_percent,weighted_adv_spikes"
        ]
        for t_idx in sorted(all_t):
            w_t = tco_weight(t_idx, t_steps_int)
            for layer in ts_layers:
                c = float(timestep_spikes_clean.get(layer, {}).get(t_idx, 0.0))
                a = float(timestep_spikes_adv.get(layer, {}).get(t_idx, 0.0))
                d = a - c
                r = (d * 100.0 / c) if c != 0 else 0.0
                w_adv = w_t * a
                ts_lines.append(
                    "{},{},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f}".format(
                        t_idx + 1, layer, c, a, d, r, w_adv
                    )
                )
        with open(ts_path, "w") as f:
            f.write("\n".join(ts_lines) + "\n")
        print("Saved timestep-by-layer spikes to: {}".format(ts_path))


if __name__ == "__main__":
    run()
