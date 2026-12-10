import os
import sys
import torch
import torch.nn as nn
import nn_models as vgg
from nn_models_ext import ANN_VGG_EXT, SNN_VGG_EXT, ANN_RESNET20, SNN_RESNET20_EXT

# Bump when hybrid checkpoint meta handling changes (verify Colab picked up this file).
MODEL_LOADER_REVISION = "2026-05-05-spikeattack-normalized"

_HYBRID_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "hybrid-snn-conversion")
)
_HYBRID_SNN_DIR = os.path.join(_HYBRID_ROOT, "trained_models", "snn")
# Filenames under hybrid-snn-conversion/trained_models/snn/
_HYBRID_SNN_CKPT_BY_ARCH = {
    ("CIFAR10", "VGG5"): "snn_vgg5_cifar10_100.pth",
    ("CIFAR10", "VGG11"): "snn_vgg11_cifar10_100.pth",
    ("CIFAR10", "VGG16"): "snn_vgg16_cifar10_t100.pth",
    ("CIFAR100", "VGG11"): "snn_vgg11_cifar100_100.pth",
    ("CIFAR100", "RESNET20"): "snn_resnet20_cifar100_100.pth",
    ("NMNIST", "VGG5"): "snn_vgg5_nmnist_100.pth",
    ("NMNIST", "VGG11"): "snn_vgg11_nmnist_100.pth",
}


def _hybrid_vgg_dataset(architecture, dataset):
    """
    VGG11 CIFAR-100 checkpoints in trained_models/snn use the CIFAR-10 spatial head
    (512*2*2 -> 4096) with 100 output classes, not the 8192->1024 CIFAR100-only head.
    """
    arch = str(architecture).upper()
    ds = str(dataset).upper()
    if arch == "VGG11" and ds == "CIFAR100":
        return "CIFAR10"
    return ds


def _checkpoint_model_dataset(stored, fallback):
    if isinstance(stored, dict) and stored.get("model_dataset"):
        return str(stored.get("model_dataset")).upper()
    return str(fallback).upper()


def hybrid_snn_ckpt_path(architecture="VGG5", dataset="CIFAR10"):
    """Default hybrid SNN checkpoint path for the given --arch and --dataset."""
    arch = str(architecture).upper()
    ds = str(dataset).upper()
    fname = _HYBRID_SNN_CKPT_BY_ARCH.get((ds, arch))
    if fname is None:
        if arch.startswith("VGG"):
            tag = ds.lower()
            fname = "snn_{}_{}_100.pth".format(arch.lower(), tag)
        else:
            raise ValueError(
                "No default hybrid SNN checkpoint for {} on {}. "
                "Pass --source_ckpt / --target_ckpt explicitly.".format(architecture, dataset)
            )
    return os.path.normpath(os.path.join(_HYBRID_SNN_DIR, fname))


if _HYBRID_ROOT not in sys.path:
    sys.path.append(_HYBRID_ROOT)
from self_models.vgg import VGG as HYBRID_ANN_VGG
from self_models.vgg_spiking import VGG_SNN_STDB as HYBRID_SNN_VGG
from self_models.resnet import ResNet20 as HYBRID_ANN_RESNET20
from self_models.resnet_spiking import RESNET_SNN_STDB as HYBRID_SNN_RESNET20


def _load_with_match_report(net, state_dict, architecture):
    cur_dict = net.state_dict()
    matched = 0
    for key in state_dict.keys():
        if key in cur_dict and state_dict[key].shape == cur_dict[key].shape:
            cur_dict[key] = nn.Parameter(state_dict[key].data.clone())
            matched += 1
    total = len(cur_dict)
    ratio = float(matched) / float(total) if total else 0.0
    print("[model_loader] weight match: {}/{} ({:.2f}%) for {}".format(matched, total, ratio * 100.0, architecture))
    if ratio < 0.90:
        raise RuntimeError(
            "Checkpoint/model mismatch for {} (match {:.2f}%). "
            "Use a checkpoint trained with the same architecture implementation.".format(architecture, ratio * 100.0)
        )
    net.load_state_dict(cur_dict)


def _move_runtime_tensors_to_model_device(mod):
    dev = next(mod.parameters()).device
    if hasattr(mod, "threshold"):
        for k, v in list(mod.threshold.items()):
            if isinstance(v, torch.Tensor):
                mod.threshold[k] = v.to(dev)
            else:
                mod.threshold[k] = torch.tensor(float(v), device=dev)
    if hasattr(mod, "leak") and isinstance(mod.leak, torch.Tensor):
        mod.leak = mod.leak.to(dev)


def _torch_load_checkpoint(path):
    """Full pickle (state_dict + thresholds + meta). PyTorch 2.0+ may need weights_only=False."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _to_python_float(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return float(x.detach().cpu().item())
    try:
        import numpy as np

        if isinstance(x, np.generic):
            return float(x)
    except ImportError:
        pass
    return float(x)


def _to_python_int(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return int(x.detach().cpu().item())
    try:
        import numpy as np

        if isinstance(x, np.generic):
            return int(x)
    except ImportError:
        pass
    return int(x)


def _thresholds_to_float_list(values):
    """hybrid snn.py checkpoint: list, tuple, 1d tensor, or numpy array of length N."""
    if values is None:
        return None
    if isinstance(values, torch.Tensor):
        flat = values.detach().cpu().reshape(-1)
        return [float(flat[i].item()) for i in range(flat.numel())]
    try:
        import numpy as np

        if isinstance(values, np.ndarray):
            return [float(x) for x in values.reshape(-1).tolist()]
    except ImportError:
        pass
    if isinstance(values, (list, tuple)):
        out = []
        for v in values:
            if isinstance(v, torch.Tensor):
                out.append(float(v.detach().cpu().item()))
            else:
                try:
                    import numpy as np

                    if isinstance(v, np.generic):
                        out.append(float(v))
                        continue
                except ImportError:
                    pass
                out.append(float(v))
        return out
    return None


def _apply_checkpoint_thresholds_to_module(mod, values):
    """
    Same logic as nn_models.SNN_VGG.apply_checkpoint_thresholds (kept here so
    Colab/old nn_models.py without that method still loads checkpoints correctly).
    """
    vals = _thresholds_to_float_list(values)
    if vals is None:
        raise ValueError("thresholds could not be converted to a float list")
    need = 0
    for pos in range(len(mod.features)):
        if isinstance(mod.features[pos], nn.Conv2d):
            need += 1
    for pos in range(len(mod.classifier) - 1):
        if isinstance(mod.classifier[pos], nn.Linear):
            need += 1
    if len(vals) != need:
        raise ValueError(
            "checkpoint thresholds length {} != expected {} for this VGG".format(len(vals), need)
        )
    it = iter(vals)
    for pos in range(len(mod.features)):
        if isinstance(mod.features[pos], nn.Conv2d):
            mod.threshold[pos] = round(float(next(it)), 2)
    prev = len(mod.features)
    for pos in range(len(mod.classifier) - 1):
        if isinstance(mod.classifier[pos], nn.Linear):
            mod.threshold[prev + pos] = round(float(next(it)), 2)


def _apply_snn_checkpoint_meta(net, stored, model_name, snn_thresholds):
    """
    Always align timesteps / leak / thresholds with hybrid-snn-conversion/snn.py checkpoints.
    Without this, clean accuracy often collapses to ~10% (random) on CIFAR-10.
    """
    mod = net.module

    if "timesteps" in stored:
        ts = _to_python_int(stored["timesteps"])
        if hasattr(mod, "timesteps"):
            mod.timesteps = ts
    leak = stored.get("leak", stored.get("leak_mem"))
    if leak is not None:
        leak_f = _to_python_float(leak)
        if hasattr(mod, "leak_mem"):
            mod.leak_mem = leak_f
        if hasattr(mod, "leak"):
            mod.leak = torch.tensor(leak_f)

    thresh_raw = stored.get("thresholds")
    thresh_list = _thresholds_to_float_list(thresh_raw) if thresh_raw is not None else None

    if thresh_list is not None and len(thresh_list) > 0:
        try:
            if hasattr(mod, "threshold_update"):
                saved_scaling = _to_python_float(stored.get("scaling_threshold", stored.get("scaling_factor", 1.0)))
                mod.threshold_update(scaling_factor=saved_scaling, thresholds=list(thresh_list[:]))
            elif hasattr(mod, "apply_checkpoint_thresholds"):
                mod.apply_checkpoint_thresholds(thresh_raw)
            else:
                _apply_checkpoint_thresholds_to_module(mod, thresh_raw)
            print(
                "[model_loader] Loaded {} membrane thresholds from checkpoint.".format(len(thresh_list))
            )
        except ValueError as e:
            print(
                "[model_loader] WARNING: checkpoint thresholds invalid ({}). "
                "Fallback to threshold_init.".format(e)
            )
            if hasattr(mod, "threshold_init"):
                sc = 1.0 if model_name == "snnconv" else 0.7
                mod.threshold_init(
                    scaling_threshold=sc,
                    reset_threshold=0,
                    thresholds=list(snn_thresholds[:]),
                    default_threshold=1.0,
                )
            elif hasattr(mod, "threshold_update"):
                mod.threshold_update(scaling_factor=1.0, thresholds=list(snn_thresholds[:]))
    else:
        print(
            "[model_loader] WARNING: checkpoint has no usable 'thresholds'; "
            "using default threshold_init. Clean accuracy will often look random (~10%) "
            "if this does not match training."
        )

    if hasattr(mod, "threshold"):
        th_dbg = {k: (v.item() if isinstance(v, torch.Tensor) else v) for k, v in sorted(mod.threshold.items())}
    else:
        th_dbg = {}
    leak_dbg = getattr(mod, "leak_mem", getattr(mod, "leak", None))
    print("[model_loader] SNN timesteps={} leak={} thresholds(by key)={}".format(mod.timesteps, leak_dbg, th_dbg))


# map between model name and function
models = {
    "ann": vgg.ANN_VGG,
    "snnconv": vgg.SNN_VGG,
    "snnbp": vgg.SNN_VGG,
}


def load(
    model_name,
    batch_size,
    model_file_name="",
    snn_thresholds=[20.76, 2.69, 2.33, 0.28, 1.14],
    architecture="VGG5",
    dataset="CIFAR10",
):
    """
    Loads weights from model_file_name.

    For snnbp/snnconv: if the .pth dict contains 'thresholds', those values replace
    threshold_init (required — defaults in snn_thresholds are only a fallback when the
    file has no threshold list). Also applies 'timesteps' and 'leak' from the file.
    """
    architecture = str(architecture).upper()
    dataset = str(dataset).upper()
    labels = 100 if dataset == "CIFAR100" else 10
    is_resnet = architecture.startswith("RESNET")
    use_hybrid_vgg5 = dataset == "NMNIST"
    model_file = model_file_name
    assert os.path.exists(model_file), model_file + " does not exist."
    stored = _torch_load_checkpoint(model_file)
    state_dict = stored["state_dict"] if isinstance(stored, dict) and "state_dict" in stored else stored

    if dataset == "CIFAR100" and architecture == "VGG5":
        raise ValueError(
            "CIFAR100 does not use spikeAttack VGG5. Use VGG11/RESNET20 or --source_ckpt."
        )
    vgg_dataset = _hybrid_vgg_dataset(architecture, dataset)
    if dataset == "NMNIST" and not is_resnet:
        vgg_dataset = _checkpoint_model_dataset(stored, vgg_dataset)

    if model_name == "ann":
        if is_resnet:
            if architecture != "RESNET20":
                raise ValueError("ann currently supports RESNET20 only, got {}".format(architecture))
            net = HYBRID_ANN_RESNET20(labels=labels, dropout=0.2)
        else:
            ann_arch = architecture if architecture.startswith("VGG") else "VGG5"
            if ann_arch == "VGG5" and not use_hybrid_vgg5:
                net = models[model_name](vgg_name="VGG5", labels=labels)
            else:
                net = HYBRID_ANN_VGG(
                    vgg_name=ann_arch, labels=labels, dataset=vgg_dataset, kernel_size=3, dropout=0.2
                )
        net.type = "ANN"
    elif model_name in ("snnconv", "snnbp"):
        if is_resnet:
            if architecture != "RESNET20":
                raise ValueError("snn currently supports RESNET20 only, got {}".format(architecture))
            net = HYBRID_SNN_RESNET20(
                resnet_name="resnet20",
                activation="Linear",
                labels=labels,
                timesteps=100,
                leak=1.0,
                default_threshold=1.0,
                alpha=0.3,
                beta=0.01,
                dropout=0.2,
                dataset=dataset,
            )
        else:
            snn_arch = architecture if architecture.startswith("VGG") else "VGG5"
            if snn_arch == "VGG5" and not use_hybrid_vgg5:
                net = models[model_name](
                    batch_size=batch_size,
                    vgg_name="VGG5",
                    activation="Linear",
                    labels=labels,
                    timesteps=100,
                    leak_mem=1.0,
                )
            else:
                net = HYBRID_SNN_VGG(
                    vgg_name=snn_arch,
                    activation="Linear",
                    labels=labels,
                    timesteps=100,
                    leak=1.0,
                    default_threshold=1.0,
                    alpha=0.3,
                    beta=0.01,
                    dropout=0.2,
                    kernel_size=3,
                    dataset=vgg_dataset,
                )
        if hasattr(net, "threshold_init"):
            sc = 1.0 if model_name == "snnconv" else 0.7
            net.threshold_init(
                scaling_threshold=sc,
                reset_threshold=0,
                thresholds=list(snn_thresholds[:]),
                default_threshold=1.0,
            )
        elif hasattr(net, "threshold_update"):
            net.threshold_update(scaling_factor=1.0, thresholds=list(snn_thresholds[:]))
        net.type = "SNN"
    else:
        raise ValueError("Unknown model_name '{}'".format(model_name))

    if model_name in ("snnconv", "snnbp"):
        print(
            "[model_loader] revision={} file={}".format(
                MODEL_LOADER_REVISION,
                os.path.abspath(__file__),
            )
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = torch.nn.DataParallel(net.to(device))
    _move_runtime_tensors_to_model_device(net.module)
    _load_with_match_report(net, state_dict, architecture)

    if isinstance(stored, dict) and model_name in ("snnconv", "snnbp"):
        _apply_snn_checkpoint_meta(net, stored, model_name, snn_thresholds)
        _move_runtime_tensors_to_model_device(net.module)

    return net
