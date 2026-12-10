"""
PLIF Temporal SpikeAttack (SpikeMax) on neuromorphic frames.

Datasets:
  CIFAR10DVS (default), DVS128Gesture

Attack modes:
  amplitude   — Phase-1 in-band sparse strengthen (exact-k)
  relocation  — move (mass-ish) or inject into temporal band
  band_dense  — SpikeAttack-style PGD on ALL voxels in the temporal band
                (no L0 top-k; Acc may drop; unlocked-amp main mode)

Does NOT implement: Gumbel selection.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from neuspike_objective import (  # noqa: E402
    SpikeHookTracker,
    find_spiking_modules,
    project_linf_box,
    project_support_only,
)
from temporal_mask import build_temporal_mask, get_temporal_indices  # noqa: E402
from plif_state_score import first_layer_state_score, install_plif_v_pre_cache  # noqa: E402
from dest_selector import extract_selector_features, load_selector  # noqa: E402

_FULL_T_DEST = ("adaptive", "state_aware", "random", "selector")

functional = None


def _resolve_plif_root(plif_root: str) -> str:
    if plif_root:
        root = os.path.abspath(plif_root)
    else:
        root = os.path.abspath(os.path.join(_HERE, "..", "..", "plif-snn"))
    if not os.path.isdir(root) or not os.path.isfile(os.path.join(root, "models.py")):
        raise SystemExit(
            "plif-snn not found at {}. Pass --plif_root /path/to/plif-snn".format(root)
        )
    return root


def _setup_plif_imports(plif_root: str):
    if plif_root not in sys.path:
        sys.path.insert(0, plif_root)
    try:
        from spikingjelly.clock_driven import functional as _functional
    except ImportError as e:
        raise SystemExit(
            "spikingjelly clock_driven API required (e.g. 0.0.0.0.12). {}".format(e)
        )
    try:
        import models  # noqa: F401
    except ImportError as e:
        raise SystemExit("Cannot import plif-snn models from {}. {}".format(plif_root, e))
    return _functional


def parse_args():
    p = argparse.ArgumentParser(
        description="Phase-1 CIFAR10-DVS PLIF Temporal Sparse SpikeAttack (SpikeMax)"
    )
    p.add_argument("--plif_root", default="", help="Path to plif-snn (models.py)")
    p.add_argument(
        "--dataset",
        choices=["CIFAR10DVS", "DVS128Gesture"],
        default="CIFAR10DVS",
        help="Neuromorphic dataset / PLIF net family",
    )
    p.add_argument(
        "--data_root",
        required=True,
        help="Dataset root or parent (CIFAR10DVS / DVS128Gesture folder)",
    )
    p.add_argument(
        "--checkpoint",
        required=True,
        help="PLIF ckpt: check_point_max.pt (full net) OR clean_PLIF_*.pth (state_dict)",
    )
    p.add_argument("--T", type=int, default=20, help="frames_num / timesteps (match training)")
    p.add_argument("--channels", type=int, default=128, help="For state_dict ckpt: CIFAR10DVSNet channels")
    p.add_argument("--number_layer", type=int, default=4, help="For state_dict ckpt: conv depth")
    p.add_argument("--init_tau", type=float, default=2.0, help="For state_dict ckpt rebuild")
    p.add_argument("--use_plif", action="store_true", default=True)
    p.add_argument("--no_use_plif", action="store_true")
    p.add_argument("--use_max_pool", action="store_true", default=True)
    p.add_argument("--no_use_max_pool", action="store_true")
    p.add_argument("--detach_reset", action="store_true", default=True)
    p.add_argument("--split_by", type=str, default="number")
    p.add_argument(
        "--normalization",
        type=str,
        default="None",
        help="SpikingJelly frame normalization; 'None' -> None (match train.py)",
    )
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=2)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument(
        "--eval_split",
        choices=["test", "train"],
        default="test",
        help="Dataset split to evaluate. 'train' is diagnostic only.",
    )
    p.add_argument(
        "--balanced_per_class",
        type=int,
        default=0,
        help="Sample this many items per class from the selected eval split.",
    )
    p.add_argument(
        "--temporal_mode",
        choices=["all", "early", "middle", "late", "random"],
        default="all",
    )
    p.add_argument(
        "--attack_mode",
        choices=["amplitude", "relocation", "band_dense"],
        default="amplitude",
        help="amplitude: in-band sparse strengthen; "
        "relocation: move/inject mass into band; "
        "band_dense: SpikeAttack-style PGD on ALL voxels in the temporal band "
        "(no L0 top-k; Acc may drop; main unlocked-amp mode).",
    )
    p.add_argument(
        "--reloc_mode",
        choices=["move", "inject"],
        default="move",
        help="relocation only. move: peel src->dst (mass-ish conserve). "
        "inject: add mass at high-grad dest sites without peeling (Amp-friendly).",
    )
    p.add_argument(
        "--dest_policy",
        choices=["band", "adaptive", "state_aware", "random", "selector"],
        default="band",
        help="relocation destination: band=fixed temporal_mode window; "
        "adaptive=per-event argmax_t (g_dst-g_src) via victim backward (oracle); "
        "state_aware=forward-only S_t from first-layer v^- / tau / ATan (no backward); "
        "random=mass-conserving moves to a random other timestep; "
        "selector=tiny state-aware dest net trained on oracle labels (no backward).",
    )
    p.add_argument(
        "--selector_ckpt",
        default="",
        help="Required when --dest_policy selector: TinyDestSelector checkpoint.",
    )
    p.add_argument(
        "--selector_enforce",
        choices=["state_aware", "adaptive"],
        default="state_aware",
        help="How to spend K given selector dest_score. state_aware=one dest/spatial "
        "(paper cell). adaptive=same (src,dst) pair top-k as Adaptive-1; still no backward.",
    )
    p.add_argument(
        "--temporal_window_size",
        type=int,
        default=0,
        help="Band width; 0 -> ceil(T/4). Ignored for mode=all / dest_policy=adaptive.",
    )
    p.add_argument("--sparse_ratio", type=float, default=0.01)
    p.add_argument(
        "--budget_mode",
        choices=["ratio", "effective_count", "active_ratio"],
        default="ratio",
        help="ratio: sparse_ratio*numel (legacy amp). "
        "effective_count: exact --effective_k ops/mods. "
        "active_ratio: relocation K_i = round(reloc_ratio * N_nz,i) per sample.",
    )
    p.add_argument(
        "--effective_k",
        type=int,
        default=100,
        help="Used when --budget_mode=effective_count. Exact effective mods/ops per sample.",
    )
    p.add_argument(
        "--reloc_ratio",
        type=float,
        default=0.0,
        help="When --budget_mode=active_ratio: K_i = round(reloc_ratio * active_voxel_count_i). "
        "E.g. 0.01 / 0.04 / 0.08 for ~1%% / 4%% / 8%% of N_nz.",
    )
    p.add_argument(
        "--fixed_k",
        type=int,
        default=0,
        help="Deprecated alias: if >0, same as --budget_mode effective_count --effective_k N.",
    )
    p.add_argument("--epsilon", type=float, default=8.0 / 255.0)
    p.add_argument("--step_size", type=float, default=2.0 / 255.0)
    p.add_argument("--steps", type=int, default=7)
    p.add_argument("--support_only", action="store_true", default=True)
    p.add_argument("--no_support_only", action="store_true", help="Disable support_only")
    p.add_argument("--clip_min", type=float, default=0.0)
    p.add_argument(
        "--clip_max",
        default="data",
        help="'data' | 'none' | float (same convention as N-MNIST PLIF attack)",
    )
    p.add_argument(
        "--objective",
        choices=["spike_max", "tw_early", "tw_late", "hybrid_tw_early"],
        default="spike_max",
        help="Attack objective (eval metrics always use total spike count). "
        "spike_max: sum_t s_t; "
        "tw_early: sum_t w_t s_t with w_t=(T-t)/T; "
        "tw_late: sum_t w_t s_t with w_t=(t+1)/T; "
        "hybrid_tw_early: sum_t s_t + tw_lambda * sum_t w_t^{early} s_t.",
    )
    p.add_argument(
        "--tw_lambda",
        type=float,
        default=1.0,
        help="Weight for TW term when --objective=hybrid_tw_early.",
    )
    p.add_argument(
        "--tw_gamma",
        type=float,
        default=1.0,
        help="For tw_early / hybrid_tw_early: w_t = ((T-t)/T)^tw_gamma. "
        "gamma=1 is linear (current); gamma>1 sharpens early emphasis.",
    )
    p.add_argument(
        "--tw_early_cutoff",
        type=int,
        default=0,
        help="If >0 with tw_early: keep weights only on the first K timesteps "
        "(t=0..K-1), set the rest to 0 (hard early focus).",
    )
    p.add_argument("--output_csv", default="temporal_sparse_summary.csv")
    p.add_argument(
        "--sample_csv",
        default="",
        help="Per-sample CSV (delta spikes, N_selected/N_delta/N_xadv). "
        "Default: <output>_samples.csv",
    )
    p.add_argument(
        "--timestep_csv",
        default="",
        help="Optional per-timestep CSV path (default: <output>_timestep.csv)",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--validate_only",
        action="store_true",
        help="Only load ckpt, run clean Acc + hook T check, then exit",
    )
    p.add_argument(
        "--input_scale_only",
        action="store_true",
        help="Skip attack; report active_voxel_count / total_input_mass and "
        "K/N_nz for --scale_ks and/or --scale_ratios (same sample order as attack runs).",
    )
    p.add_argument(
        "--scale_ks",
        default="1000,5000,10000",
        help="Comma-separated absolute K budgets for --input_scale_only ratio table",
    )
    p.add_argument(
        "--scale_ratios",
        default="",
        help="Comma-separated reloc ratios (e.g. 0.01,0.04,0.08) for --input_scale_only; "
        "reports mean K_i = round(rho * N_nz,i).",
    )
    return p.parse_args()


def resolve_clip_max(clip_max_arg, x):
    if clip_max_arg is None or str(clip_max_arg).lower() == "none":
        return None
    if str(clip_max_arg).lower() == "data":
        return float(max(1.0, x.detach().max().item()))
    return float(clip_max_arg)


def _build_cifar10dvs_net(
    device, T, channels, number_layer, init_tau, use_plif, use_max_pool, detach_reset
):
    import models

    net = models.CIFAR10DVSNet(
        T=T,
        init_tau=init_tau,
        use_plif=use_plif,
        use_max_pool=use_max_pool,
        alpha_learnable=False,
        detach_reset=detach_reset,
        channels=channels,
        number_layer=number_layer,
    )
    return net.to(device)


def _build_dvs128gesture_net(
    device, T, channels, number_layer, init_tau, use_plif, use_max_pool, detach_reset
):
    import models

    # Note: DVS128GestureNet arg order differs slightly from CIFAR10DVSNet
    net = models.DVS128GestureNet(
        T=T,
        init_tau=init_tau,
        use_plif=use_plif,
        use_max_pool=use_max_pool,
        alpha_learnable=False,
        detach_reset=detach_reset,
        channels=channels,
        number_layer=number_layer,
    )
    return net.to(device)


def _infer_plif_dvs_arch_from_state_dict(
    state_dict: dict,
    *,
    input_hw: int = 128,
    default_channels: int = 128,
    default_number_layer: int = 4,
) -> Tuple[int, int]:
    """
    Infer (channels, number_layer) from a PLIF neuromorphic state_dict.

    create_2fc uses Linear(C * (H>>L) * (W>>L), ...).
    """
    channels = default_channels
    number_layer = default_number_layer

    if "conv.0.weight" in state_dict:
        channels = int(state_dict["conv.0.weight"].shape[0])

    # One conv weight per stage: conv.0, conv.4, conv.8, ...
    n_conv = 0
    for k in state_dict.keys():
        if not k.startswith("conv.") or not k.endswith(".weight"):
            continue
        parts = k.split(".")
        if len(parts) >= 3 and parts[1].isdigit() and int(parts[1]) % 4 == 0:
            # skip BN: BN weights are also *.weight but under BatchNorm — key is conv.1.weight etc
            # Conv2d keys are conv.0.weight, conv.4.weight, ...
            idx = int(parts[1])
            if idx % 4 == 0:
                n_conv += 1
    if n_conv > 0:
        number_layer = n_conv

    if "fc.2.weight" in state_dict:
        in_f = int(state_dict["fc.2.weight"].shape[1])
        # Find L such that channels * (input_hw >> L)^2 == in_f
        matched = None
        for L in range(1, 8):
            spat = input_hw >> L
            if spat <= 0:
                break
            if channels * spat * spat == in_f:
                matched = L
                break
        if matched is not None:
            number_layer = matched
        else:
            print(
                "WARNING: could not match fc in_features={} with channels={} "
                "input_hw={}; using number_layer={}".format(
                    in_f, channels, input_hw, number_layer
                )
            )

    print(
        "Inferred PLIF arch from state_dict: channels={}, number_layer={} "
        "(fc_in={}, spat={})".format(
            channels,
            number_layer,
            int(state_dict["fc.2.weight"].shape[1]) if "fc.2.weight" in state_dict else -1,
            input_hw >> number_layer,
        )
    )
    return channels, number_layer


def load_plif_ckpt(
    path,
    device,
    plif_root,
    T=20,
    channels=128,
    number_layer=4,
    init_tau=2.0,
    use_plif=True,
    use_max_pool=True,
    detach_reset=True,
    dataset: str = "CIFAR10DVS",
):
    """
    Supports:
      1) full pickled net: ckpt['net'] or raw nn.Module  (train.py check_point_max.pt)
      2) state_dict bundle: ckpt['model_state_dict']     (clean_PLIF_*.pth)
    """
    ds = str(dataset).upper().strip()
    prev = os.getcwd()
    os.chdir(plif_root)
    try:
        try:
            ckpt = torch.load(path, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location=device)
    finally:
        os.chdir(prev)

    meta = {}
    if isinstance(ckpt, nn.Module):
        net = ckpt
    elif isinstance(ckpt, dict) and "net" in ckpt:
        net = ckpt["net"]
        meta = {k: ckpt[k] for k in ckpt if k != "net"}
    elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        meta = {k: ckpt[k] for k in ckpt if k != "model_state_dict"}
        sd = ckpt["model_state_dict"]
        is_gesture = ds in ("DVS128GESTURE", "GESTURE")
        builder = _build_dvs128gesture_net if is_gesture else _build_cifar10dvs_net
        net_name = "DVS128GestureNet" if is_gesture else "CIFAR10DVSNet"
        # Prefer hyperparams stored in ckpt; else infer from weight shapes
        if "channels" in meta:
            channels = int(meta["channels"])
        if "number_layer" in meta:
            number_layer = int(meta["number_layer"])
        if "T" in meta:
            T = int(meta["T"])
        # Gesture ckpt often trained with deeper stack than CIFAR default (L=4)
        if is_gesture or ("fc.2.weight" in sd):
            channels, number_layer = _infer_plif_dvs_arch_from_state_dict(
                sd,
                input_hw=128,
                default_channels=channels,
                default_number_layer=number_layer,
            )
        print(
            "Detected state_dict checkpoint; building {} "
            "(T={}, channels={}, number_layer={}, use_plif={})".format(
                net_name, T, channels, number_layer, use_plif
            )
        )
        net = builder(
            device,
            T=T,
            channels=channels,
            number_layer=number_layer,
            init_tau=init_tau,
            use_plif=use_plif,
            use_max_pool=use_max_pool,
            detach_reset=detach_reset,
        )
        missing, unexpected = net.load_state_dict(sd, strict=False)
        if missing:
            print(
                "Warning load_state_dict missing keys:",
                missing[:20],
                "..." if len(missing) > 20 else "",
            )
        if unexpected:
            print(
                "Warning load_state_dict unexpected keys:",
                unexpected[:20],
                "..." if len(unexpected) > 20 else "",
            )
        if "metrics" in ckpt and isinstance(ckpt["metrics"], dict):
            print("ckpt metrics:", ckpt["metrics"])
            if "test_acc" in ckpt["metrics"]:
                meta["max_test_accuracy"] = ckpt["metrics"]["test_acc"]
                net.max_test_accuracy = float(ckpt["metrics"]["test_acc"])
        meta["channels"] = channels
        meta["number_layer"] = number_layer
        meta["T"] = T
    else:
        raise ValueError(
            "Unrecognized checkpoint format: type={} keys={}".format(
                type(ckpt), list(ckpt.keys())[:20] if isinstance(ckpt, dict) else None
            )
        )
    net.to(device)
    net.eval()
    return net, meta


def _resolve_cifar10dvs_dir(data_root: str) -> str:
    root = os.path.abspath(data_root)
    if not os.path.isdir(root):
        raise FileNotFoundError("--data_root does not exist: {}".format(root))
    # Accept either .../CIFAR10DVS or parent containing CIFAR10DVS
    if os.path.basename(root).upper() == "CIFAR10DVS":
        return root
    cand = os.path.join(root, "CIFAR10DVS")
    if os.path.isdir(cand):
        return cand
    return root


def _resolve_dvs128gesture_dir(data_root: str) -> str:
    root = os.path.abspath(data_root)
    if not os.path.isdir(root):
        raise FileNotFoundError("--data_root does not exist: {}".format(root))
    base = os.path.basename(root).replace("_", "").replace("-", "").upper()
    if "GESTURE" in base:
        return root
    for name in ("DVS128Gesture", "DVSGesture", "dvs128_gesture"):
        cand = os.path.join(root, name)
        if os.path.isdir(cand):
            return cand
    return root


def _plif_legacy_frames_dirname(T: int, split_by: str, normalization) -> str:
    """PLIF / old SpikingJelly integrated-frame folder name."""
    norm_tag = "None" if normalization in (None, "None", "none") else str(normalization)
    return "frames_num_{}_split_by_{}_normalization_{}".format(T, split_by, norm_tag)


def _count_npz_under(root: str) -> int:
    n = 0
    if not os.path.isdir(root):
        return 0
    for _, _, filenames in os.walk(root):
        n += sum(1 for f in filenames if f.endswith(".npz"))
    return n


def _find_cifar10dvs_frames_dir(dataset_dir: str, T: int, split_by: str, normalization) -> Tuple[str, str]:
    """
    Prefer complete frame dirs. New SpikingJelly uses frames_number_*;
    PLIF uses frames_num_*_normalization_*. Skip empty placeholders.

    Always prefer the PLIF legacy folder when it has frames: modern SJ frames
    use a different x/y mapping and do not match clean_PLIF_CIFAR10DVS.pth.
    """
    legacy = os.path.join(dataset_dir, _plif_legacy_frames_dirname(T, split_by, normalization))
    modern = os.path.join(dataset_dir, "frames_number_{}_split_by_{}".format(T, split_by))
    n_legacy = _count_npz_under(legacy)
    n_modern = _count_npz_under(modern)
    print("frames candidate plif_legacy -> {} npz={}".format(legacy, n_legacy))
    print("frames candidate sj_modern -> {} npz={}".format(modern, n_modern))
    if n_legacy > 0:
        return legacy, "plif_legacy"
    if n_modern > 0:
        return modern, "sj_modern"
    raise FileNotFoundError(
        "No CIFAR10-DVS .npz frames under {}. Expected either:\n  {}\n  {}\n"
        "If frames_number_* exists but npz=0, delete that empty folder and use/regenerate "
        "PLIF folder frames_num_*_normalization_None.".format(dataset_dir, legacy, modern)
    )


class _FlipXFrames(Dataset):
    """Horizontal flip on [T,2,H,W] (or [B,T,2,H,W] is not used here)."""

    def __init__(self, ds: Dataset):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        x, y = self.ds[index]
        if not torch.is_tensor(x):
            x = torch.from_numpy(np.asarray(x))
        return torch.flip(x, dims=[-1]), y


def _npz_file_usable(path: str, min_bytes: int = 64) -> bool:
    try:
        return os.path.getsize(path) >= int(min_bytes)
    except OSError:
        return False


class _NpzFrameFolder(Dataset):
    """
    Loader for class/sub/*.npz (PLIF / SpikingJelly frames).

    Unlike torchvision.make_dataset, empty class folders are allowed (common when
    one CIFAR10-DVS class failed mid-conversion). Label indices still follow the
    full class list so they stay aligned with the trained net.
    """

    def __init__(self, root: str):
        from torchvision.datasets.folder import find_classes

        classes, class_to_idx = find_classes(root)
        # torchvision sorts directory names lexicographically. Gesture frame
        # folders are often named 0..10, which would become
        # 0, 1, 10, 2, ... and corrupt labels 2..10.
        if classes and all(str(c).isdigit() for c in classes):
            classes = sorted(classes, key=lambda c: int(c))
            class_to_idx = {c: int(c) for c in classes}
            print("numeric class mapping:", class_to_idx)
        else:
            print("class mapping:", class_to_idx)
        samples = []
        per_class = {}
        empty = []

        def _file_index(fn: str) -> int:
            # cifar10_ship_123.npz -> 123 (PLIF / SJ naming)
            stem = os.path.splitext(os.path.basename(fn))[0]
            tail = stem.rsplit("_", 1)[-1]
            try:
                return int(tail)
            except ValueError:
                return 10**9

        for cls in classes:
            cls_dir = os.path.join(root, cls)
            paths = []
            if os.path.isdir(cls_dir):
                for dirpath, _, filenames in os.walk(cls_dir):
                    for fn in filenames:
                        if not fn.endswith(".npz"):
                            continue
                        paths.append(os.path.join(dirpath, fn))
            paths.sort(key=_file_index)
            n_keep = 0
            for p in paths:
                if not _npz_file_usable(p):
                    print("skip empty/corrupt npz:", p)
                    continue
                samples.append((p, class_to_idx[cls]))
                n_keep += 1
            per_class[cls] = n_keep
            if n_keep == 0:
                empty.append(cls)

        print("per-class npz counts:", per_class)
        if empty:
            print(
                "WARNING: empty class folders (skipped samples only): {}. "
                "Expected ~1000/class for full CIFAR10-DVS. Acc/spike stats are "
                "biased until you regenerate those classes.".format(empty)
            )
        if not samples:
            raise FileNotFoundError("No .npz under {}".format(root))

        self.root = root
        self.classes = classes
        self.class_to_idx = class_to_idx
        self.samples = samples
        self.empty_classes = empty

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        try:
            with np.load(path) as f:
                if isinstance(f, np.lib.npyio.NpzFile):
                    if "frames" in f:
                        x = f["frames"]
                    else:
                        keys = list(f.keys())
                        x = f[keys[0]]
                else:
                    x = f
        except (EOFError, OSError, ValueError) as e:
            raise RuntimeError(
                "corrupt CIFAR/Gesture frame {}: {}".format(path, e)
            ) from e
        x = torch.from_numpy(np.asarray(x)).float()
        return x, int(target)


def _split_train_test_indices(n: int, train: bool, split_ratio: float = 0.9):
    """Contiguous global split (legacy fallback). Prefer per-class when labels exist."""
    n_train = int(n * float(split_ratio))
    if train:
        return list(range(0, n_train))
    return list(range(n_train, n))


def _per_class_split_indices(samples, train: bool, split_ratio: float = 0.9):
    """
    Match PLIF / old SpikingJelly CIFAR10DVS:
    within each class, indices 0 .. split_ratio*1000-1 -> train, rest -> test.
    Assumes samples are already grouped/sorted by class then file index.
    """
    from collections import defaultdict

    by_cls = defaultdict(list)
    for i, (_, y) in enumerate(samples):
        by_cls[int(y)].append(i)
    out = []
    for y in sorted(by_cls.keys()):
        # keep discovery order (should already be file-index sorted)
        idxs = list(by_cls[y])
        n_train = int(len(idxs) * float(split_ratio))
        chosen = idxs[:n_train] if train else idxs[n_train:]
        out.extend(chosen)
    out.sort()
    return out


def _label_without_loading_frame(ds, index: int) -> int:
    """Read a dataset label from metadata when possible."""
    if isinstance(ds, _FlipXFrames):
        return _label_without_loading_frame(ds.ds, index)
    if isinstance(ds, Subset):
        return _label_without_loading_frame(ds.dataset, int(ds.indices[index]))
    for name in ("targets", "labels"):
        values = getattr(ds, name, None)
        if values is not None:
            return int(values[index])
    samples = getattr(ds, "samples", None)
    if samples is not None:
        item = samples[index]
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            return int(item[1])
    # Compatibility fallback for older SpikingJelly APIs.
    return int(ds[index][1])


def _balanced_class_subset(
    ds, per_class: int, seed: int, expected_classes: Optional[int] = None
):
    """Deterministic, interleaved class-balanced subset."""
    from collections import defaultdict

    by_class = defaultdict(list)
    for i in range(len(ds)):
        by_class[_label_without_loading_frame(ds, i)].append(i)
    rng = np.random.RandomState(int(seed))
    chosen = {}
    for label, indices in sorted(by_class.items()):
        indices = list(indices)
        rng.shuffle(indices)
        chosen[label] = indices[: min(int(per_class), len(indices))]
    # Interleave classes so even an early batch prefix remains balanced.
    selected = []
    for j in range(max((len(v) for v in chosen.values()), default=0)):
        for label in sorted(chosen):
            if j < len(chosen[label]):
                selected.append(chosen[label][j])
    counts = {label: len(indices) for label, indices in sorted(chosen.items())}
    print(
        "balanced eval subset: per_class={} seed={} counts={} n={}".format(
            per_class, seed, counts, len(selected)
        )
    )
    if (
        (expected_classes is not None and len(counts) != int(expected_classes))
        or any(v < int(per_class) for v in counts.values())
    ):
        raise RuntimeError(
            "Cannot build requested balanced CIFAR10-DVS subset: {}".format(counts)
        )
    return Subset(ds, selected)


def make_cifar10dvs_loader(
    data_root: str,
    batch_size: int,
    T: int,
    split_by: str,
    normalization,
    train: bool = False,
    balanced_per_class: int = 0,
    balanced_seed: int = 2026,
):
    """Match plif-snn/train.py CIFAR10-DVS settings; no train augmentations."""
    dataset_dir = _resolve_cifar10dvs_dir(data_root)
    norm = None if normalization in (None, "None", "none") else normalization

    try:
        from spikingjelly.datasets.cifar10_dvs import CIFAR10DVS
    except ImportError as e:
        raise SystemExit("Cannot import SpikingJelly CIFAR10DVS: {}".format(e))

    ds = None
    api = None
    apply_flip_x = False

    frames_dir, frames_tag = None, None
    try:
        frames_dir, frames_tag = _find_cifar10dvs_frames_dir(
            dataset_dir, T, split_by, norm
        )
    except FileNotFoundError:
        frames_dir, frames_tag = None, None

    if frames_tag == "plif_legacy":
        # Do not go through modern SJ CIFAR10DVS: it remaps x/y.
        # These npz already match 0.0.0.0.4 except a horizontal flip.
        full = _NpzFrameFolder(frames_dir)
        if getattr(full, "empty_classes", None):
            print(
                "Refusing weak Acc: regenerate empty/incomplete classes before trusting results."
            )
        idxs = _per_class_split_indices(full.samples, train=train, split_ratio=0.9)
        ds = Subset(full, idxs)
        api = "npz_folder+per_class_split:{}".format(frames_tag)
        apply_flip_x = True
        from collections import Counter

        y_hist = Counter(int(full.samples[i][1]) for i in idxs)
        print("split label hist (train={}): {}".format(train, dict(sorted(y_hist.items()))))
        if (not train) and len(y_hist) < 8:
            print(
                "WARNING: test labels cover only {} classes {}. "
                "Likely a bad global split; Acc will look random.".format(
                    len(y_hist), sorted(y_hist.keys())
                )
            )
    else:
        # Prefer legacy API used by plif-snn/train.py
        try:
            ds = CIFAR10DVS(
                dataset_dir,
                train=train,
                split_ratio=0.9,
                use_frame=True,
                frames_num=T,
                split_by=split_by,
                normalization=norm,
            )
            api = "legacy_use_frame"
            apply_flip_x = True
        except TypeError:
            ds = None

        if ds is None:
            if frames_dir is None:
                raise SystemExit(
                    "Cannot construct CIFAR10DVS dataset under {}".format(dataset_dir)
                )
            full = _NpzFrameFolder(frames_dir)
            idxs = _per_class_split_indices(full.samples, train=train, split_ratio=0.9)
            ds = Subset(full, idxs)
            api = "npz_folder+per_class_split:{}".format(frames_tag)
            print(
                "WARNING: using {} frames; clean Acc will not match "
                "clean_PLIF_CIFAR10DVS.pth".format(frames_tag)
            )

    if apply_flip_x:
        ds = _FlipXFrames(ds)
        api += "+flip_x"

    if int(balanced_per_class) > 0:
        ds = _balanced_class_subset(
            ds,
            int(balanced_per_class),
            int(balanced_seed),
            expected_classes=10,
        )
        api += "+balanced"
    print("CIFAR10DVS dir:{} api:{} len:{}".format(dataset_dir, api, len(ds)))
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def _md5_file(path: str) -> str:
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prepare_dvs128gesture_download(dataset_dir: str) -> str:
    """
    SpikingJelly refuses auto-download and deletes DvsGesture.tar.gz when MD5
    != official IBM hash. Kaggle archive.zip / re-packed tars fail that check.

    This helper:
      1) builds download/DvsGesture.tar.gz from archive.zip if needed
      2) copies companion txt/csv next to the tar
      3) patches DVS128Gesture.resource_url_md5 to the *actual* local hashes
    """
    import tarfile
    import zipfile
    import shutil
    from spikingjelly.datasets.dvs128_gesture import DVS128Gesture

    download_dir = os.path.join(dataset_dir, "download")
    os.makedirs(download_dir, exist_ok=True)
    tar_path = os.path.join(download_dir, "DvsGesture.tar.gz")
    zip_path = os.path.join(download_dir, "archive.zip")

    if (not os.path.isfile(tar_path)) and os.path.isfile(zip_path):
        print("Building DvsGesture.tar.gz from archive.zip ...")
        extract_tmp = os.path.join(dataset_dir, "_kaggle_extract_tmp")
        shutil.rmtree(extract_tmp, ignore_errors=True)
        os.makedirs(extract_tmp, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract_tmp)
        # Kaggle layout: DvsGesture/DvsGesture/*.aedat
        inner = os.path.join(extract_tmp, "DvsGesture", "DvsGesture")
        if not os.path.isdir(inner):
            # fallback: find folder that contains trials_to_train.txt
            inner = None
            for root, _dirs, files in os.walk(extract_tmp):
                if "trials_to_train.txt" in files and any(
                    f.endswith(".aedat") for f in files
                ):
                    inner = root
                    break
        if inner is None or not os.path.isdir(inner):
            raise FileNotFoundError(
                "archive.zip extracted but could not find DvsGesture content under {}".format(
                    extract_tmp
                )
            )
        with tarfile.open(tar_path, "w:gz") as tar:
            tar.add(inner, arcname="DvsGesture")
        print(
            "wrote {} ({:.3f} GB)".format(tar_path, os.path.getsize(tar_path) / 1e9)
        )
        shutil.rmtree(extract_tmp, ignore_errors=True)

    if not os.path.isfile(tar_path):
        raise FileNotFoundError(
            "Missing {}. Put official DvsGesture.tar.gz or Kaggle archive.zip in {}".format(
                tar_path, download_dir
            )
        )

    # Companion files expected by SpikingJelly resource list
    companions = ("gesture_mapping.csv", "LICENSE.txt", "README.txt")
    need_companions = [
        n for n in companions if not os.path.isfile(os.path.join(download_dir, n))
    ]
    if need_companions:
        print("Extracting companion files from tar:", need_companions)
        with tarfile.open(tar_path, "r:gz") as tar:
            members = {os.path.basename(m.name): m for m in tar.getmembers() if m.isfile()}
            for name in need_companions:
                m = members.get(name)
                if m is None:
                    continue
                src = tar.extractfile(m)
                if src is None:
                    continue
                out_p = os.path.join(download_dir, name)
                with open(out_p, "wb") as out:
                    out.write(src.read())
                print("  wrote", out_p)

    # Patch MD5 so SpikingJelly does not delete our re-packed tar
    file_md5 = {}
    for name in ("DvsGesture.tar.gz",) + companions:
        p = os.path.join(download_dir, name)
        if os.path.isfile(p):
            file_md5[name] = _md5_file(p)
            print("local md5 {0}: {1}".format(name, file_md5[name]))

    url = "local-kaggle-or-repack"
    patched = [(n, url, file_md5[n]) for n in file_md5]

    @classmethod
    def _resource_url_md5_patched(cls):
        return list(patched)

    DVS128Gesture.resource_url_md5 = _resource_url_md5_patched
    print(
        "Patched DVS128Gesture.resource_url_md5 to local hashes ({} files)".format(
            len(patched)
        )
    )
    return download_dir


def make_dvs128gesture_loader(
    data_root: str,
    batch_size: int,
    T: int,
    split_by: str,
    normalization,
    train: bool = False,
    balanced_per_class: int = 0,
    balanced_seed: int = 2026,
):
    """Official DVS128 Gesture train/test split (PLIF / SpikingJelly frames)."""
    dataset_dir = _resolve_dvs128gesture_dir(data_root)
    norm = None if normalization in (None, "None", "none") else normalization

    try:
        from spikingjelly.datasets.dvs128_gesture import DVS128Gesture
    except ImportError as e:
        raise SystemExit("Cannot import SpikingJelly DVS128Gesture: {}".format(e))

    # Prepare / repair download dir BEFORE SpikingJelly MD5 check
    try:
        _prepare_dvs128gesture_download(dataset_dir)
    except Exception as e:
        print("WARNING: DVS128Gesture download prepare failed:", e)

    ds = None
    api = None

    # PLIF-matched cache: old aedat split + swapped polarity channels.
    plif_frames = os.path.join(
        dataset_dir, "frames_plif_oldsplit_swapp_{}".format(T),
        "train" if train else "test",
    )
    n_plif = _count_npz_under(plif_frames)
    if n_plif > 0:
        ds = _NpzFrameFolder(plif_frames)
        api = "plif_oldsplit_swapp"
        print("Using PLIF-matched Gesture frames: {} npz={}".format(plif_frames, n_plif))
    else:
        print(
            "NOTE: PLIF-matched Gesture frames missing ({}). "
            "Modern SJ frames will NOT match clean_PLIF_DVS128Gesture.pth. "
            "Run validate_gesture_frame_sources.py to build them.".format(plif_frames)
        )

    if ds is None:
        # Legacy PLIF-style API
        try:
            ds = DVS128Gesture(
                dataset_dir,
                train=train,
                use_frame=True,
                frames_num=T,
                split_by=split_by,
                normalization=norm,
            )
            api = "legacy_use_frame"
        except TypeError:
            ds = None

    if ds is None:
        # Modern SpikingJelly API
        try:
            ds = DVS128Gesture(
                dataset_dir,
                train=train,
                data_type="frame",
                frames_number=T,
                split_by=split_by,
            )
            api = "modern_data_type_frame"
        except TypeError as e:
            # Fallback: npz folder under frames_number_* / frames_num_*
            frames_dir = None
            frames_tag = None
            for tag, path in (
                (
                    "plif_legacy",
                    os.path.join(
                        dataset_dir, _plif_legacy_frames_dirname(T, split_by, norm)
                    ),
                ),
                (
                    "sj_modern",
                    os.path.join(
                        dataset_dir,
                        "frames_number_{}_split_by_{}".format(T, split_by),
                    ),
                ),
            ):
                n = _count_npz_under(path)
                print("gesture frames candidate {} -> {} npz={}".format(tag, path, n))
                if n > 0:
                    frames_dir, frames_tag = path, tag
                    break
            if frames_dir is None:
                raise SystemExit(
                    "Cannot construct DVS128Gesture dataset under {}. "
                    "Tried SpikingJelly APIs and local frame folders. "
                    "Last TypeError: {}".format(dataset_dir, e)
                )
            # Official split folders often already separated; load folder as-is
            full = _NpzFrameFolder(frames_dir)
            ds = full
            api = "npz_folder:{}".format(frames_tag)

    if int(balanced_per_class) > 0:
        ds = _balanced_class_subset(
            ds,
            int(balanced_per_class),
            int(balanced_seed),
            expected_classes=11,
        )
        api += "+balanced"
    print(
        "DVS128Gesture dir:{} api:{} train={} len:{}".format(
            dataset_dir, api, train, len(ds)
        )
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def make_dataset_loader(
    dataset: str,
    data_root: str,
    batch_size: int,
    T: int,
    split_by: str,
    normalization,
    train: bool = False,
    balanced_per_class: int = 0,
    balanced_seed: int = 2026,
):
    ds = str(dataset).upper().strip()
    if ds in ("DVS128GESTURE", "GESTURE"):
        return make_dvs128gesture_loader(
            data_root,
            batch_size,
            T,
            split_by,
            normalization,
            train=train,
            balanced_per_class=balanced_per_class,
            balanced_seed=balanced_seed,
        )
    return make_cifar10dvs_loader(
        data_root,
        batch_size,
        T,
        split_by,
        normalization,
        train=train,
        balanced_per_class=balanced_per_class,
        balanced_seed=balanced_seed,
    )


def _ensure_btnchw(x: torch.Tensor, T_model: int) -> torch.Tensor:
    if x.dim() != 5:
        raise ValueError("expected 5D tensor [B,T,2,H,W], got {}".format(tuple(x.shape)))
    if x.shape[2] == 2:
        return x
    if x.shape[1] == 2 and x.shape[0] == T_model:
        return x.permute(1, 0, 2, 3, 4).contiguous()
    if x.size(0) == T_model and x.size(2) == 2:
        return x.permute(1, 0, 2, 3, 4).contiguous()
    return x


def verify_hook_timestep_alignment(net, x, tracker, T: int) -> None:
    functional.reset_net(net)
    tracker.start()
    try:
        _ = net(x)
    finally:
        tracker.stop()
    bad = []
    for name, spikes_t in tracker.layer_timestep_spikes.items():
        n = len(spikes_t)
        print("hook layer={} calls={} T={}".format(name, n, T))
        if n != T:
            bad.append((name, n, T))
    if bad:
        raise RuntimeError(
            "SpikeHookTracker call count != T for some layers: {}. "
            "Refusing to treat hook index as input timestep.".format(bad)
        )
    print("OK: each spiking layer hooked exactly T={} times (aligned with input frames).".format(T))


@torch.no_grad()
def spikes_per_input_timestep(tracker: SpikeHookTracker) -> List[float]:
    """Sum spike mass across layers for each input-frame index t."""
    if not tracker.layer_timestep_spikes:
        return []
    lengths = [len(v) for v in tracker.layer_timestep_spikes.values()]
    T = lengths[0]
    out = []
    for t in range(T):
        s = 0.0
        for spikes_t in tracker.layer_timestep_spikes.values():
            s += float(spikes_t[t].sum().item())
        out.append(s)
    return out


def temporal_spike_weights(
    num_timesteps: int,
    objective: str,
    device,
    dtype=torch.float32,
    tw_gamma: float = 1.0,
    tw_early_cutoff: int = 0,
) -> Optional[torch.Tensor]:
    """
    Return [T] weights for temporal-weighted terms, or None for plain spike_max.

    tw_early / hybrid_tw_early:
        w_t = ((T - t) / T) ** tw_gamma
        optional cutoff: zero weights for t >= tw_early_cutoff
    tw_late:
        w_t = ((t + 1) / T) ** tw_gamma
    """
    obj = str(objective)
    if obj == "spike_max":
        return None
    T = int(num_timesteps)
    if T <= 0:
        raise ValueError("num_timesteps must be >= 1")
    gamma = float(tw_gamma)
    if gamma <= 0:
        raise ValueError("tw_gamma must be > 0")
    t = torch.arange(T, device=device, dtype=dtype)
    if obj in ("tw_early", "hybrid_tw_early"):
        w = ((float(T) - t) / float(T)) ** gamma
        cut = int(tw_early_cutoff)
        if cut > 0:
            mask = t < float(min(cut, T))
            w = torch.where(mask, w, torch.zeros_like(w))
    elif obj == "tw_late":
        w = ((t + 1.0) / float(T)) ** gamma
    else:
        raise ValueError("unknown objective {!r}".format(objective))
    return w


def score_from_tracker(
    tracker: SpikeHookTracker,
    objective: str = "spike_max",
    tw_lambda: float = 1.0,
    tw_gamma: float = 1.0,
    tw_early_cutoff: int = 0,
) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
    """
    Differentiable attack score + optional per-timestep totals (for logging).
    Metrics/eval should still use unweighted total spikes separately.
    """
    if not tracker.layer_timestep_spikes:
        raise RuntimeError("no hooked spikes; cannot build objective")
    T = len(next(iter(tracker.layer_timestep_spikes.values())))
    device = next(iter(tracker.layer_timestep_spikes.values()))[0].device
    dtype = next(iter(tracker.layer_timestep_spikes.values()))[0].dtype

    per_t = []
    for t in range(T):
        s = None
        for spikes_t in tracker.layer_timestep_spikes.values():
            term = spikes_t[t].sum()
            s = term if s is None else s + term
        per_t.append(s)

    total = per_t[0]
    for t in range(1, T):
        total = total + per_t[t]

    obj = str(objective)
    if obj == "spike_max":
        return total, per_t

    w = temporal_spike_weights(
        T,
        obj,
        device=device,
        dtype=dtype,
        tw_gamma=tw_gamma,
        tw_early_cutoff=tw_early_cutoff,
    )
    assert w is not None
    tw = w[0] * per_t[0]
    for t in range(1, T):
        tw = tw + w[t] * per_t[t]

    if obj == "hybrid_tw_early":
        score = total + float(tw_lambda) * tw
    else:
        score = tw
    return score, per_t


def forward_attack_objective(
    net,
    x,
    tracker,
    objective: str = "spike_max",
    tw_lambda: float = 1.0,
    tw_gamma: float = 1.0,
    tw_early_cutoff: int = 0,
):
    """Forward for attack: returns logits, objective score, per_t spike sums."""
    functional.reset_net(net)
    tracker.start()
    try:
        logits = net(x)
        score, per_t = score_from_tracker(
            tracker,
            objective=objective,
            tw_lambda=tw_lambda,
            tw_gamma=tw_gamma,
            tw_early_cutoff=tw_early_cutoff,
        )
    finally:
        tracker.stop()
    return logits, score, per_t


def forward_spike_max(net, x, tracker):
    """Backward-compatible alias: plain SpikeMax score."""
    return forward_attack_objective(net, x, tracker, objective="spike_max")


@torch.no_grad()
def eval_batch(net, x, y, tracker):
    logits, score, per_t = forward_spike_max(net, x, tracker)
    pred = logits.argmax(1)
    correct = int((pred == y).sum().item())
    spikes = float(score.detach().item())
    per_t_f = [float(v.detach().item()) for v in per_t] if per_t is not None else []
    return correct, spikes, int(y.numel()), per_t_f


def _topk_mask_1d(scores: torch.Tensor, k: int) -> torch.Tensor:
    """scores [N] -> bool mask [N] with k True (or all if k>=N)."""
    n = scores.numel()
    if k >= n:
        return torch.ones(n, dtype=torch.bool, device=scores.device)
    if k <= 0:
        return torch.zeros(n, dtype=torch.bool, device=scores.device)
    _, idx = torch.topk(scores, k=k, largest=True, sorted=False)
    mask = torch.zeros(n, dtype=torch.bool, device=scores.device)
    mask[idx] = True
    return mask


def _count_mod_per_sample(a: torch.Tensor, b: torch.Tensor, thr: float = 1e-8) -> torch.Tensor:
    """Return [B] int counts where |a-b| > thr."""
    return ((a - b).abs() > thr).reshape(a.shape[0], -1).sum(dim=1)


def spikes_per_sample(tracker: SpikeHookTracker, batch_size: int, device) -> torch.Tensor:
    """Sum hooked spikes per sample -> [B]."""
    out = torch.zeros(batch_size, device=device)
    for spikes_t in tracker.layer_timestep_spikes.values():
        for spk in spikes_t:
            out = out + spk.reshape(batch_size, -1).sum(dim=1)
    return out


@torch.no_grad()
def eval_batch_detailed(net, x, y, tracker):
    """Returns correct_count, total_spikes, bs, per_t, per_sample_spikes[B], pred_ok[B]."""
    functional.reset_net(net)
    tracker.start()
    try:
        logits = net(x)
        per_sample = spikes_per_sample(tracker, x.shape[0], x.device)
        per_t = []
        if tracker.layer_timestep_spikes:
            T = len(next(iter(tracker.layer_timestep_spikes.values())))
            for t in range(T):
                s = 0.0
                for spikes_t in tracker.layer_timestep_spikes.values():
                    s += float(spikes_t[t].sum().item())
                per_t.append(s)
    finally:
        tracker.stop()
    pred = logits.argmax(1)
    ok = pred == y
    return (
        int(ok.sum().item()),
        float(per_sample.sum().item()),
        int(y.numel()),
        per_t,
        per_sample.detach(),
        ok.detach(),
    )


def enforce_exact_k_modifications(
    x0: torch.Tensor,
    rank_scores: torch.Tensor,
    signed_dir: torch.Tensor,
    editable: torch.Tensor,
    k: int,
    epsilon: float,
    clip_min: float,
    clip_max: Optional[float],
    support_only: bool,
    thr: float = 1e-8,
) -> Tuple[torch.Tensor, Dict]:
    """
    Hard-set exactly min(k, n_editable_effective) modified voxels per sample.

    support_only => only increase on support (positive steps).
    Returns x_adv and per-sample debug lists.
    """
    bsz = x0.shape[0]
    x_adv = x0.clone()
    n_selected = []
    n_delta = []
    n_xadv = []
    n_sat = []
    mag = float(max(epsilon, 1e-6))

    for i in range(bsz):
        edit = editable[i].reshape(-1)
        score = rank_scores[i].reshape(-1)
        direction = signed_dir[i].reshape(-1)
        score = torch.where(edit, score.abs(), torch.full_like(score, -1.0))
        n_edit = int(edit.sum().item())
        ki = int(min(max(k, 0), n_edit))
        n_selected.append(ki)
        if ki <= 0:
            n_delta.append(0)
            n_xadv.append(0)
            n_sat.append(1)
            continue

        n_cand = n_edit  # try all editable; skip sites that cannot change after clip
        cand = torch.topk(score, k=n_cand, largest=True, sorted=True).indices

        flat = x_adv[i].reshape(-1).clone()
        flat0 = x0[i].reshape(-1)
        applied_idx = []
        for j in cand.tolist():
            if len(applied_idx) >= ki:
                break
            if not bool(edit[j].item()):
                continue
            old = float(flat0[j].item())
            if support_only:
                new = old + mag
            else:
                sgn = float(direction[j].item())
                if abs(sgn) < 1e-12:
                    sgn = 1.0
                new = old + math.copysign(mag, sgn)
            if clip_min is not None:
                new = max(new, float(clip_min))
            if clip_max is not None:
                new = min(new, float(clip_max))
            if abs(new - old) <= thr:
                continue
            flat[j] = new
            applied_idx.append(j)

        x_adv[i] = flat.reshape_as(x0[i])
        dcount = int(((flat - flat0).abs() > thr).sum().item())
        n_delta.append(dcount)
        n_xadv.append(dcount)
        n_sat.append(int(dcount < ki))

    stats = {
        "n_selected": n_selected,
        "n_delta_nonzero": n_delta,
        "n_xadv_neq_x": n_xadv,
        "k_saturated": n_sat,
        "n_selected_mean": float(sum(n_selected) / max(bsz, 1)),
        "n_delta_mean": float(sum(n_delta) / max(bsz, 1)),
        "n_xadv_mean": float(sum(n_xadv) / max(bsz, 1)),
    }
    return x_adv, stats


def enforce_exact_k_relocations(
    x0: torch.Tensor,
    grad: torch.Tensor,
    dest_t_bool: torch.Tensor,
    k: int,
    epsilon: float,
    clip_min: float,
    clip_max: Optional[float],
    thr: float = 1e-8,
    reloc_mode: str = "move",
    dest_policy: str = "band",
) -> Tuple[torch.Tensor, Dict]:
    """
    Budget k operations into the destination band (or adaptive full-T dest).

    reloc_mode=move: peel src->dst (mass-ish conserve), ~2k voxel diffs.
    reloc_mode=inject: add epsilon at top-grad dest voxels (no peel; Amp-friendly).
    dest_policy=band: t_dst restricted to dest_t_bool; t_src outside band.
    dest_policy=adaptive / state_aware (move only): for each candidate
      (spatial,t_src), t_dst* = argmax_{t!=t_src} (g_t - g_{t_src}) where g is
      SpikeMax grad (adaptive) or forward-only S_t (state_aware).
    dest_policy=random (move only): k nonzero sources, uniform random t_dst.
    dest_policy=state_aware (move only): per-spatial t_dst = argmax_t S_t(j),
      peel that site's heaviest other-timestep mass if S_dst > S_src.
    """
    bsz, T, C, H, W = x0.shape
    device = x0.device
    dest = dest_t_bool.to(device=device, dtype=torch.bool).view(T)
    policy = str(dest_policy).lower().strip()
    mode = str(reloc_mode)

    if policy in ("adaptive", "random", "state_aware") and mode != "move":
        raise ValueError(
            "dest_policy={} currently supports reloc_mode=move only".format(policy)
        )
    if policy == "band":
        if not bool(dest.any().item()):
            raise RuntimeError("relocation destination band is empty")
        if mode == "move" and bool(dest.all().item()):
            raise RuntimeError(
                "move-relocation needs a non-empty source band; "
                "use --dest_policy adaptive for full-T destinations"
            )

    x_adv = x0.clone()
    n_reloc = []
    n_xadv = []
    n_sat = []
    mean_tdist = []
    mag_cap = float(max(epsilon, 1e-6))
    n_spatial = C * H * W
    flow_mat = torch.zeros(T, T, dtype=torch.long)
    dest_hist = torch.zeros(T, dtype=torch.long)
    src_hist = torch.zeros(T, dtype=torch.long)
    relocated_mass = []

    for i in range(bsz):
        xi = x_adv[i]  # T,C,H,W
        gi = grad[i]
        flat_x = xi.reshape(T, n_spatial)
        flat_g = gi.reshape(T, n_spatial)
        applied = 0
        tdist_sum = 0.0
        mass_moved = 0.0

        if mode == "inject":
            # Score every dest voxel; inject +mag without peeling.
            g_flat = flat_g.clone()
            g_flat[~dest] = float("-inf")
            score = g_flat.reshape(-1)
            n_cand = int((score > float("-inf")).sum().item())
            ki = int(min(max(k, 0), n_cand))
            if ki <= 0:
                n_reloc.append(0)
                n_xadv.append(0)
                n_sat.append(1)
                mean_tdist.append(0.0)
                relocated_mass.append(0.0)
                continue
            top_idx = torch.topk(score, k=ki, largest=True, sorted=True).indices
            flat_full = flat_x.reshape(-1)
            for idx in top_idx.tolist():
                old = float(flat_full[idx].item())
                new = old + mag_cap
                if clip_max is not None:
                    new = min(new, float(clip_max))
                if clip_min is not None:
                    new = max(new, float(clip_min))
                if abs(new - old) <= thr:
                    continue
                flat_full[idx] = new
                applied += 1
                mass_moved += abs(new - old)
                td = int(idx // n_spatial)
                dest_hist[td] += 1
            flat_x = flat_full.reshape(T, n_spatial)
        elif policy == "adaptive":
            # Per (t_src, spatial): pick best t_dst, then top-k unique sources.
            score = flat_g.unsqueeze(1) - flat_g.unsqueeze(0)  # [Td, Ts, N]
            eye = torch.eye(T, device=device, dtype=torch.bool)
            score = score.masked_fill(eye.unsqueeze(-1), float("-inf"))
            best_score, best_td = score.max(dim=0)  # [Ts, N]
            best_score = best_score.masked_fill(flat_x <= thr, float("-inf"))
            score_flat = best_score.reshape(-1)
            valid = score_flat > float("-1e30")
            n_cand = int(valid.sum().item())
            ki = int(min(max(k, 0), n_cand))
            if ki <= 0:
                n_reloc.append(0)
                n_xadv.append(0)
                n_sat.append(1)
                mean_tdist.append(0.0)
                relocated_mass.append(0.0)
                continue
            top_idx = torch.topk(score_flat, k=ki, largest=True, sorted=True).indices
            for idx in top_idx.tolist():
                ts = int(idx // n_spatial)
                j = int(idx % n_spatial)
                td = int(best_td[ts, j].item())
                if ts == td:
                    continue
                old_s = float(flat_x[ts, j].item())
                old_d = float(flat_x[td, j].item())
                if old_s <= thr:
                    continue
                room = mag_cap
                if clip_max is not None:
                    room = min(room, float(clip_max) - old_d)
                if clip_min is not None:
                    room = min(room, old_s - float(clip_min))
                amt = min(old_s, mag_cap, max(room, 0.0))
                if amt <= thr:
                    continue
                flat_x[ts, j] = old_s - amt
                flat_x[td, j] = old_d + amt
                applied += 1
                mass_moved += amt
                tdist_sum += abs(td - ts)
                flow_mat[ts, td] += 1
                src_hist[ts] += 1
                dest_hist[td] += 1
        elif policy == "state_aware":
            # Per spatial j: dest = argmax_t S_t(j); src = heaviest other t.
            # Only move if dest is actually more sensitive than src.
            t_dst = flat_g.argmax(dim=0)
            mass_src = flat_x.clone()
            mass_src.scatter_(0, t_dst.unsqueeze(0), 0.0)
            t_src = mass_src.argmax(dim=0)
            src_mass = mass_src.gather(0, t_src.unsqueeze(0)).squeeze(0)
            s_dst = flat_g.gather(0, t_dst.unsqueeze(0)).squeeze(0)
            s_src = flat_g.gather(0, t_src.unsqueeze(0)).squeeze(0)
            better = s_dst > (s_src + 1e-12)
            score = s_dst - s_src
            score = torch.where(
                (src_mass > thr) & better,
                score,
                torch.full_like(score, float("-inf")),
            )
            n_cand = int((score > float("-inf")).sum().item())
            ki = int(min(max(k, 0), n_cand))
            if ki <= 0:
                n_reloc.append(0)
                n_xadv.append(0)
                n_sat.append(1)
                mean_tdist.append(0.0)
                relocated_mass.append(0.0)
                continue
            top_idx = torch.topk(score, k=ki, largest=True, sorted=True).indices
            for j in top_idx.tolist():
                ts = int(t_src[j].item())
                td = int(t_dst[j].item())
                if ts == td:
                    continue
                old_s = float(flat_x[ts, j].item())
                old_d = float(flat_x[td, j].item())
                if old_s <= thr:
                    continue
                room = mag_cap
                if clip_max is not None:
                    room = min(room, float(clip_max) - old_d)
                if clip_min is not None:
                    room = min(room, old_s - float(clip_min))
                amt = min(old_s, mag_cap, max(room, 0.0))
                if amt <= thr:
                    continue
                flat_x[ts, j] = old_s - amt
                flat_x[td, j] = old_d + amt
                applied += 1
                mass_moved += amt
                tdist_sum += abs(td - ts)
                flow_mat[ts, td] += 1
                src_hist[ts] += 1
                dest_hist[td] += 1
        elif policy == "random":
            nz = (flat_x > thr).nonzero(as_tuple=False)
            n_cand = int(nz.shape[0])
            ki = int(min(max(k, 0), n_cand))
            if ki <= 0 or T <= 1:
                n_reloc.append(0)
                n_xadv.append(0)
                n_sat.append(1)
                mean_tdist.append(0.0)
                relocated_mass.append(0.0)
                continue
            pick = torch.randperm(n_cand, device=device)[:ki]
            for row in nz[pick].tolist():
                ts = int(row[0])
                j = int(row[1])
                td = int(torch.randint(0, T - 1, (1,), device=device).item())
                if td >= ts:
                    td += 1
                old_s = float(flat_x[ts, j].item())
                old_d = float(flat_x[td, j].item())
                if old_s <= thr:
                    continue
                room = mag_cap
                if clip_max is not None:
                    room = min(room, float(clip_max) - old_d)
                if clip_min is not None:
                    room = min(room, old_s - float(clip_min))
                amt = min(old_s, mag_cap, max(room, 0.0))
                if amt <= thr:
                    continue
                flat_x[ts, j] = old_s - amt
                flat_x[td, j] = old_d + amt
                applied += 1
                mass_moved += amt
                tdist_sum += abs(td - ts)
                flow_mat[ts, td] += 1
                src_hist[ts] += 1
                dest_hist[td] += 1
        else:
            g_dest = flat_g.clone()
            g_dest[~dest] = float("-inf")
            t_dst = g_dest.argmax(dim=0)  # [N]

            mass_src = flat_x.clone()
            mass_src[dest] = 0.0
            t_src = mass_src.argmax(dim=0)
            src_mass = mass_src.gather(0, t_src.unsqueeze(0)).squeeze(0)
            g_at_dst = flat_g.gather(0, t_dst.unsqueeze(0)).squeeze(0)
            g_at_src = flat_g.gather(0, t_src.unsqueeze(0)).squeeze(0)
            score = g_at_dst - g_at_src
            score = torch.where(
                src_mass > thr, score, torch.full_like(score, float("-inf"))
            )

            n_cand = int((score > float("-inf")).sum().item())
            ki = int(min(max(k, 0), n_cand))
            if ki <= 0:
                n_reloc.append(0)
                n_xadv.append(0)
                n_sat.append(1)
                mean_tdist.append(0.0)
                relocated_mass.append(0.0)
                continue

            top_idx = torch.topk(score, k=ki, largest=True, sorted=True).indices
            for j in top_idx.tolist():
                ts = int(t_src[j].item())
                td = int(t_dst[j].item())
                if ts == td or bool(dest[ts].item()) or (not bool(dest[td].item())):
                    continue
                old_s = float(flat_x[ts, j].item())
                old_d = float(flat_x[td, j].item())
                if old_s <= thr:
                    continue
                room = mag_cap
                if clip_max is not None:
                    room = min(room, float(clip_max) - old_d)
                if clip_min is not None:
                    room = min(room, old_s - float(clip_min))
                amt = min(old_s, mag_cap, max(room, 0.0))
                if amt <= thr:
                    continue
                flat_x[ts, j] = old_s - amt
                flat_x[td, j] = old_d + amt
                applied += 1
                mass_moved += amt
                tdist_sum += abs(td - ts)
                flow_mat[ts, td] += 1
                src_hist[ts] += 1
                dest_hist[td] += 1

        x_adv[i] = flat_x.reshape(T, C, H, W)
        dcount = int(((x_adv[i] - x0[i]).abs() > thr).sum().item())
        n_reloc.append(applied)
        n_xadv.append(dcount)
        n_sat.append(int(applied < int(k)))
        mean_tdist.append(tdist_sum / max(applied, 1) if mode == "move" else 0.0)
        relocated_mass.append(float(mass_moved))

    stats = {
        "n_selected": n_reloc,
        "n_delta_nonzero": n_reloc,
        "n_xadv_neq_x": n_xadv,
        "n_relocated": n_reloc,
        "k_saturated": n_sat,
        "mean_temporal_distance": mean_tdist,
        "relocated_mass": relocated_mass,
        "n_selected_mean": float(sum(n_reloc) / max(bsz, 1)),
        "n_delta_mean": float(sum(n_reloc) / max(bsz, 1)),
        "n_xadv_mean": float(sum(n_xadv) / max(bsz, 1)),
        "n_relocated_mean": float(sum(n_reloc) / max(bsz, 1)),
        "mean_temporal_distance_mean": float(sum(mean_tdist) / max(bsz, 1)),
        "relocated_mass_mean": float(sum(relocated_mass) / max(bsz, 1)),
        "reloc_mode": mode,
        "dest_policy": policy,
        "flow_matrix": flow_mat,
        "dest_hist": dest_hist,
        "src_hist": src_hist,
    }
    return x_adv, stats


def temporal_relocation_attack(
    net,
    x: torch.Tensor,
    tracker_atk: SpikeHookTracker,
    temporal_mask_1t: torch.Tensor,
    epsilon: float,
    steps: int,
    clip_min: float,
    clip_max: Optional[float],
    fixed_k: int = 0,
    reloc_mode: str = "move",
    dest_policy: str = "band",
    objective: str = "spike_max",
    tw_lambda: float = 1.0,
    tw_gamma: float = 1.0,
    tw_early_cutoff: int = 0,
    reloc_ratio: float = 0.0,
    selector=None,
    selector_enforce: str = "state_aware",
) -> Tuple[torch.Tensor, Dict]:
    """
    Temporal relocation into a dest band, or full-T dest (adaptive / state_aware / random).

    dest_policy=adaptive: SpikeMax grad via victim backward (oracle).
    dest_policy=state_aware: first-layer v^- / tau S_t, victim forward only.
    dest_policy=selector: tiny net on state features, victim forward only.

    Budget:
      - if reloc_ratio > 0: per-sample K_i = max(1, round(reloc_ratio * N_nz_i))
      - else: fixed_k for every sample

    If steps>1, recompute dest scores and apply ceil(K/steps) ops each round
    (total ops capped at K per sample).
    """
    x0 = x.detach()
    bsz, T, C, H, W = x0.shape
    device = x0.device
    dest_t = temporal_mask_1t.to(device=device, dtype=torch.bool).view(T)
    policy = str(dest_policy).lower().strip()
    thr_nz = 1e-8
    active_voxel = [
        int(v) for v in (x0 > thr_nz).reshape(bsz, -1).sum(dim=1).tolist()
    ]
    input_mass = [float(v) for v in x0.reshape(bsz, -1).sum(dim=1).tolist()]

    rho = float(reloc_ratio)
    if rho > 0.0:
        target_ks = [
            max(1, int(round(rho * float(active_voxel[i])))) for i in range(bsz)
        ]
    else:
        if int(fixed_k) <= 0:
            raise ValueError(
                "relocation requires fixed_k>0 or reloc_ratio>0 (active_ratio budget)"
            )
        target_ks = [int(fixed_k)] * bsz

    target_k_mean = float(sum(target_ks) / max(bsz, 1))
    x_cur = x0.clone()
    total_reloc = [0] * bsz
    total_reloc_mass = [0.0] * bsz
    last_exact: Dict = {}
    used_force = 0
    n_forward = 0
    n_backward = 0
    per_round = max(1, int(math.ceil(float(max(target_ks)) / max(int(steps), 1))))
    rmode = str(reloc_mode)
    flow_mat = torch.zeros(T, T, dtype=torch.long)
    dest_hist = torch.zeros(T, dtype=torch.long)
    src_hist = torch.zeros(T, dtype=torch.long)
    t_atk0 = time.perf_counter()
    if policy == "state_aware" or policy == "selector":
        install_plif_v_pre_cache()
    if policy == "selector" and selector is None:
        raise ValueError("dest_policy=selector requires a loaded selector")

    for step_i in range(max(int(steps), 1)):
        remaining = [max(0, target_ks[i] - total_reloc[i]) for i in range(bsz)]
        if all(r <= 0 for r in remaining):
            break

        if policy == "state_aware":
            with torch.no_grad():
                grad = first_layer_state_score(net, x_cur, functional)
            n_forward += 1
        elif policy == "selector":
            with torch.no_grad():
                feat = extract_selector_features(net, x_cur, functional)
                grad = selector.dest_score(feat)
            n_forward += 1
        elif policy == "random":
            grad = torch.zeros_like(x_cur)
        else:
            x_var = x_cur.detach().requires_grad_(True)
            _logits, score, _per = forward_attack_objective(
                net, x_var, tracker_atk, objective=objective, tw_lambda=tw_lambda,
                tw_gamma=tw_gamma, tw_early_cutoff=tw_early_cutoff,
            )
            n_forward += 1
            grad = torch.autograd.grad(
                score, x_var, retain_graph=False, create_graph=False, allow_unused=False
            )[0]
            n_backward += 1
            if grad is None:
                grad = torch.zeros_like(x_var)
                used_force += 1
            else:
                grad = grad.detach()
                if float(grad.abs().max().item()) <= 1e-12:
                    used_force += 1
                    grad = torch.zeros_like(x_var)
                    if policy == "adaptive":
                        for t in range(T):
                            grad[:, t] = float(T - t)
                    else:
                        for t in range(T):
                            if bool(dest_t[t].item()):
                                grad[:, t] = float(T - t)
                            else:
                                grad[:, t] = float(-t)

        x_next = x_cur.clone()
        round_stats_tdist = []
        if policy == "selector":
            enforce_policy = (
                "adaptive" if str(selector_enforce).lower() == "adaptive" else "state_aware"
            )
        else:
            enforce_policy = policy
        for i in range(bsz):
            ki = int(remaining[i])
            if ki <= 0:
                round_stats_tdist.append(0.0)
                continue
            ki = min(ki, per_round)
            xi, st = enforce_exact_k_relocations(
                x_cur[i : i + 1],
                grad[i : i + 1],
                dest_t,
                k=ki,
                epsilon=epsilon,
                clip_min=clip_min,
                clip_max=clip_max,
                reloc_mode=rmode,
                dest_policy=enforce_policy,
            )
            x_next[i] = xi[0]
            total_reloc[i] += int(st["n_relocated"][0])
            total_reloc_mass[i] += float(st.get("relocated_mass", [0.0])[0])
            round_stats_tdist.append(float(st["mean_temporal_distance"][0]))
            if "flow_matrix" in st:
                flow_mat += st["flow_matrix"].cpu()
                dest_hist += st["dest_hist"].cpu()
                src_hist += st["src_hist"].cpu()

        x_cur = x_next.detach()
        n_x = [int(v) for v in _count_mod_per_sample(x_cur, x0).tolist()]
        last_exact = {
            "n_selected": list(total_reloc),
            "n_delta_nonzero": list(total_reloc),
            "n_xadv_neq_x": n_x,
            "n_relocated": list(total_reloc),
            "k_saturated": [int(total_reloc[i] < target_ks[i]) for i in range(bsz)],
            "mean_temporal_distance": round_stats_tdist,
            "n_selected_mean": float(sum(total_reloc) / max(bsz, 1)),
            "n_delta_mean": float(sum(total_reloc) / max(bsz, 1)),
            "n_xadv_mean": float(sum(n_x) / max(bsz, 1)),
            "n_relocated_mean": float(sum(total_reloc) / max(bsz, 1)),
            "mean_temporal_distance_mean": float(sum(round_stats_tdist) / max(bsz, 1)),
        }
        if step_i == 0 and used_force:
            print("WARNING: relocation grad weak/zero; using temporal fallback scores")

    attack_ms = 1000.0 * (time.perf_counter() - t_atk0)
    n_x = [int(v) for v in _count_mod_per_sample(x_cur, x0).tolist()]
    mass_mean = float(sum(total_reloc_mass) / max(bsz, 1))
    nz_mean = float(sum(active_voxel) / max(bsz, 1))
    mx_mean = float(sum(input_mass) / max(bsz, 1))

    def _hist_mean_t(h: torch.Tensor) -> float:
        tot = float(h.sum().item())
        if tot < 1.0:
            return float("nan")
        t_idx = torch.arange(int(h.numel()), dtype=torch.float32)
        return float((t_idx * h.float()).sum().item() / tot)

    mean_t_src = _hist_mean_t(src_hist)
    mean_t_dst = _hist_mean_t(dest_hist)
    print(
        "relocation debug (mean): mode={} dest_policy={} N_ops={:.1f} -> N_xadv(voxels)={:.1f} "
        "(target_k_mean={:.1f}, reloc_ratio={}, steps={}, mean_tdist={:.2f}, "
        "mean_t_src={:.2f}, mean_t_dst={:.2f}, "
        "active_nz={:.1f}, K/nz={:.3f}%, reloc_mass={:.2f}, mass_ratio={:.3f}%, "
        "n_forward={}, n_backward={}, attack_ms={:.1f})".format(
            rmode,
            policy,
            float(sum(total_reloc) / max(bsz, 1)),
            float(sum(n_x) / max(bsz, 1)),
            target_k_mean,
            rho if rho > 0 else "fixed",
            int(steps),
            float(last_exact.get("mean_temporal_distance_mean", 0.0)),
            mean_t_src,
            mean_t_dst,
            nz_mean,
            100.0 * safe_div(target_k_mean, nz_mean),
            mass_mean,
            100.0 * safe_div(mass_mean, mx_mean),
            n_forward,
            n_backward,
            attack_ms,
        )
    )

    if policy in _FULL_T_DEST:
        editable = (x0 > 0).float()
    else:
        editable = (
            dest_t.float().view(1, T, 1, 1, 1)
            if rmode == "inject"
            else ((~dest_t).float().view(1, T, 1, 1, 1) * (x0 > 0).float())
        )
    stats = {
        "target_k": int(round(target_k_mean)),
        "target_ks": list(target_ks),
        "target_k_mean": target_k_mean,
        "reloc_ratio": float(rho),
        "fixed_k": int(fixed_k),
        "actual_k_mean": float(sum(total_reloc) / max(bsz, 1)),
        "editable_mean": float(editable.reshape(bsz, -1).sum(dim=1).mean().item()),
        "budget_saturated_frac": float(sum(last_exact["k_saturated"]) / max(bsz, 1)),
        "last_score": 0.0,
        "actual_ks": list(total_reloc),
        "delta_max": float((x_cur - x0).abs().max().item()),
        "used_force_steps": used_force,
        "n_selected": list(total_reloc),
        "n_delta_pgd": list(total_reloc),
        "n_xadv": n_x,
        "n_relocated": list(total_reloc),
        "n_selected_mean": float(sum(total_reloc) / max(bsz, 1)),
        "n_delta_pgd_mean": float(sum(total_reloc) / max(bsz, 1)),
        "n_xadv_mean": float(sum(n_x) / max(bsz, 1)),
        "n_relocated_mean": float(sum(total_reloc) / max(bsz, 1)),
        "mean_temporal_distance_mean": float(
            last_exact.get("mean_temporal_distance_mean", 0.0)
        ),
        "active_voxel_count": list(active_voxel),
        "total_input_mass": list(input_mass),
        "relocated_mass": list(total_reloc_mass),
        "active_voxel_count_mean": nz_mean,
        "total_input_mass_mean": mx_mean,
        "relocated_mass_mean": mass_mean,
        "relocation_voxel_ratio_percent_mean": 100.0 * safe_div(target_k_mean, nz_mean),
        "relocation_mass_ratio_percent_mean": 100.0 * safe_div(mass_mean, mx_mean),
        "attack_mode": "relocation",
        "reloc_mode": rmode,
        "dest_policy": policy,
        "selector_enforce": str(selector_enforce) if policy == "selector" else "",
        "objective": str(objective),
        "tw_lambda": float(tw_lambda),
        "tw_gamma": float(tw_gamma),
        "tw_early_cutoff": int(tw_early_cutoff),
        "flow_matrix": flow_mat,
        "dest_hist": dest_hist,
        "src_hist": src_hist,
        "n_forward": int(n_forward),
        "n_backward": int(n_backward),
        "attack_ms": float(attack_ms),
    }
    return x_cur.detach(), stats


def band_dense_attack(
    net,
    x: torch.Tensor,
    tracker_atk: SpikeHookTracker,
    temporal_mask_1t: torch.Tensor,
    epsilon: float,
    step_size: float,
    steps: int,
    support_only: bool,
    clip_min: float,
    clip_max: Optional[float],
    objective: str = "spike_max",
    tw_lambda: float = 1.0,
    tw_gamma: float = 1.0,
    tw_early_cutoff: int = 0,
) -> Tuple[torch.Tensor, Dict]:
    """
    SpikeAttack-style iterative sign ascent on the chosen objective, but ONLY
    inside the temporal band (or all timesteps if mask is full). No L0 top-k.
    """
    x0 = x.detach()
    bsz, T, C, H, W = x0.shape
    device = x0.device
    tmask = (
        temporal_mask_1t.to(device=device, dtype=torch.bool)
        .expand(bsz, T, C, H, W)
        .clone()
    )
    if support_only:
        editable = tmask & (x0 > 0)
        empty = ~editable.reshape(bsz, -1).any(dim=1)
        if empty.any():
            editable = editable.clone()
            editable[empty] = tmask[empty]
    else:
        editable = tmask.clone()

    if not bool(editable.any().item()):
        raise RuntimeError("band_dense editable mask is empty")

    delta = torch.zeros_like(x0)
    last_score = 0.0
    used_force = 0
    for step_i in range(max(int(steps), 1)):
        x_cur = (x0 + delta).detach().requires_grad_(True)
        _logits, score, _per = forward_attack_objective(
            net, x_cur, tracker_atk, objective=objective, tw_lambda=tw_lambda,
            tw_gamma=tw_gamma, tw_early_cutoff=tw_early_cutoff,
        )
        last_score = float(score.detach().item())
        grad = torch.autograd.grad(
            score, x_cur, retain_graph=False, create_graph=False, allow_unused=False
        )[0]
        if grad is None:
            grad = torch.zeros_like(x_cur)
            used_force += 1
        else:
            grad = grad.detach()
            if float(grad.abs().max().item()) <= 1e-12:
                used_force += 1

        step_dir = torch.sign(grad)
        step_dir = torch.where(step_dir == 0, torch.ones_like(step_dir), step_dir)
        if support_only:
            step_dir = torch.ones_like(step_dir)

        delta = delta + float(step_size) * step_dir * editable.float()
        delta = torch.clamp(delta, min=-float(epsilon), max=float(epsilon))
        delta = torch.where(editable, delta, torch.zeros_like(delta))

        x_tmp = x0 + delta
        x_tmp = project_linf_box(x_tmp, x0, epsilon, clip_min, clip_max)
        if support_only:
            x_tmp = project_support_only(x_tmp, x0, clip_min, clip_max)
        x_tmp = torch.where(tmask, x_tmp, x0)
        delta = x_tmp - x0
        if step_i == 0 and used_force:
            print("WARNING: band_dense grad ~0; steps still applied with sign fallback")

    x_adv = x0 + delta
    n_x = [int(v) for v in _count_mod_per_sample(x_adv, x0).tolist()]
    edit_counts = editable.reshape(bsz, -1).sum(dim=1)
    print(
        "band_dense debug (mean): obj={} gamma={} cutoff={} N_xadv={:.1f} "
        "editable={:.1f} delta_max={:.4g} (eps={}, steps={}, support_only={})".format(
            objective,
            tw_gamma,
            tw_early_cutoff,
            float(sum(n_x) / max(bsz, 1)),
            float(edit_counts.float().mean().item()),
            float(delta.abs().max().item()),
            epsilon,
            int(steps),
            int(support_only),
        )
    )
    stats = {
        "target_k": int(edit_counts.max().item()),
        "fixed_k": 0,
        "actual_k_mean": float(sum(n_x) / max(bsz, 1)),
        "editable_mean": float(edit_counts.float().mean().item()),
        "budget_saturated_frac": 0.0,
        "last_score": last_score,
        "actual_ks": n_x,
        "delta_max": float(delta.abs().max().item()),
        "used_force_steps": used_force,
        "n_selected": [int(v) for v in edit_counts.tolist()],
        "n_delta_pgd": n_x,
        "n_xadv": n_x,
        "n_relocated": [0] * bsz,
        "n_selected_mean": float(edit_counts.float().mean().item()),
        "n_delta_pgd_mean": float(sum(n_x) / max(bsz, 1)),
        "n_xadv_mean": float(sum(n_x) / max(bsz, 1)),
        "n_relocated_mean": 0.0,
        "mean_temporal_distance_mean": 0.0,
        "attack_mode": "band_dense",
        "objective": str(objective),
        "tw_lambda": float(tw_lambda),
        "tw_gamma": float(tw_gamma),
        "tw_early_cutoff": int(tw_early_cutoff),
    }
    return x_adv.detach(), stats


def temporal_sparse_attack(
    net,
    x: torch.Tensor,
    tracker_atk: SpikeHookTracker,
    temporal_mask_1t: torch.Tensor,
    sparse_ratio: float,
    epsilon: float,
    step_size: float,
    steps: int,
    support_only: bool,
    clip_min: float,
    clip_max: Optional[float],
    fixed_k: int = 0,
    objective: str = "spike_max",
    tw_lambda: float = 1.0,
    tw_gamma: float = 1.0,
    tw_early_cutoff: int = 0,
) -> Tuple[torch.Tensor, Dict]:
    """
    Iterative sparse ascent on chosen objective with temporal (+ optional support) mask.
    If fixed_k>0, finishes with hard exact-k modifications per sample.
    Returns x_adv [B,T,C,H,W] and stats dict.
    """
    x0 = x.detach()
    bsz, T, C, H, W = x0.shape
    device = x0.device
    tmask = (
        temporal_mask_1t.to(device=device, dtype=torch.bool)
        .expand(bsz, T, C, H, W)
        .clone()
    )
    if support_only:
        support = x0 > 0
        editable = tmask & support
        empty = ~editable.reshape(bsz, -1).any(dim=1)
        if empty.any():
            editable = editable.clone()
            editable[empty] = tmask[empty]
    else:
        editable = tmask.clone()

    if not bool(editable.any().item()):
        raise RuntimeError("editable mask is empty; cannot run temporal sparse attack")

    full_n = int(T * C * H * W)
    if int(fixed_k) > 0:
        target_k = int(fixed_k)
    else:
        target_k = max(1, int(math.ceil(float(sparse_ratio) * full_n)))
    edit_counts = editable.reshape(bsz, -1).sum(dim=1)
    actual_ks = [int(min(target_k, int(edit_counts[i].item()))) for i in range(bsz)]
    saturated = [int(edit_counts[i].item()) < target_k for i in range(bsz)]

    delta = torch.zeros_like(x0)
    last_score = 0.0
    used_force = 0
    last_grad = torch.zeros_like(x0)
    last_step_mask = torch.zeros_like(editable)

    for step_i in range(int(steps)):
        x_cur = (x0 + delta).detach().requires_grad_(True)
        _logits, score, _per = forward_attack_objective(
            net, x_cur, tracker_atk, objective=objective, tw_lambda=tw_lambda,
            tw_gamma=tw_gamma, tw_early_cutoff=tw_early_cutoff,
        )
        last_score = float(score.detach().item())
        grad = torch.autograd.grad(
            score, x_cur, retain_graph=False, create_graph=False, allow_unused=False
        )[0]
        if grad is None:
            grad = torch.zeros_like(x_cur)
        else:
            grad = grad.detach()
        last_grad = grad

        scores = grad.abs()
        scores = torch.where(editable, scores, torch.full_like(scores, -1.0))
        gmax = float(torch.where(editable, scores, torch.zeros_like(scores)).max().item())

        step_mask = torch.zeros_like(editable)
        flat_scores = scores.reshape(bsz, -1)
        for i in range(bsz):
            ki = actual_ks[i]
            m = _topk_mask_1d(flat_scores[i], ki).reshape(T, C, H, W)
            step_mask[i] = m & editable[i]
        last_step_mask = step_mask

        if gmax <= 1e-12:
            used_force += 1
            step_mask = torch.zeros_like(editable)
            flat_edit = editable.reshape(bsz, -1)
            for i in range(bsz):
                ki = max(1, actual_ks[i])
                idx = torch.nonzero(flat_edit[i], as_tuple=False).view(-1)
                if idx.numel() == 0:
                    continue
                stride = max(1, idx.numel() // ki)
                take = idx[::stride][:ki]
                if take.numel() < ki:
                    extra = idx[: ki - take.numel()]
                    take = torch.unique(torch.cat([take, extra]))[:ki]
                row = torch.zeros_like(flat_edit[i], dtype=torch.bool)
                row[take] = True
                step_mask[i] = row.reshape(T, C, H, W)
            last_step_mask = step_mask
            step_dir = torch.ones_like(x0) if support_only else torch.where(
                torch.rand_like(x0) > 0.5, torch.ones_like(x0), -torch.ones_like(x0)
            )
            if step_i == 0:
                print(
                    "WARNING: input grad ~0 (gmax={:.3g}); using fallback step".format(gmax)
                )
        else:
            step_dir = torch.sign(grad)
            if support_only:
                step_dir = torch.ones_like(step_dir)  # strengthen-only ascent
            else:
                step_dir = torch.where(step_dir == 0, torch.ones_like(step_dir), step_dir)

        delta = delta + float(step_size) * step_dir * step_mask.float()
        delta = torch.clamp(delta, min=-float(epsilon), max=float(epsilon))
        delta = torch.where(editable, delta, torch.zeros_like(delta))

        # soft L0 keep top-k during PGD
        new_delta = torch.zeros_like(delta)
        dflat = delta.reshape(bsz, -1)
        eflat = editable.reshape(bsz, -1)
        for i in range(bsz):
            ki = actual_ks[i]
            mag = torch.where(eflat[i], dflat[i].abs(), torch.zeros_like(dflat[i]))
            keep = _topk_mask_1d(mag, ki) & eflat[i]
            new_delta[i] = (dflat[i] * keep.float()).reshape(T, C, H, W)
        delta = new_delta

        x_tmp = x0 + delta
        x_tmp = project_linf_box(x_tmp, x0, epsilon, clip_min, clip_max)
        if support_only:
            x_tmp = project_support_only(x_tmp, x0, clip_min, clip_max)
        x_tmp = torch.where(tmask, x_tmp, x0)
        delta = x_tmp - x0

    # Debug: after PGD, before exact-k
    n_sel_pgd = [int(last_step_mask[i].sum().item()) for i in range(bsz)]
    n_delta_pgd = _count_mod_per_sample(x0 + delta, x0).tolist()
    n_delta_pgd = [int(v) for v in n_delta_pgd]

    # Rank for exact-k: prefer |grad|, fallback |delta|
    rank = last_grad.abs()
    rank = torch.where(rank > 0, rank, delta.abs())
    signed = last_grad if not support_only else torch.ones_like(last_grad)

    if int(fixed_k) > 0:
        x_adv, exact_stats = enforce_exact_k_modifications(
            x0,
            rank_scores=rank,
            signed_dir=signed,
            editable=editable,
            k=target_k,
            epsilon=epsilon,
            clip_min=clip_min,
            clip_max=clip_max,
            support_only=support_only,
        )
        x_adv = torch.where(tmask, x_adv, x0)
    else:
        # legacy soft path final L0
        x_adv = x0 + delta
        x_adv = project_linf_box(x_adv, x0, epsilon, clip_min, clip_max)
        if support_only:
            x_adv = project_support_only(x_adv, x0, clip_min, clip_max)
        x_adv = torch.where(tmask, x_adv, x0)
        new_delta = torch.zeros_like(delta)
        dflat = (x_adv - x0).reshape(bsz, -1)
        eflat = editable.reshape(bsz, -1)
        for i in range(bsz):
            ki = actual_ks[i]
            mag = torch.where(eflat[i], dflat[i].abs(), torch.zeros_like(dflat[i]))
            keep = _topk_mask_1d(mag, ki) & eflat[i]
            new_delta[i] = (dflat[i] * keep.float()).reshape(T, C, H, W)
        x_adv = x0 + new_delta
        if clip_min is not None:
            x_adv = torch.clamp(x_adv, min=clip_min)
        if clip_max is not None:
            x_adv = torch.clamp(x_adv, max=clip_max)
        x_adv = torch.where(tmask, x_adv, x0)
        n_x = _count_mod_per_sample(x_adv, x0)
        exact_stats = {
            "n_selected": n_sel_pgd,
            "n_delta_nonzero": n_delta_pgd,
            "n_xadv_neq_x": [int(v) for v in n_x.tolist()],
            "k_saturated": saturated,
            "n_selected_mean": float(sum(n_sel_pgd) / max(bsz, 1)),
            "n_delta_mean": float(sum(n_delta_pgd) / max(bsz, 1)),
            "n_xadv_mean": float(n_x.float().mean().item()),
        }

    # Pipeline log: N_selected -> N_delta(after PGD) -> N_xadv(final)
    print(
        "exact-k debug (mean): N_selected={:.1f} -> N_delta(pgd)={:.1f} -> N_xadv={:.1f} "
        "(target_k={}, fixed_k={})".format(
            exact_stats["n_selected_mean"],
            float(sum(n_delta_pgd) / max(bsz, 1)),
            exact_stats["n_xadv_mean"],
            target_k,
            int(fixed_k),
        )
    )
    for i in range(min(bsz, 4)):
        print(
            "  sample{}: {} -> {} -> {} (editable={})".format(
                i,
                exact_stats["n_selected"][i] if int(fixed_k) > 0 else n_sel_pgd[i],
                n_delta_pgd[i],
                exact_stats["n_xadv_neq_x"][i],
                int(edit_counts[i].item()),
            )
        )

    delta_max = float((x_adv - x0).abs().max().item())
    stats = {
        "target_k": target_k,
        "fixed_k": int(fixed_k),
        "actual_k_mean": exact_stats["n_xadv_mean"],
        "editable_mean": float(edit_counts.float().mean().item()),
        "budget_saturated_frac": float(sum(exact_stats["k_saturated"]) / max(bsz, 1)),
        "last_score": last_score,
        "actual_ks": exact_stats["n_xadv_neq_x"],
        "delta_max": delta_max,
        "used_force_steps": used_force,
        "n_selected": exact_stats["n_selected"],
        "n_delta_pgd": n_delta_pgd,
        "n_xadv": exact_stats["n_xadv_neq_x"],
        "n_selected_mean": exact_stats["n_selected_mean"],
        "n_delta_pgd_mean": float(sum(n_delta_pgd) / max(bsz, 1)),
        "n_xadv_mean": exact_stats["n_xadv_mean"],
    }
    return x_adv.detach(), stats


def assert_temporal_restriction(x, x_adv, selected: Sequence[int], mode: str, atol: float = 1e-6):
    delta = (x_adv - x).abs()
    bsz, T = delta.shape[0], delta.shape[1]
    selected_set = set(int(i) for i in selected)
    for t in range(T):
        mod = float(delta[:, t].reshape(bsz, -1).sum().item())
        if t not in selected_set and mod > atol:
            raise AssertionError(
                "temporal_mode={} timestep {} has modified mass {:.6g} (must be 0)".format(
                    mode, t, mod
                )
            )
    if mode == "random":
        pass
    print("OK temporal restriction for mode={} selected={}".format(mode, list(selected)))


def assert_relocation_constraints(
    x, x_adv, selected: Sequence[int], atol: float = 1e-6, reloc_mode: str = "move"
):
    """
    move: outside dest only decreases; inside only increases.
    inject: outside unchanged; inside only increases.
    """
    delta = x_adv - x
    selected_set = set(int(i) for i in selected)
    T = delta.shape[1]
    mode = str(reloc_mode)
    for t in range(T):
        d = delta[:, t]
        if t in selected_set:
            if float(d.min().item()) < -atol:
                raise AssertionError(
                    "reloc({}) dest t={} has decreases (min={:.6g})".format(
                        mode, t, float(d.min().item())
                    )
                )
        else:
            if mode == "inject":
                if float(d.abs().max().item()) > atol:
                    raise AssertionError(
                        "inject source t={} changed (maxabs={:.6g})".format(
                            t, float(d.abs().max().item())
                        )
                    )
            else:
                if float(d.max().item()) > atol:
                    raise AssertionError(
                        "relocation source t={} has increases (max={:.6g})".format(
                            t, float(d.max().item())
                        )
                    )
    print("OK relocation constraints mode={} selected={}".format(mode, list(selected)))


def assert_adaptive_move_constraints(x, x_adv, atol: float = 1e-4):
    """Adaptive move: per-spatial mass approximately conserved; no inventing mass."""
    mass0 = x.sum(dim=1)
    mass1 = x_adv.sum(dim=1)
    diff = (mass1 - mass0).abs().max().item()
    if float(diff) > float(atol):
        raise AssertionError(
            "adaptive move mass not conserved: max |sum_t xadv - sum_t x|={:.6g}".format(
                float(diff)
            )
        )
    print("OK adaptive move mass conservation (maxabs={:.6g})".format(float(diff)))


def modified_counts(x, x_adv, thr: float = 1e-8):
    diff = (x_adv - x).abs() > thr
    bsz, T = diff.shape[0], diff.shape[1]
    per_sample = diff.reshape(bsz, -1).sum(dim=1).float()
    per_t = diff.reshape(bsz, T, -1).sum(dim=2).float().mean(dim=0)  # [T] mean over batch
    return float(per_sample.mean().item()), per_t.detach().cpu().tolist(), int(x[0].numel()), per_sample.detach()


def safe_div(a, b, default=0.0):
    if b is None or abs(float(b)) < 1e-12:
        return default
    return float(a) / float(b)


def main():
    global functional
    args = parse_args()
    support_only = bool(args.support_only) and (not args.no_support_only)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    plif_root = _resolve_plif_root(args.plif_root)
    functional = _setup_plif_imports(plif_root)
    device = torch.device(args.device)

    print("attack_script_rev: 2026-09-10-state-aware-st-v1")
    print("plif_root:", plif_root)
    print("checkpoint:", args.checkpoint)
    print("data_root:", args.data_root)
    print("attack_mode:", args.attack_mode)
    print("objective:", args.objective)
    print("tw_lambda:", args.tw_lambda)
    print("tw_gamma:", args.tw_gamma)
    print("tw_early_cutoff:", args.tw_early_cutoff)
    if args.attack_mode == "relocation":
        print("reloc_mode:", args.reloc_mode)
        print("dest_policy:", args.dest_policy)
        if args.dest_policy == "selector":
            print("selector_enforce:", args.selector_enforce)

    # Resolve equal-effective budget
    budget_mode = str(args.budget_mode)
    effective_k = int(args.effective_k)
    reloc_ratio_arg = float(getattr(args, "reloc_ratio", 0.0) or 0.0)
    if int(args.fixed_k) > 0:
        budget_mode = "effective_count"
        effective_k = int(args.fixed_k)
    if reloc_ratio_arg > 0 and budget_mode != "active_ratio":
        # Convenience: --reloc_ratio alone implies active_ratio mode for relocation
        if args.attack_mode == "relocation":
            budget_mode = "active_ratio"
            print(
                "NOTE: --reloc_ratio>0 -> budget_mode=active_ratio "
                "(K_i = round(rho * N_nz,i))"
            )
    fixed_k_arg = effective_k if budget_mode == "effective_count" else 0
    if args.attack_mode == "relocation":
        if budget_mode == "active_ratio":
            if reloc_ratio_arg <= 0:
                raise SystemExit(
                    "budget_mode=active_ratio requires --reloc_ratio > 0 "
                    "(e.g. 0.01 / 0.04 / 0.08)"
                )
            fixed_k_arg = 0
        elif fixed_k_arg <= 0:
            raise SystemExit(
                "relocation requires --budget_mode effective_count --effective_k K "
                "OR --budget_mode active_ratio --reloc_ratio R"
            )
    if (
        args.attack_mode == "relocation"
        and args.reloc_mode == "move"
        and args.dest_policy == "band"
        and args.temporal_mode == "all"
    ):
        raise SystemExit(
            "band move-relocation needs a destination band; "
            "use early/middle/late/random, or --dest_policy adaptive / state_aware / random"
        )
    if args.attack_mode == "relocation" and args.dest_policy in _FULL_T_DEST:
        if args.reloc_mode != "move":
            raise SystemExit(
                "dest_policy={} currently requires --reloc_mode move".format(
                    args.dest_policy
                )
            )
        if args.temporal_mode != "all":
            print(
                "NOTE: dest_policy={} ignores temporal band; "
                "forcing temporal_mode=all for logging".format(args.dest_policy)
            )
            args.temporal_mode = "all"
    if args.attack_mode == "relocation" and args.dest_policy == "selector":
        if not str(getattr(args, "selector_ckpt", "") or "").strip():
            raise SystemExit("dest_policy=selector requires --selector_ckpt")
        if not os.path.isfile(args.selector_ckpt):
            raise SystemExit("selector_ckpt not found: {}".format(args.selector_ckpt))
    if args.attack_mode == "band_dense":
        # ignore sparse exact-k; full band PGD
        fixed_k_arg = 0
        budget_mode = "band_dense"
    print(
        "budget_mode={} effective_k={} reloc_ratio={} (fixed_k_arg={}) sparse_ratio={}".format(
            budget_mode,
            effective_k,
            reloc_ratio_arg,
            fixed_k_arg,
            args.sparse_ratio,
        )
    )

    use_plif = bool(args.use_plif) and (not args.no_use_plif)
    use_max_pool = bool(args.use_max_pool) and (not args.no_use_max_pool)

    net, meta = load_plif_ckpt(
        args.checkpoint,
        device,
        plif_root,
        T=int(args.T),
        channels=int(args.channels),
        number_layer=int(args.number_layer),
        init_tau=float(args.init_tau),
        use_plif=use_plif,
        use_max_pool=use_max_pool,
        detach_reset=bool(args.detach_reset),
        dataset=args.dataset,
    )
    if hasattr(net, "max_test_accuracy"):
        print("ckpt max_test_accuracy:", getattr(net, "max_test_accuracy", None))
    if "max_test_accuracy" in meta:
        print("meta max_test_accuracy:", meta.get("max_test_accuracy"))

    T_arg = int(args.T)
    T_net = int(getattr(net, "T", T_arg))
    if T_net != T_arg:
        print("Warning: --T={} but net.T={}; using net.T for masks/hooks".format(T_arg, T_net))
    T = T_net

    modules = find_spiking_modules(net)
    if not modules:
        raise RuntimeError("No PLIF/LIF modules found on net")
    print("spiking modules:", [n for n, _ in modules])
    print("dataset:", args.dataset)
    print("eval_split:", args.eval_split)
    selector_net = None
    if (
        args.attack_mode == "relocation"
        and args.dest_policy == "selector"
        and not args.validate_only
    ):
        selector_net = load_selector(args.selector_ckpt, device)
        print("loaded selector:", args.selector_ckpt)

    loader = make_dataset_loader(
        args.dataset,
        args.data_root,
        args.batch_size,
        T=T_arg,
        split_by=args.split_by,
        normalization=args.normalization,
        train=(args.eval_split == "train"),
        balanced_per_class=int(args.balanced_per_class),
        balanced_seed=int(args.seed),
    )

    if args.input_scale_only:
        thr_nz = 1e-8
        nz_vals = []
        mass_vals = []
        for bi, batch in enumerate(loader):
            if bi >= int(args.num_batches):
                break
            x, _y = batch[0], batch[1]
            x = _ensure_btnchw(x.to(device).float(), T)
            bs = int(x.shape[0])
            nz = (x > thr_nz).reshape(bs, -1).sum(dim=1)
            mass = x.reshape(bs, -1).sum(dim=1)
            nz_vals.extend(int(v) for v in nz.tolist())
            mass_vals.extend(float(v) for v in mass.tolist())
            print(
                "batch{} n={} active_nz mean={:.1f} mass mean={:.2f}".format(
                    bi, bs, float(nz.float().mean().item()), float(mass.mean().item())
                )
            )
        if not nz_vals:
            raise SystemExit("input_scale_only: no samples")
        nz_mean = float(sum(nz_vals) / len(nz_vals))
        mx_mean = float(sum(mass_vals) / len(mass_vals))
        ks = [int(x.strip()) for x in str(args.scale_ks).split(",") if x.strip()]
        ratios = [
            float(x.strip())
            for x in str(getattr(args, "scale_ratios", "") or "").split(",")
            if x.strip()
        ]
        print("--- input scale (n={}) ---".format(len(nz_vals)))
        print("active_voxel_count mean={:.2f}  min={}  max={}".format(
            nz_mean, min(nz_vals), max(nz_vals)
        ))
        print("total_input_mass mean={:.4f}  min={:.4f}  max={:.4f}".format(
            mx_mean, min(mass_vals), max(mass_vals)
        ))
        rows = []
        for k in ks:
            r = 100.0 * safe_div(float(k), nz_mean)
            print("K={:>6d}  relocation_voxel_ratio (K/N_nz) = {:.4f}%".format(k, r))
            rows.append(
                {
                    "budget_kind": "fixed_k",
                    "K": k,
                    "reloc_ratio": "",
                    "K_mean": float(k),
                    "n_samples": len(nz_vals),
                    "active_voxel_count_mean": nz_mean,
                    "active_voxel_count_min": min(nz_vals),
                    "active_voxel_count_max": max(nz_vals),
                    "total_input_mass_mean": mx_mean,
                    "relocation_voxel_ratio_percent": r,
                    "note": "mass ratio needs full attack (relocated_mass); "
                    "this is K/active-voxel only",
                }
            )
        for rho in ratios:
            k_per = [max(1, int(round(rho * float(nz)))) for nz in nz_vals]
            k_mean = float(sum(k_per) / max(len(k_per), 1))
            r = 100.0 * float(rho)
            print(
                "rho={:.4f}  K_i=round(rho*N_nz,i) mean={:.1f}  "
                "nominal_ratio={:.4f}%".format(rho, k_mean, r)
            )
            rows.append(
                {
                    "budget_kind": "active_ratio",
                    "K": "",
                    "reloc_ratio": rho,
                    "K_mean": k_mean,
                    "n_samples": len(nz_vals),
                    "active_voxel_count_mean": nz_mean,
                    "active_voxel_count_min": min(nz_vals),
                    "active_voxel_count_max": max(nz_vals),
                    "total_input_mass_mean": mx_mean,
                    "relocation_voxel_ratio_percent": r,
                    "note": "per-sample K_i; reported K_mean over samples",
                }
            )
        if not rows:
            raise SystemExit("input_scale_only: provide --scale_ks and/or --scale_ratios")
        out_csv = args.output_csv
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for row in rows:
                w.writerow(row)
        print("wrote", out_csv)
        print(
            "NOTE: call this 'relocation-to-active-voxel ratio', not raw-event %."
        )
        return

    selected = get_temporal_indices(
        T, args.temporal_mode, window_size=args.temporal_window_size, seed=args.seed
    )
    if args.temporal_mode == "random":
        w = len(selected)
        # window size for random should match configured width
        from temporal_mask import default_window_size

        expect_w = default_window_size(T, args.temporal_window_size)
        if w != expect_w:
            raise AssertionError("random window len {} != expected {}".format(w, expect_w))
    print("temporal_mode={} selected_timesteps={}".format(args.temporal_mode, selected))
    tmask = build_temporal_mask(T, selected, device=device)

    tracker_eval = SpikeHookTracker(modules, detach=True)
    tracker_atk = SpikeHookTracker(modules, detach=False)

    # Accumulators
    tot_c = tot_a = 0
    sp_c = sp_a = 0.0
    n = 0
    mod_sum = 0.0
    elems = None
    target_k_ref = None
    editable_sum = 0.0
    sat_sum = 0.0
    batches_done = 0
    clean_t_acc = None
    adv_t_acc = None
    mod_t_acc = None

    summary_rows = []
    timestep_rows = []
    sample_rows = []
    global_sample_id = 0
    flow_accum = None
    dest_hist_accum = None
    src_hist_accum = None
    fwd_sum = 0
    bwd_sum = 0
    atk_ms_sum = 0.0

    for bi, batch in enumerate(loader):
        if bi >= int(args.num_batches):
            break
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            x, y = batch[0], batch[1]
        else:
            raise ValueError("unexpected batch format")
        x = _ensure_btnchw(x.to(device).float(), T)
        y = y.to(device)

        assert x.ndim == 5, x.shape
        assert x.shape[1] == T, "T mismatch: x {} vs T={}".format(tuple(x.shape), T)
        assert x.shape[2] == 2, "expected 2 polarity channels, got {}".format(x.shape[2])
        print(
            "batch{} input shape={} min={:.4f} max={:.4f}".format(
                bi, tuple(x.shape), float(x.min()), float(x.max())
            )
        )

        if bi == 0:
            verify_hook_timestep_alignment(net, x[:1], tracker_eval, T)

        clip_max = resolve_clip_max(args.clip_max, x)

        clean_ok, clean_sp, bs, clean_t, clean_sp_ps, clean_ok_ps = eval_batch_detailed(
            net, x, y, tracker_eval
        )
        if args.validate_only:
            tot_c += clean_ok
            sp_c += clean_sp
            n += bs
            batches_done += 1
            print(
                "validate batch{} clean_acc={:.4f} clean_spikes={:.1f}".format(
                    bi, clean_ok / bs, clean_sp
                )
            )
            continue

        with torch.enable_grad():
            if args.attack_mode == "relocation":
                x_adv, atk_stats = temporal_relocation_attack(
                    net,
                    x,
                    tracker_atk,
                    tmask,
                    epsilon=args.epsilon,
                    steps=args.steps,
                    clip_min=args.clip_min,
                    clip_max=clip_max,
                    fixed_k=fixed_k_arg,
                    reloc_mode=args.reloc_mode,
                    dest_policy=args.dest_policy,
                    objective=args.objective,
                    tw_lambda=args.tw_lambda,
                    tw_gamma=args.tw_gamma,
                    tw_early_cutoff=args.tw_early_cutoff,
                    reloc_ratio=(
                        reloc_ratio_arg if budget_mode == "active_ratio" else 0.0
                    ),
                    selector=selector_net,
                    selector_enforce=str(getattr(args, "selector_enforce", "state_aware")),
                )
                if "flow_matrix" in atk_stats:
                    if flow_accum is None:
                        flow_accum = atk_stats["flow_matrix"].clone()
                        dest_hist_accum = atk_stats["dest_hist"].clone()
                        src_hist_accum = atk_stats["src_hist"].clone()
                    else:
                        flow_accum += atk_stats["flow_matrix"]
                        dest_hist_accum += atk_stats["dest_hist"]
                        src_hist_accum += atk_stats["src_hist"]
            elif args.attack_mode == "band_dense":
                x_adv, atk_stats = band_dense_attack(
                    net,
                    x,
                    tracker_atk,
                    tmask,
                    epsilon=args.epsilon,
                    step_size=args.step_size,
                    steps=args.steps,
                    support_only=support_only,
                    clip_min=args.clip_min,
                    clip_max=clip_max,
                    objective=args.objective,
                    tw_lambda=args.tw_lambda,
                    tw_gamma=args.tw_gamma,
                    tw_early_cutoff=args.tw_early_cutoff,
                )
            else:
                x_adv, atk_stats = temporal_sparse_attack(
                    net,
                    x,
                    tracker_atk,
                    tmask,
                    sparse_ratio=args.sparse_ratio,
                    epsilon=args.epsilon,
                    step_size=args.step_size,
                    steps=args.steps,
                    support_only=support_only,
                    clip_min=args.clip_min,
                    clip_max=clip_max,
                    fixed_k=fixed_k_arg,
                    objective=args.objective,
                    tw_lambda=args.tw_lambda,
                    tw_gamma=args.tw_gamma,
                    tw_early_cutoff=args.tw_early_cutoff,
                )
                atk_stats["attack_mode"] = "amplitude"
                atk_stats["n_relocated"] = [0] * x.shape[0]
                atk_stats["n_relocated_mean"] = 0.0
                atk_stats["mean_temporal_distance_mean"] = 0.0
                atk_stats["objective"] = args.objective
                atk_stats["tw_lambda"] = float(args.tw_lambda)

        if args.attack_mode == "relocation":
            if args.dest_policy in _FULL_T_DEST:
                assert_adaptive_move_constraints(x, x_adv)
            else:
                assert_relocation_constraints(
                    x, x_adv, selected, reloc_mode=args.reloc_mode
                )
        else:
            assert_temporal_restriction(x, x_adv, selected, args.temporal_mode)

        adv_ok, adv_sp, _, adv_t, adv_sp_ps, adv_ok_ps = eval_batch_detailed(
            net, x_adv, y, tracker_eval
        )
        mod_mean, mod_t, full_n, mod_ps = modified_counts(x, x_adv)
        if elems is None:
            elems = full_n
        if target_k_ref is None:
            target_k_ref = atk_stats["target_k"]

        spike_delta = adv_sp - clean_sp
        spike_inc = 100.0 * safe_div(spike_delta, clean_sp)
        mod_ratio = 100.0 * safe_div(mod_mean, full_n)
        eff_a = safe_div(spike_delta, mod_mean)
        eff_b = safe_div(spike_inc, mod_ratio)

        tot_c += clean_ok
        tot_a += adv_ok
        sp_c += clean_sp
        sp_a += adv_sp
        n += bs
        mod_sum += mod_mean * bs
        editable_sum += atk_stats["editable_mean"] * bs
        sat_sum += atk_stats["budget_saturated_frac"] * bs
        fwd_sum += int(atk_stats.get("n_forward", 0))
        bwd_sum += int(atk_stats.get("n_backward", 0))
        atk_ms_sum += float(atk_stats.get("attack_ms", 0.0))
        batches_done += 1

        if clean_t_acc is None:
            clean_t_acc = [0.0] * T
            adv_t_acc = [0.0] * T
            mod_t_acc = [0.0] * T
        for t in range(T):
            clean_t_acc[t] += clean_t[t] if t < len(clean_t) else 0.0
            adv_t_acc[t] += adv_t[t] if t < len(adv_t) else 0.0
            mod_t_acc[t] += mod_t[t] if t < len(mod_t) else 0.0

        n_sel = atk_stats.get("n_selected", [0] * bs)
        n_dlt = atk_stats.get("n_delta_pgd", [0] * bs)
        n_xdv = atk_stats.get("n_xadv", [int(v) for v in mod_ps.tolist()])
        n_rel = atk_stats.get("n_relocated", [0] * bs)
        thr_nz = 1e-8
        active_ps = atk_stats.get(
            "active_voxel_count",
            [int(v) for v in (x > thr_nz).reshape(bs, -1).sum(dim=1).tolist()],
        )
        mass_ps = atk_stats.get(
            "total_input_mass",
            [float(v) for v in x.reshape(bs, -1).sum(dim=1).tolist()],
        )
        reloc_mass_ps = atk_stats.get("relocated_mass", [0.0] * bs)
        target_ks_ps = atk_stats.get("target_ks")
        if target_ks_ps is None:
            target_ks_ps = [int(atk_stats["target_k"])] * bs
        else:
            target_ks_ps = [int(v) for v in target_ks_ps]
        req_k_mean = float(sum(target_ks_ps) / max(bs, 1))
        req_k = int(round(req_k_mean))
        # Budget unit: amplitude = changed voxels; relocation = #ops; band_dense = no exact-k
        if args.attack_mode == "relocation":
            budget_achs = [int(v) for v in n_rel]
            budg_ok = [
                int(budget_achs[i] == target_ks_ps[i]) for i in range(bs)
            ]
        elif args.attack_mode == "band_dense":
            budget_achs = [int(v) for v in n_xdv]
            budg_ok = [1] * bs
            req_k = -1
            target_ks_ps = [-1] * bs
        else:
            budget_achs = [int(v) for v in n_xdv]
            budg_ok = [int(a == req_k) for a in budget_achs]
            target_ks_ps = [req_k] * bs

        print(
            "batch{} mode={} clean_acc={:.4f} adv_acc={:.4f} spike_inc%={:.4f} "
            "mod_voxels={:.1f} reloc={:.1f} requested_k_mean={:.1f} editable={:.1f} sat_frac={:.2f} "
            "nz={:.1f} K/nz%={:.3f} mass_ratio%={:.3f} "
            "pipeline(mean) {} -> {} -> {}".format(
                bi,
                args.attack_mode,
                clean_ok / bs,
                adv_ok / bs,
                spike_inc,
                mod_mean,
                float(sum(n_rel) / max(bs, 1)),
                req_k_mean,
                atk_stats["editable_mean"],
                atk_stats["budget_saturated_frac"],
                float(sum(active_ps) / max(bs, 1)),
                100.0
                * safe_div(
                    float(req_k_mean if req_k_mean > 0 else 0),
                    float(sum(active_ps) / max(bs, 1)),
                ),
                100.0
                * safe_div(
                    float(sum(reloc_mass_ps) / max(bs, 1)),
                    float(sum(mass_ps) / max(bs, 1)),
                ),
                float(sum(n_sel) / max(bs, 1)),
                float(sum(n_dlt) / max(bs, 1)),
                float(sum(budget_achs) / max(bs, 1)),
            )
        )

        for i in range(bs):
            csp = float(clean_sp_ps[i].item())
            asp = float(adv_sp_ps[i].item())
            dlt = asp - csp
            ach = int(budget_achs[i])
            nz_i = int(active_ps[i])
            mx_i = float(mass_ps[i])
            rm_i = float(reloc_mass_ps[i])
            sample_rows.append(
                {
                    "sample_id": global_sample_id + i,
                    "batch": bi,
                    "index_in_batch": i,
                    "label": int(y[i].item()),
                    "clean_correct": int(bool(clean_ok_ps[i].item())),
                    "adv_correct": int(bool(adv_ok_ps[i].item())),
                    "attack_mode": args.attack_mode,
                    "objective": args.objective,
                    "tw_lambda": float(args.tw_lambda),
                    "tw_gamma": float(args.tw_gamma),
                    "tw_early_cutoff": int(args.tw_early_cutoff),
                    "temporal_mode": args.temporal_mode,
                    "selected_timesteps": ";".join(str(t) for t in selected),
                    "requested_effective_k": int(target_ks_ps[i]),
                    "achieved_effective_k": ach,
                    "budget_success": int(budg_ok[i]),
                    "selected_count": int(n_sel[i]),
                    "nonzero_delta_count": int(n_dlt[i]),
                    "n_relocated": int(n_rel[i]),
                    "effective_modified_count": ach,
                    "editable_candidate_count": float(atk_stats["editable_mean"]),
                    "clean_spikes": csp,
                    "adv_spikes": asp,
                    "spike_delta": dlt,
                    "spike_increase_percent": 100.0 * safe_div(dlt, csp),
                    "modified_event_count": int(n_xdv[i]),
                    "modified_event_ratio_percent": 100.0 * safe_div(n_xdv[i], full_n),
                    "spike_delta_per_modified_event": safe_div(dlt, ach),
                    "active_voxel_count": nz_i,
                    "total_input_mass": mx_i,
                    "relocated_mass": rm_i,
                    "relocation_voxel_ratio_percent": 100.0
                    * safe_div(float(target_ks_ps[i] if target_ks_ps[i] > 0 else ach), float(nz_i)),
                    "relocation_mass_ratio_percent": 100.0 * safe_div(rm_i, mx_i),
                    "mean_temporal_distance": float(
                        atk_stats.get("mean_temporal_distance_mean", 0.0)
                    ),
                    "epsilon": args.epsilon,
                    "budget_mode": budget_mode,
                    "reloc_ratio": float(reloc_ratio_arg if budget_mode == "active_ratio" else 0.0),
                    "support_only": int(support_only),
                    "reloc_mode": getattr(args, "reloc_mode", ""),
                    "dest_policy": getattr(args, "dest_policy", "band"),
                    "n_forward": int(atk_stats.get("n_forward", 0)),
                    "n_backward": int(atk_stats.get("n_backward", 0)),
                    "attack_ms": float(atk_stats.get("attack_ms", 0.0)),
                    "seed": args.seed,
                }
            )
        global_sample_id += bs

        summary_rows.append(
            {
                "batch": bi,
                "attack_mode": args.attack_mode,
                "objective": args.objective,
                "tw_lambda": float(args.tw_lambda),
                "tw_gamma": float(args.tw_gamma),
                "tw_early_cutoff": int(args.tw_early_cutoff),
                "temporal_mode": args.temporal_mode,
                "selected_timesteps": ";".join(str(i) for i in selected),
                "clean_accuracy": clean_ok / bs,
                "adv_accuracy": adv_ok / bs,
                "accuracy_drop": (clean_ok - adv_ok) / bs,
                "clean_total_spikes": clean_sp,
                "adv_total_spikes": adv_sp,
                "spike_delta": spike_delta,
                "spike_increase_percent": spike_inc,
                "modified_event_count": mod_mean,
                "modified_event_ratio_percent": mod_ratio,
                "n_relocated_mean": float(sum(n_rel) / max(bs, 1)),
                "active_voxel_count_mean": float(sum(active_ps) / max(bs, 1)),
                "total_input_mass_mean": float(sum(mass_ps) / max(bs, 1)),
                "relocated_mass_mean": float(sum(reloc_mass_ps) / max(bs, 1)),
                "relocation_voxel_ratio_percent": 100.0
                * safe_div(
                    float(req_k_mean if req_k_mean > 0 else 0),
                    float(sum(active_ps) / max(bs, 1)),
                ),
                "relocation_mass_ratio_percent": 100.0
                * safe_div(
                    float(sum(reloc_mass_ps) / max(bs, 1)),
                    float(sum(mass_ps) / max(bs, 1)),
                ),
                "mean_temporal_distance_mean": float(
                    atk_stats.get("mean_temporal_distance_mean", 0.0)
                ),
                "requested_effective_k": req_k,
                "requested_effective_k_mean": req_k_mean,
                "achieved_effective_k_mean": float(sum(budget_achs) / max(bs, 1)),
                "budget_success_rate": float(sum(budg_ok) / max(bs, 1)),
                "selected_count_mean": float(sum(n_sel) / max(bs, 1)),
                "nonzero_delta_count_mean": float(sum(n_dlt) / max(bs, 1)),
                "target_k": req_k,
                "actual_k": atk_stats["actual_k_mean"],
                "editable_candidate_count": atk_stats["editable_mean"],
                "budget_saturated_frac": atk_stats["budget_saturated_frac"],
                "spike_delta_per_modified_event": eff_a,
                "spike_increase_percent_per_modified_ratio": eff_b,
                "epsilon": args.epsilon,
                "steps": args.steps,
                "sparse_ratio": args.sparse_ratio,
                "budget_mode": budget_mode,
                "reloc_ratio": float(reloc_ratio_arg if budget_mode == "active_ratio" else 0.0),
                "support_only": int(support_only),
                "reloc_mode": getattr(args, "reloc_mode", ""),
                "dest_policy": getattr(args, "dest_policy", "band"),
                "n_forward": int(atk_stats.get("n_forward", 0)),
                "n_backward": int(atk_stats.get("n_backward", 0)),
                "attack_ms": float(atk_stats.get("attack_ms", 0.0)),
                "seed": args.seed,
            }
        )

    if n == 0:
        raise SystemExit("no batches processed")

    print("--- summary ---")
    print("temporal_mode:{} selected:{}".format(args.temporal_mode, selected))
    print("clean_acc: {:.6f}".format(tot_c / n))
    if args.validate_only:
        print("validate_only: skip attack metrics")
        return

    print("adv_acc: {:.6f}".format(tot_a / n))
    print("accuracy_drop: {:.6f}".format((tot_c - tot_a) / n))
    print("clean_spikes: {:.1f}".format(sp_c))
    print("adv_spikes: {:.1f}".format(sp_a))
    spike_delta = sp_a - sp_c
    spike_inc = 100.0 * safe_div(spike_delta, sp_c)
    print("spike_increase_percent: {:.6f}".format(spike_inc))
    mod_mean = mod_sum / n
    mod_ratio = 100.0 * safe_div(mod_mean, elems or 1)
    print("modified_event_count(mean): {:.4f}".format(mod_mean))
    print("modified_event_ratio_percent: {:.6f}".format(mod_ratio))
    if sample_rows:
        nz_m = float(
            sum(r.get("active_voxel_count", 0) for r in sample_rows) / max(len(sample_rows), 1)
        )
        mx_m = float(
            sum(r.get("total_input_mass", 0.0) for r in sample_rows) / max(len(sample_rows), 1)
        )
        rm_m = float(
            sum(r.get("relocated_mass", 0.0) for r in sample_rows) / max(len(sample_rows), 1)
        )
        k_print = float(target_k_ref) if target_k_ref is not None else 0.0
        print("active_voxel_count(mean): {:.2f}".format(nz_m))
        print("total_input_mass(mean): {:.4f}".format(mx_m))
        print("relocated_mass(mean): {:.4f}".format(rm_m))
        print(
            "relocation_voxel_ratio_percent (K/N_nz): {:.4f}".format(
                100.0 * safe_div(k_print, nz_m)
            )
        )
        print(
            "relocation_mass_ratio_percent (M_reloc/M_X): {:.4f}".format(
                100.0 * safe_div(rm_m, mx_m)
            )
        )
    print(
        "target_k={} editable_mean={:.1f} saturated_frac={:.3f}".format(
            target_k_ref, editable_sum / n, sat_sum / n
        )
    )
    print(
        "spike_delta_per_modified_event={:.6g}".format(safe_div(spike_delta, mod_mean))
    )
    print(
        "spike_increase_percent_per_modified_ratio={:.6g}".format(
            safe_div(spike_inc, mod_ratio)
        )
    )
    print(
        "attack_cost: n_forward={} n_backward={} attack_ms={:.1f} "
        "({:.2f} ms/sample)".format(
            fwd_sum, bwd_sum, atk_ms_sum, safe_div(atk_ms_sum, n)
        )
    )
    if dest_hist_accum is not None and src_hist_accum is not None:
        def _mean_t(h):
            tot = float(h.sum().item())
            if tot < 1.0:
                return float("nan")
            t_idx = torch.arange(int(h.numel()), dtype=torch.float32)
            return float((t_idx * h.float()).sum().item() / tot)

        print("src_hist:", [int(v) for v in src_hist_accum.tolist()])
        print("dest_hist:", [int(v) for v in dest_hist_accum.tolist()])
        print(
            "mean_t_src={:.2f} mean_t_dst={:.2f}".format(
                _mean_t(src_hist_accum), _mean_t(dest_hist_accum)
            )
        )

    # write CSVs
    out_csv = args.output_csv
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    # aggregate row
    nz_mean_agg = float(
        sum(r.get("active_voxel_count", 0) for r in sample_rows) / max(len(sample_rows), 1)
    )
    mx_mean_agg = float(
        sum(r.get("total_input_mass", 0.0) for r in sample_rows) / max(len(sample_rows), 1)
    )
    rm_mean_agg = float(
        sum(r.get("relocated_mass", 0.0) for r in sample_rows) / max(len(sample_rows), 1)
    )
    k_ref = float(
        sum(int(r.get("requested_effective_k", 0)) for r in sample_rows)
        / max(len(sample_rows), 1)
    ) if sample_rows else (
        float(target_k_ref) if target_k_ref is not None and int(target_k_ref) > 0 else 0.0
    )
    agg = {
        "batch": "AGG",
        "attack_mode": args.attack_mode,
        "objective": args.objective,
        "tw_lambda": float(args.tw_lambda),
        "tw_gamma": float(args.tw_gamma),
        "tw_early_cutoff": int(args.tw_early_cutoff),
        "temporal_mode": args.temporal_mode,
        "selected_timesteps": ";".join(str(i) for i in selected),
        "clean_accuracy": tot_c / n,
        "adv_accuracy": tot_a / n,
        "accuracy_drop": (tot_c - tot_a) / n,
        "clean_total_spikes": sp_c,
        "adv_total_spikes": sp_a,
        "spike_delta": spike_delta,
        "spike_increase_percent": spike_inc,
        "modified_event_count": mod_mean,
        "modified_event_ratio_percent": mod_ratio,
        "n_relocated_mean": float(
            sum(r.get("n_relocated", 0) for r in sample_rows) / max(len(sample_rows), 1)
        ),
        "active_voxel_count_mean": nz_mean_agg,
        "total_input_mass_mean": mx_mean_agg,
        "relocated_mass_mean": rm_mean_agg,
        "relocation_voxel_ratio_percent": 100.0 * safe_div(k_ref, nz_mean_agg),
        "relocation_mass_ratio_percent": 100.0 * safe_div(rm_mean_agg, mx_mean_agg),
        "mean_temporal_distance_mean": float(
            sum(r.get("mean_temporal_distance", 0.0) for r in sample_rows)
            / max(len(sample_rows), 1)
        ),
        "requested_effective_k": int(round(k_ref)) if k_ref > 0 else target_k_ref,
        "requested_effective_k_mean": k_ref,
        "achieved_effective_k_mean": (
            float(sum(r["achieved_effective_k"] for r in sample_rows) / max(len(sample_rows), 1))
            if sample_rows
            else mod_mean
        ),
        "budget_success_rate": (
            float(sum(1 for r in sample_rows if r["budget_success"] == 1) / max(len(sample_rows), 1))
            if sample_rows
            else 0.0
        ),
        "target_k": int(round(k_ref)) if k_ref > 0 else target_k_ref,
        "actual_k": mod_mean,
        "editable_candidate_count": editable_sum / n,
        "budget_saturated_frac": sat_sum / n,
        "spike_delta_per_modified_event": safe_div(spike_delta, mod_mean),
        "spike_increase_percent_per_modified_ratio": safe_div(spike_inc, mod_ratio),
        "epsilon": args.epsilon,
        "steps": args.steps,
        "sparse_ratio": args.sparse_ratio,
        "budget_mode": budget_mode,
        "reloc_ratio": float(reloc_ratio_arg if budget_mode == "active_ratio" else 0.0),
        "support_only": int(support_only),
        "reloc_mode": getattr(args, "reloc_mode", ""),
        "dest_policy": getattr(args, "dest_policy", "band"),
        "n_forward": int(fwd_sum),
        "n_backward": int(bwd_sum),
        "attack_ms": float(atk_ms_sum),
        "seed": args.seed,
    }
    summary_rows.append(agg)
    fieldnames = list(summary_rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in summary_rows:
            w.writerow(row)
    print("wrote", out_csv)

    sample_csv = args.sample_csv or (os.path.splitext(out_csv)[0] + "_samples.csv")
    if sample_rows:
        with open(sample_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sample_rows[0].keys()))
            w.writeheader()
            for row in sample_rows:
                w.writerow(row)
        print("wrote", sample_csv)
        n_ok = sum(1 for r in sample_rows if r["budget_success"] == 1)
        print(
            "budget_success: {}/{} ({:.1f}%) mean_achieved_k={:.2f}".format(
                n_ok,
                len(sample_rows),
                100.0 * n_ok / max(len(sample_rows), 1),
                float(sum(r["achieved_effective_k"] for r in sample_rows) / max(len(sample_rows), 1)),
            )
        )

    if flow_accum is not None and dest_hist_accum is not None:
        flow_csv = os.path.splitext(out_csv)[0] + "_reloc_flow.csv"
        with open(flow_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t_src", "t_dst", "count", "abs_distance"])
            Tflow = int(flow_accum.shape[0])
            for ts in range(Tflow):
                for td in range(Tflow):
                    c = int(flow_accum[ts, td].item())
                    if c > 0:
                        w.writerow([ts, td, c, abs(td - ts)])
        hist_csv = os.path.splitext(out_csv)[0] + "_dest_hist.csv"
        with open(hist_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["timestep", "dest_count", "src_count", "dest_frac"])
            tot = float(dest_hist_accum.sum().item()) + 1e-12
            for t in range(int(dest_hist_accum.numel())):
                dc = int(dest_hist_accum[t].item())
                sc = int(src_hist_accum[t].item()) if src_hist_accum is not None else 0
                w.writerow([t, dc, sc, dc / tot])
        print("wrote", flow_csv)
        print("wrote", hist_csv)

    ts_csv = args.timestep_csv or (
        os.path.splitext(out_csv)[0] + "_timestep.csv"
    )
    with open(ts_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "temporal_mode",
                "timestep",
                "in_attack_band",
                "clean_spikes",
                "adv_spikes",
                "spike_delta",
                "modified_mean",
            ]
        )
        for t in range(T):
            c = clean_t_acc[t] if clean_t_acc else 0.0
            a = adv_t_acc[t] if adv_t_acc else 0.0
            m = mod_t_acc[t] if mod_t_acc else 0.0
            # average over batches
            denom = max(batches_done, 1)
            w.writerow(
                [
                    args.temporal_mode,
                    t,
                    int(t in set(selected)),
                    c / denom,
                    a / denom,
                    (a - c) / denom,
                    m / denom,
                ]
            )
    print("wrote", ts_csv)


if __name__ == "__main__":
    main()
