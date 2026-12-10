"""LIF ResNet18 victim (fixed tau=2, V_th=1), SynOps meter, backward-free state."""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from spikingjelly.activation_based import neuron, surrogate

from lif_resnet18 import ResidualBlock, ResNet18
from lif_simplenet import SimpleNet
from lif_vggsnn import VGGSNN

N_DEEP = 8
DEFAULT_ALPHA = 2.0


class Victim(nn.Module):
    """x [B,T,C,H,W] -> logits [B,K] (mean over T)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = getattr(self.net, "input_scale", None)
        if scale not in (None, 1, 1.0):
            x = x / float(scale)
        if getattr(self.net, "input_norm", None) == "log1p":
            x = torch.log1p(x.clamp_min(0))
        return self.net(x.transpose(0, 1)).mean(0)


def _checkpoint_blob(path: str):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and isinstance(blob.get("model"), dict):
        return blob, blob["model"]
    if isinstance(blob, dict) and isinstance(blob.get("net"), dict):
        return blob, blob["net"]
    return {}, blob


def _arch_name(meta: dict, state: dict) -> str:
    name = str(meta.get("model_name") or "").lower()
    if "vgg" in name:
        return "vgg"
    if "simple" in name:
        return "simple"
    if "resnet" in name:
        return "resnet"
    keys = set(state)
    if any(k.startswith("net.3.block") for k in keys):
        return "resnet"
    if any(k.startswith("net.29.") for k in keys):
        return "vgg"
    if any(k.startswith("net.14.") for k in keys):
        return "simple"
    raise RuntimeError("checkpoint architecture is not ResNet18, VGG-SNN, or SimpleNet")


def _class_count(meta: dict, state: dict, fallback: int) -> int:
    if meta.get("num_classes"):
        return int(meta["num_classes"])
    for key in ("net.29.weight", "net.14.weight", "net.fc.weight"):
        if key in state:
            return int(state[key].shape[0])
    return int(fallback)


def build_victim(checkpoint: str, num_classes: int, device, alpha: float = DEFAULT_ALPHA) -> Victim:
    meta, state = ({}, None)
    if checkpoint:
        meta, state = _checkpoint_blob(checkpoint)
    arch = _arch_name(meta, state) if state is not None else "resnet"
    n_cls = _class_count(meta, state or {}, num_classes)
    if arch == "vgg":
        net = VGGSNN(num_classes=n_cls, img_size=(2, 128, 128))
    elif arch == "simple":
        net = SimpleNet(num_classes=n_cls, img_size=(2, 128, 128))
    else:
        net = ResNet18(num_classes=n_cls, img_size=(2, 128, 128))
    hparams = meta.get("hyperparameters") or {}
    norm = hparams.get("frame_normalization")
    if norm not in (None, "", "none", "None"):
        net.input_norm = str(norm)
    h, w = hparams.get("height"), hparams.get("width")
    sensor = {"DVSGesture": (128, 128), "DVS128Gesture": (128, 128)}.get(str(meta.get("dataset")))
    if sensor and h and w and str(hparams.get("spatial_mode", "")).lower() == "resize":
        if int(sensor[0]) % int(h) == 0 and int(sensor[1]) % int(w) == 0:
            net.input_scale = float((int(sensor[0]) // int(h)) * (int(sensor[1]) // int(w)))
    if state is not None:
        missing, unexpected = net.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError("checkpoint mismatch missing={} unexpected={}".format(missing, unexpected))
    net.arch_name = arch
    victim = Victim(net).to(device).eval()
    # LIF train(): python loop + surrogate backward; forward is identical to eval.
    # Do not call victim.eval() again after this.
    for m in victim.modules():
        if isinstance(m, neuron.LIFNode):
            m.surrogate_function = surrogate.ATan(alpha=float(alpha))
            m.train()
    for p in victim.parameters():
        p.requires_grad_(False)
    victim.alpha = float(alpha)
    return victim


def set_surrogate_alpha(victim: Victim, alpha: float) -> None:
    victim.alpha = float(alpha)
    for m in victim.modules():
        if isinstance(m, neuron.LIFNode):
            m.surrogate_function = surrogate.ATan(alpha=float(alpha))


def atan_sensitivity(x: torch.Tensor, alpha: float) -> torch.Tensor:
    """ATan surrogate derivative σ'(x) = (α/2) / (1 + (π α x / 2)^2)."""
    return (float(alpha) / 2.0) / (1.0 + (0.5 * math.pi * float(alpha) * x).pow(2))


class WorkloadMeter:
    """Per-sample spike count and SynOps of one forward.

    SynOps = sum over synaptic layers fed by spikes of (input spike x fan-out).
    Conv fan-out of an input pixel = C_out/groups x number of output windows
    covering it (exact, incl. borders and stride). Global avg-pool + Linear:
    each spike reaches out_features synapses. The stem conv reads raw events,
    which retiming conserves, so it is excluded.
    """

    def __init__(self, victim: Victim):
        seq = victim.net.net
        if not (isinstance(seq[0], nn.Conv2d) and isinstance(seq[2], neuron.LIFNode)):
            raise RuntimeError("unexpected stem layout")
        self.stem_lif = seq[2]
        self.lifs = [m for m in seq.modules() if isinstance(m, neuron.LIFNode)]
        indices = getattr(victim.net, "stage_lif_indices", None)
        if indices is not None:
            self.stage_lifs = [seq[i] for i in indices]
        else:
            self.stage_lifs = []
            for child in seq:
                if isinstance(child, ResidualBlock):
                    self.stage_lifs.append(child.block[-1].output_neuron)
        if not self.stage_lifs or any(not isinstance(m, neuron.LIFNode) for m in self.stage_lifs):
            raise RuntimeError("could not find spatial LIF stages")
        linears = [m for m in seq.modules() if isinstance(m, nn.Linear)]
        self.fc_out = linears[-1].out_features
        self.count_linear = not any(isinstance(m, nn.AdaptiveAvgPool2d) for m in seq)
        self.consumers = []
        for gi, child in enumerate(seq):
            if gi == 0:
                continue
            for m in child.modules():
                if isinstance(m, nn.Conv2d):
                    if m.padding_mode != "zeros":
                        raise RuntimeError("fan-out assumes zero padding")
                    self.consumers.append((m, gi))
                elif isinstance(m, nn.AdaptiveAvgPool2d):
                    self.consumers.append((m, gi))
                elif self.count_linear and isinstance(m, nn.Linear):
                    self.consumers.append((m, gi))
        self.groups = sorted({g for _, g in self.consumers})
        self._fan: Dict = {}
        self._clear()

    def _clear(self):
        self.spikes_tb = None
        self.synops_tb = {g: None for g in self.groups}

    def _fanout(self, conv: nn.Conv2d, h: int, w: int, device) -> torch.Tensor:
        key = (id(conv), h, w, str(device))
        if key not in self._fan:
            with torch.enable_grad():
                ones = torch.ones(1, 1, h, w, device=device, requires_grad=True)
                k = torch.ones(1, 1, *conv.kernel_size, device=device)
                out = F.conv2d(ones, k, stride=conv.stride, padding=conv.padding, dilation=conv.dilation)
                (cover,) = torch.autograd.grad(out.sum(), ones)
            self._fan[key] = cover[0, 0] * (conv.out_channels // conv.groups)
        return self._fan[key]

    def _lif_hook(self, _m, _inp, out):
        s = out.sum(dim=tuple(range(2, out.dim())))
        self.spikes_tb = s if self.spikes_tb is None else self.spikes_tb + s

    def _consumer_hook(self, mod, group):
        def hook(_m, inp):
            x = inp[0]
            if isinstance(mod, nn.Conv2d):
                if x.dim() != 5:
                    raise RuntimeError("expected multi-step conv input [T,B,C,H,W]")
                v = (x * self._fanout(mod, x.shape[-2], x.shape[-1], x.device)).sum(dim=(2, 3, 4))
            elif isinstance(mod, nn.Linear):
                v = x.reshape(x.shape[0], x.shape[1], -1).sum(-1) * mod.out_features
            else:
                v = x.sum(dim=tuple(range(2, x.dim()))) * self.fc_out
            prev = self.synops_tb[group]
            self.synops_tb[group] = v if prev is None else prev + v

        return hook

    @contextmanager
    def record(self):
        self._clear()
        handles = [m.register_forward_hook(self._lif_hook) for m in self.lifs]
        handles += [m.register_forward_pre_hook(self._consumer_hook(m, g)) for m, g in self.consumers]
        try:
            yield self
        finally:
            for h in handles:
                h.remove()

    @property
    def spikes(self) -> torch.Tensor:
        return self.spikes_tb.sum(0)

    @property
    def synops(self) -> torch.Tensor:
        return sum(v.sum(0) for v in self.synops_tb.values())


def stem_features(i_seq: torch.Tensor, lif: neuron.LIFNode) -> torch.Tensor:
    """Re-run the stem LIF on its input current: pre-reset h, spike, near-threshold.

    i_seq [T,B,C,H,W] -> [B,3,T,H,W] (channel means).
    """
    if lif.v_reset is None:
        raise RuntimeError("hard reset expected")
    tau, vth, vr = float(lif.tau), float(lif.v_threshold), float(lif.v_reset)
    v = torch.full_like(i_seq[0], vr)
    hs, ss = [], []
    for t in range(i_seq.shape[0]):
        if lif.decay_input:
            h = v + (i_seq[t] - (v - vr)) / tau
        else:
            h = v - (v - vr) / tau + i_seq[t]
        s = (h >= vth).to(h)
        v = h * (1.0 - s) + vr * s
        hs.append(h)
        ss.append(s)
    h = torch.stack(hs)
    s = torch.stack(ss)
    near = ((h >= 0.5 * vth) & (h < vth)).to(h)
    f = torch.stack([h.mean(2), s.mean(2), near.mean(2)], 0)
    return f.permute(2, 0, 1, 3, 4).contiguous()


def _upsample_tb(m: torch.Tensor, hw) -> torch.Tensor:
    """[T,B,h,w] -> [B,T,H,W]."""
    y = m.permute(1, 0, 2, 3).contiguous()
    if tuple(y.shape[-2:]) != tuple(hw):
        y = F.interpolate(y, size=hw, mode="bilinear", align_corners=False)
    return y


def deep_features(stage_lifs: List[neuron.LIFNode], spikes: List[torch.Tensor], hw, alpha: float) -> torch.Tensor:
    """Per ResidualBlock: channel-mean spike rate and ATan σ'(h-v_th), upsampled.

    spikes[i], lif.v_seq : [T,B,C,h,w] -> deep [B,8,T,H,W].
    """
    maps = []
    for lif, s in zip(stage_lifs, spikes):
        v = lif.v_seq
        if v is None:
            raise RuntimeError("stage LIF missing v_seq; enable store_v_seq")
        vth = float(lif.v_threshold)
        h_approx = v + s * vth
        sens = atan_sensitivity(h_approx - vth, alpha)
        maps.append(_upsample_tb(s.mean(2), hw))
        maps.append(_upsample_tb(sens.mean(2), hw))
    return torch.stack(maps, 1).contiguous()


@torch.no_grad()
def extract_state(victim: Victim, meter: WorkloadMeter, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    """One forward, no backward.

    stem [B,3,T,H,W]; deep [B,8,T,H,W]; glob [B,G+2,T] = per-stage SynOps
    share over t, event share over t, t/(T-1).
    """
    box = {}
    stage_spikes: List[Optional[torch.Tensor]] = [None] * len(meter.stage_lifs)
    handle = meter.stem_lif.register_forward_pre_hook(lambda _m, inp: box.__setitem__("i", inp[0]))
    stage_handles = []
    prev_store = [bool(lif.store_v_seq) for lif in meter.stage_lifs]
    for i, lif in enumerate(meter.stage_lifs):
        lif.store_v_seq = True

        def _hook(_m, _inp, out, idx=i):
            stage_spikes[idx] = out

        stage_handles.append(lif.register_forward_hook(_hook))
    saved_v = [None] * len(meter.stage_lifs)
    try:
        with meter.record():
            logits = victim(x)
        for i, lif in enumerate(meter.stage_lifs):
            if lif.v_seq is not None:
                saved_v[i] = lif.v_seq.detach()
    finally:
        handle.remove()
        for h in stage_handles:
            h.remove()
        for lif, p in zip(meter.stage_lifs, prev_store):
            lif.store_v_seq = p
        for lif, v in zip(meter.stage_lifs, saved_v):
            lif.v_seq = v
    if any(s is None for s in stage_spikes):
        raise RuntimeError("missing ResidualBlock spike maps")
    bsz, t_len = x.shape[:2]
    hw = x.shape[-2:]
    stem = stem_features(box["i"], meter.stem_lif)
    if stem.shape[-2:] != hw:
        raise RuntimeError("stem resolution {} != input {}".format(tuple(stem.shape[-2:]), tuple(hw)))
    alpha = float(getattr(victim, "alpha", DEFAULT_ALPHA))
    deep = deep_features(meter.stage_lifs, stage_spikes, hw, alpha)
    syn = torch.stack([meter.synops_tb[g] for g in meter.groups], 0)
    syn = syn / syn.sum(1, keepdim=True).clamp_min(1e-8)
    ev = x.sum(dim=(2, 3, 4))
    ev = ev / ev.sum(1, keepdim=True).clamp_min(1e-8)
    pos = torch.linspace(0.0, 1.0, t_len, device=x.device).expand(bsz, t_len)
    glob = torch.cat([syn.permute(2, 0, 1), ev[:, None], pos[:, None]], 1)
    return {"logits": logits, "spikes": meter.spikes, "synops": meter.synops, "stem": stem, "glob": glob, "deep": deep}


def synops_grad(victim: Victim, meter: WorkloadMeter, x: torch.Tensor, alpha: Optional[float] = None) -> torch.Tensor:
    """Adaptive oracle: d(sum SynOps)/dx through BPTT (ATan surrogate)."""
    if alpha is not None:
        set_surrogate_alpha(victim, alpha)
    xv = x.detach().clone().requires_grad_(True)
    with torch.enable_grad(), meter.record():
        victim(xv)
        obj = meter.synops.sum()
    return torch.autograd.grad(obj, xv)[0].detach()


@torch.no_grad()
def evaluate(victim: Victim, meter: WorkloadMeter, x: torch.Tensor):
    with meter.record():
        logits = victim(x)
    return logits.argmax(1), meter.spikes, meter.synops
