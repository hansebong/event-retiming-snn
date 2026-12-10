"""LIF first-layer features for TinyDestSelector (same 6-D layout as PLIF).

  event_this, event_other, first-LIF mean v, mean spike, tau=2, V_th=1
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def first_lif_module(net):
    for name, module in net.named_modules():
        if module.__class__.__name__ == "LIFNode":
            return name, module
    raise RuntimeError("no LIFNode on net")


@torch.no_grad()
def extract_lif_selector_features(raw_net, x_btchw: torch.Tensor) -> torch.Tensor:
    """
    x_btchw: [B, T, 2, H, W]
    raw_net: ResNet18, input [T, B, 2, H, W]
    returns feat [B, 2, H, W, T, 6]
    """
    _name, lif = first_lif_module(raw_net)
    prev = bool(getattr(lif, "store_v_seq", False))
    lif.store_v_seq = True
    box = {}

    def _hook(_m, _inp, out):
        box["spike"] = out

    handle = lif.register_forward_hook(_hook)
    try:
        _ = raw_net(x_btchw.transpose(0, 1))
        spikes = box["spike"]
        if getattr(lif, "v_seq", None) is None:
            v_seq = spikes
        else:
            v_seq = lif.v_seq
    finally:
        handle.remove()
        lif.store_v_seq = prev

    bsz, t_len, c_in, h, w = x_btchw.shape
    # spikes / v: [T, B, C, h', w']
    v_map = v_seq.mean(dim=2).permute(1, 0, 2, 3).contiguous()
    s_map = spikes.mean(dim=2).permute(1, 0, 2, 3).contiguous()
    if v_map.shape[-2:] != (h, w):
        v_map = F.interpolate(v_map, size=(h, w), mode="bilinear", align_corners=False)
        s_map = F.interpolate(s_map, size=(h, w), mode="bilinear", align_corners=False)

    tau = float(getattr(lif, "tau", 2.0))
    v_th = float(getattr(lif, "v_threshold", 1.0))
    x_t = x_btchw.permute(0, 2, 3, 4, 1).contiguous()
    x_other = torch.flip(x_t, dims=[1])
    v_b = v_map.unsqueeze(1).expand(bsz, c_in, t_len, h, w).permute(0, 1, 3, 4, 2)
    s_b = s_map.unsqueeze(1).expand(bsz, c_in, t_len, h, w).permute(0, 1, 3, 4, 2)
    tau_b = torch.full((bsz, c_in, h, w, t_len), tau, device=x_btchw.device, dtype=x_btchw.dtype)
    vth_b = torch.full((bsz, c_in, h, w, t_len), v_th, device=x_btchw.device, dtype=x_btchw.dtype)
    return torch.stack([x_t, x_other, v_b, s_b, tau_b, vth_b], dim=-1)
