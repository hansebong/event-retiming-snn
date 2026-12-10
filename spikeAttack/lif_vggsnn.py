"""Spike-Retiming LIF VGGSNN. No timm dependency.

Official Gesture ckpt: VGGSNN_DVSGesture.pth (T=10, tau=2, 11 classes).
Paper clean Acc is about 95.14%.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from spikingjelly.activation_based import functional, layer, neuron, surrogate


class VGGSNN(nn.Module):
    def __init__(self, num_classes=10, img_size=(2, 128, 128), **kwargs):
        super().__init__()
        self.net = nn.Sequential(
            layer.Conv2d(
                in_channels=img_size[0], out_channels=64, kernel_size=3, padding=1, bias=False
            ),
            layer.BatchNorm2d(num_features=64),
            neuron.LIFNode(
                tau=2.0,
                decay_input=False,
                v_threshold=1.0,
                v_reset=0.0,
                surrogate_function=surrogate.PiecewiseLeakyReLU(c=0.0),
            ),
            layer.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=128),
            neuron.LIFNode(
                tau=2.0,
                decay_input=False,
                v_threshold=1.0,
                v_reset=0.0,
                surrogate_function=surrogate.PiecewiseLeakyReLU(c=0.0),
            ),
            layer.AvgPool2d(2),
            layer.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=256),
            neuron.LIFNode(
                tau=2.0,
                decay_input=False,
                v_threshold=1.0,
                v_reset=0.0,
                surrogate_function=surrogate.PiecewiseLeakyReLU(c=0.0),
            ),
            layer.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=256),
            neuron.LIFNode(
                tau=2.0,
                decay_input=False,
                v_threshold=1.0,
                v_reset=0.0,
                surrogate_function=surrogate.PiecewiseLeakyReLU(c=0.0),
            ),
            layer.AvgPool2d(2),
            layer.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=512),
            neuron.LIFNode(
                tau=2.0,
                decay_input=False,
                v_threshold=1.0,
                v_reset=0.0,
                surrogate_function=surrogate.PiecewiseLeakyReLU(c=0.0),
            ),
            layer.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=512),
            neuron.LIFNode(
                tau=2.0,
                decay_input=False,
                v_threshold=1.0,
                v_reset=0.0,
                surrogate_function=surrogate.PiecewiseLeakyReLU(c=0.0),
            ),
            layer.AvgPool2d(2),
            layer.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=512),
            neuron.LIFNode(
                tau=2.0,
                decay_input=False,
                v_threshold=1.0,
                v_reset=0.0,
                surrogate_function=surrogate.PiecewiseLeakyReLU(c=0.0),
            ),
            layer.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=512),
            neuron.LIFNode(
                tau=2.0,
                decay_input=False,
                v_threshold=1.0,
                v_reset=0.0,
                surrogate_function=surrogate.PiecewiseLeakyReLU(c=0.0),
            ),
            layer.AdaptiveAvgPool2d((1, 1)),
            layer.Flatten(),
            layer.Linear(in_features=512, out_features=num_classes),
        )
        functional.set_step_mode(self, "m")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        functional.reset_net(self)
        return self.net(x)


def load_vggsnn_state(net: nn.Module, ckpt_path: str, map_location="cpu"):
    state = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    return net.load_state_dict(state, strict=True)
