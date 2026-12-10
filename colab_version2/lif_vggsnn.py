"""LIF VGG-SNN whose Sequential indices match the saved spiking_vggsnn checkpoints."""

from __future__ import annotations

import torch
import torch.nn as nn
from spikingjelly.activation_based import functional, layer, neuron, surrogate


def _lif() -> neuron.LIFNode:
    return neuron.LIFNode(
        tau=2.0,
        decay_input=False,
        v_threshold=1.0,
        v_reset=0.0,
        surrogate_function=surrogate.PiecewiseLeakyReLU(c=0.0),
    )


class VGGSNN(nn.Module):
    # LIFs at the end of each resolution stage. Selector deep features use these four.
    stage_lif_indices = (5, 12, 19, 26)

    def __init__(self, num_classes=10, img_size=(2, 128, 128), **kwargs):
        super().__init__()
        self.input_norm = None
        self.net = nn.Sequential(
            layer.Conv2d(
                in_channels=img_size[0], out_channels=64, kernel_size=3, padding=1, bias=False
            ),
            layer.BatchNorm2d(num_features=64),
            _lif(),
            layer.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=128),
            _lif(),
            layer.AvgPool2d(2),
            layer.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=256),
            _lif(),
            layer.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=256),
            _lif(),
            layer.AvgPool2d(2),
            layer.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=512),
            _lif(),
            layer.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=512),
            _lif(),
            layer.AvgPool2d(2),
            layer.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=512),
            _lif(),
            layer.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=512),
            _lif(),
            layer.AdaptiveAvgPool2d((1, 1)),
            layer.Flatten(),
            layer.Linear(in_features=512, out_features=num_classes),
        )
        functional.set_step_mode(self, "m")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        functional.reset_net(self)
        return self.net(x)
