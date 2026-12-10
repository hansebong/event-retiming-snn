"""LIF SimpleNet whose Sequential indices match the saved simplenet checkpoints.

Three 128-channel convolutions, two stride-2 pools, then 8192 -> 256 -> classes.
The saved Linear layers have no bias. 32x32 and 34x34 both pool to 8x8.
"""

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


class SimpleNet(nn.Module):
    # Spatial LIFs only. The classifier LIF is not a deep-feature stage.
    stage_lif_indices = (2, 5, 9)

    def __init__(self, num_classes=10, img_size=(2, 128, 128), **kwargs):
        super().__init__()
        self.input_norm = None
        ch = img_size[0]
        self.net = nn.Sequential(
            layer.Conv2d(in_channels=ch, out_channels=128, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=128),
            _lif(),
            layer.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=128),
            _lif(),
            layer.MaxPool2d(2),
            layer.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(num_features=128),
            _lif(),
            layer.MaxPool2d(2),
            layer.Flatten(),
            layer.Linear(in_features=8192, out_features=256, bias=False),
            _lif(),
            layer.Linear(in_features=256, out_features=num_classes, bias=False),
        )
        functional.set_step_mode(self, "m")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        functional.reset_net(self)
        return self.net(x)
