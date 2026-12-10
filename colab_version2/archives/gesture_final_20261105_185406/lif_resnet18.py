"""Spike-Retiming (ICLR 2026) LIF ResNet18. No timm dependency."""

from __future__ import annotations

import torch
import torch.nn as nn
from spikingjelly.activation_based import functional, layer, neuron, surrogate


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.residual_path = nn.Sequential(
            layer.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            layer.BatchNorm2d(out_channels),
            neuron.LIFNode(
                tau=2.0,
                decay_input=False,
                v_threshold=1.0,
                v_reset=0.0,
                surrogate_function=surrogate.PiecewiseLeakyReLU(c=0.0),
            ),
            layer.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            layer.BatchNorm2d(out_channels),
        )
        if stride != 1 or in_channels != out_channels:
            self.shortcut_path = nn.Sequential(
                layer.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                layer.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut_path = nn.Identity()
        self.output_neuron = neuron.LIFNode(
            tau=2.0,
            decay_input=False,
            v_threshold=1.0,
            v_reset=0.0,
            surrogate_function=surrogate.PiecewiseLeakyReLU(c=0.0),
        )

    def forward(self, x: torch.Tensor):
        return self.output_neuron(self.residual_path(x) + self.shortcut_path(x))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, block_number, stride=1):
        super().__init__()
        layers = [BasicBlock(in_channels=in_channels, out_channels=out_channels, stride=stride)]
        for _ in range(1, block_number):
            layers.append(BasicBlock(in_channels=out_channels, out_channels=out_channels))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        return self.block(x)


class ResNet18(nn.Module):
    def __init__(self, num_classes=10, img_size=(2, 128, 128), **kwargs):
        super().__init__()
        self.net = nn.Sequential(
            layer.Conv2d(
                in_channels=img_size[0],
                out_channels=64,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            layer.BatchNorm2d(64),
            neuron.LIFNode(
                tau=2.0,
                decay_input=False,
                v_threshold=1.0,
                v_reset=0.0,
                surrogate_function=surrogate.PiecewiseLeakyReLU(c=0.0),
            ),
            ResidualBlock(in_channels=64, out_channels=64, block_number=2),
            ResidualBlock(in_channels=64, out_channels=128, block_number=2, stride=2),
            ResidualBlock(in_channels=128, out_channels=256, block_number=2, stride=2),
            ResidualBlock(in_channels=256, out_channels=512, block_number=2, stride=2),
            layer.AdaptiveAvgPool2d((1, 1)),
            layer.Flatten(),
            layer.Linear(in_features=512, out_features=num_classes),
        )
        functional.set_step_mode(self, "m")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        functional.reset_net(self)
        return self.net(x)


def load_resnet18_state(net: nn.Module, ckpt_path: str, map_location="cpu"):
    state = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    missing, unexpected = net.load_state_dict(state, strict=True)
    return missing, unexpected
