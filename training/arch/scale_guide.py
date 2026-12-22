"""Dual tied-dilation scaling for Precision 2.2 (256x256 internal grid)."""

from __future__ import annotations

import torch.nn.functional as F
from torch import nn

from .guide import Guide


class Tied(nn.Module):
    """Evaluate the same 3x3 kernel at dilation 1 and dilation r with zero extra params."""

    def __init__(self, src: nn.Conv2d, ratio: int, dual: bool):
        super().__init__()
        if (
            not isinstance(src, nn.Conv2d)
            or src.kernel_size != (3, 3)
            or src.stride != (1, 1)
            or src.groups != 1
            or src.padding != (1, 1)
        ):
            raise ValueError("Expected a same-resolution 3x3 convolution")
        self.weight = src.weight
        self.bias = src.bias
        self.ratio = ratio
        self.dual = dual

    def forward(self, x):
        dilated = F.conv2d(
            x, self.weight, self.bias, padding=self.ratio, dilation=self.ratio
        )
        if not self.dual:
            return dilated
        dense = F.conv2d(x, self.weight, self.bias, padding=1)
        return (dense + dilated) * 0.5


def stretch(block: nn.Module, ratio: int, dual: bool) -> None:
    for name, layer in block.named_children():
        if isinstance(layer, nn.Conv2d):
            setattr(block, name, Tied(layer, ratio, dual))
        else:
            stretch(layer, ratio, dual)


class ScaleGuide(Guide):
    """Preserve a 128px receptive field while keeping full-resolution shallow skips."""

    MODES = {"early": 1, "middle": 2, "late": 3, "parallel": 2, "dilate": 0, "dual": 0}

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        mode = cfg["scale_guide"]
        dim = cfg.get("dim", 256)
        if mode not in self.MODES or dim not in (256, 384, 512):
            raise ValueError(f"Unsupported scale_guide='{mode}' or dim={dim}")
        self.r = dim // 128
        self.cut = self.MODES[mode]
        self.parallel = mode == "parallel"
        if self.cut:
            block = getattr(self, "d" + str(self.cut + 1))
            block.append(nn.Upsample(scale_factor=self.r, mode="nearest"))
        else:
            for layer in (self.enc4[1], self.enc5[1], self.bottle, self.d4[1]):
                stretch(layer, self.r, mode == "dual")

    def features(self, x):
        if not self.cut:
            return super().features(x)
        levels = []
        current = x
        for stage, enc in enumerate(
            (self.enc1, self.enc2, self.enc3, self.enc4, self.enc5), 1
        ):
            if stage == self.cut + 1:
                if self.parallel:
                    current = self.enc2(self.enc1(F.avg_pool2d(x, self.r)))
                else:
                    current = F.avg_pool2d(current, self.r)
            current = enc(current)
            levels.append(
                F.interpolate(current, scale_factor=self.r, mode="nearest")
                if stage > self.cut
                else current
            )
        return tuple(reversed(levels))

    def decode(self, skips, light=None):
        if self.cut:
            skips = tuple(
                x[:, :, :: self.r, :: self.r] if i < 5 - self.cut else x
                for i, x in enumerate(skips)
            )
        return super().decode(skips, light)
