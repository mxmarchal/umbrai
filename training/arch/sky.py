"""Lamp-independent ambient, diffuse contact, tight contact, and inner-skin decoder."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .blocks import conv, up


class Sky(nn.Module):
    """Decode diffuse ambient occlusion and nested contact horizons from encoder skips."""

    def __init__(self, widths, w: int = 8, detached: bool = False, outputs: int = 1, pose: bool = False):
        super().__init__()
        k, j, h, b, a = widths
        self.detached = detached
        self.low = conv(k, 4 * w, 1)
        self.mid = conv(4 * w + j, 4 * w)
        self.fuse = conv(4 * w + h, 3 * w)
        self.local = nn.Sequential(conv(3 * w + b, 2 * w), conv(2 * w, 2 * w))
        self.high = nn.Sequential(
            conv(2 * w + a, w), conv(w, w), nn.Conv2d(w, outputs, 1)
        )
        nn.init.constant_(self.high[-1].bias, -2.0)
        self.pose = pose
        if pose:
            self.widths = widths
            self.condition = nn.Sequential(
                nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 2 * sum(widths))
            )

    def forward(self, levels, geometry=None):
        if self.detached:
            levels = tuple(x.detach() for x in levels)
        if self.pose:
            values = self.condition(geometry.detach() if self.detached else geometry)
            codes = values.to(levels[0].dtype)[:, :, None, None].split(
                self.widths * 2, dim=1
            )
            levels = [
                level * (1 + codes[i]) + codes[i + 5] for i, level in enumerate(levels)
            ]
        k, j, h, b, a = levels
        z = self.low(k)
        for layer, skip in (
            (self.mid, j),
            (self.fuse, h),
            (self.local, b),
            (self.high, a),
        ):
            z = layer(torch.cat((up(z), skip), 1))
        return F.interpolate(
            z.float(), scale_factor=2.0, mode="bilinear", align_corners=False
        )


class ContactDecoder(nn.Module):
    """Monotonically nested (ambient >= near >= tight) + optional inner skin decoder."""

    def __init__(self, widths, cfg: dict):
        super().__init__()
        self.mode = cfg["local_ao"]
        self.pose = bool(cfg.get("sky_pose", False))
        self.skin = bool(cfg.get("skin"))
        outputs = 3 + int(self.skin)
        width = cfg.get("sky_width", 8)
        self.shared = Sky(
            widths,
            w=width,
            outputs=outputs,
            pose=self.pose,
            detached=bool(cfg.get("detach_sky", False)),
        )
        self.separate = None

    def forward(self, levels, geometry=None):
        z = self.shared(levels, geometry)
        if self.mode == "nested":
            # Enforce ambient >= near >= tight in log-odds space.
            sky = z[:, :1]
            near = sky - F.softplus(z[:, 1:2] + 2.0)
            tight = near - F.softplus(z[:, 2:3] + 2.0)
            return torch.cat((sky, near, tight, z[:, 3:]), 1) if self.skin else torch.cat((sky, near, tight), 1)
        return z

    def separate_layers(self, aux: dict) -> None:
        z = aux["sky"]
        aux["sky"] = z[:, :1]
        aux["near"] = z[:, 1:2]
        aux["tight"] = z[:, 2:3]
        if self.skin:
            aux["skin"] = z[:, 3:4]
