"""Core encoder-decoder blocks and light conditioning for UmbrAI 2.2."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def conv(in_ch: int, out_ch: int, k: int = 3, s: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, k, s, k // 2, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(),
    )


class Residual(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.path = nn.Sequential(
            conv(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.constant_(self.path[-1].weight, 0.5)

    def forward(self, x):
        return F.silu(x + self.path(x))


def light_code(controls: torch.Tensor, cam: bool = False, embedding: str = "smooth"):
    """Encode 4D light controls (dx, dy, softness, inv_height) into smooth features."""
    xy = controls[:, :2]
    r2 = xy.square().sum(1, keepdim=True)
    if embedding == "slope":
        length = (r2 + 1.0e-4).sqrt()
        features = xy, xy / length, 1 / (1 + length), length
    elif embedding in ("smooth", "harmonic"):
        length = (r2 + 0.04).sqrt()
        decay = torch.rsqrt(1 + r2 / 9)
        features = xy * decay, xy / length, torch.rsqrt(1 + r2), length * decay
    elif embedding == "unit":
        z = torch.rsqrt(1 + r2)
        features = xy * z, xy * z.square(), z, (1 - z) * 4 / (1 + z)
    else:
        raise ValueError(f"Unknown light embedding: '{embedding}'")
    offset, unit, near, far = features
    lights = [offset, unit, controls[:, 2:3] * 3, controls[:, 3:4] * 4, near, far]
    if embedding == "harmonic":
        x, y = (xy * torch.rsqrt(r2 + 0.12)).split(1, 1)
        a, b = x, y
        for _ in range(4):
            a, b = a * x - b * y, b * x + a * y
            lights.extend([a, b])
    if cam:
        lights.append(controls[:, 4:7])
    return torch.cat(lights, dim=1)


def up(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, scale_factor=2.0, mode="nearest")


def prepare_input(rgba: torch.Tensor, kind: str = "rgba") -> torch.Tensor:
    if kind == "mask":
        return rgba[:, 3:4]
    if kind == "rgb":
        return 1 - rgba[:, :3]
    if kind == "rgba":
        return torch.cat([1 - rgba[:, :3], rgba[:, 3:4]], 1)
    raise KeyError(kind)


INPUT_CHANNELS = {"mask": 1, "rgb": 3, "rgba": 4}


class Tiny(nn.Module):
    """5-stage encoder-decoder (strides 2..32) with FiLM light conditioning."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.kind = cfg.get("input", "rgba")
        self.cam = bool(cfg.get("camera", False))
        self.cue = cfg.get("cue", "mix")
        self.pose_mix = cfg.get("pose_mix", 0.0)
        self.regress = self.cue in ("auto", "mix")
        if self.cue:
            self.cam = True
        self.embedding = cfg.get("embedding", "smooth")
        self.extra_light = 8 if self.embedding == "harmonic" else 0
        light_dim = (11 if self.cam else 8) + self.extra_light

        c = cfg.get("width", 16)
        a, b, h, j, k = c, 2 * c, 3 * c, 5 * c, 6 * c
        self.widths = [k, j, h, b, a]

        self.enc1 = conv(INPUT_CHANNELS[self.kind], a, 5, 2)
        self.enc2 = nn.Sequential(conv(a, b, 3, 2), conv(b, b))
        self.enc3 = nn.Sequential(conv(b, h, 3, 2), Residual(h))
        self.enc4 = nn.Sequential(conv(h, j, 3, 2), Residual(j))
        self.enc5 = nn.Sequential(conv(j, k, 3, 2), Residual(k))

        self.modulate = nn.Sequential(
            nn.Linear(light_dim, 128),
            nn.SiLU(),
            nn.Linear(128, sum(self.widths) * 2),
        )
        if self.regress:
            self.estimator = nn.Sequential(
                nn.Linear(2 * k, 96), nn.SiLU(), nn.Linear(96, 10)
            )
            bins = (torch.arange(9) + 0.5) * (torch.pi / 18)
            self.register_buffer("directions", torch.stack([bins.sin(), bins.cos()], 1))

        self.bottle = Residual(k)
        self.d4 = nn.Sequential(conv(k + j, j), Residual(j))
        self.d3 = nn.Sequential(conv(j + h, h), conv(h, h))
        self.d2 = nn.Sequential(conv(h + b, b), conv(b, b))
        self.d1 = nn.Sequential(conv(b + a, a), conv(a, a))
        self.final = nn.Conv2d(a, 1, 1)
        nn.init.constant_(self.final.bias, -2.0)

    def features(self, x: torch.Tensor):
        a = self.enc1(x)
        b = self.enc2(a)
        h = self.enc3(b)
        j = self.enc4(h)
        k = self.enc5(j)
        return k, j, h, b, a

    def encode(self, rgba: torch.Tensor):
        levels = self.features(prepare_input(rgba, self.kind))
        aux = {}
        if hasattr(self, "sky") and not self.sky.pose:
            aux["sky"] = self.sky(levels)
        return levels, aux

    def decode(self, skips, light=None):
        k, j, h, b, a = skips
        if light is not None:
            film = self.modulate(light).to(k.dtype)[:, :, None, None]
            pairs = film.split(self.widths * 2, dim=1)

            def mod(feat, idx):
                return feat * (1 + pairs[idx]) + pairs[idx + 5]

            k, j, h, b, a = (mod(v, i) for i, v in enumerate((k, j, h, b, a)))
        x = self.bottle(k)
        x = self.d4(torch.cat((up(x), j), 1))
        x = self.d3(torch.cat((up(x), h), 1))
        x = self.d2(torch.cat((up(x), b), 1))
        x = self.d1(torch.cat((up(x), a), 1))
        return x
