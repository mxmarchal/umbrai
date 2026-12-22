"""Differentiable 32-ellipsoid volumetric projection head used in Precision 2.2.

Predicts a compact set of anisotropic 3D extinction ellipsoids in product
coordinates, then analytically projects them onto the floor under the requested
light via full perspective Jacobians — providing a geometric shadow prior
without requiring any 3D mesh at inference time.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from torch import nn

from .blocks import Residual, conv


def project(xyz, frame, lamp=None):
    x, y, z = xyz.unbind(-1)
    s, t, q, h, scale, u, v = frame[:, None].unbind(-1)
    center = h * 0.5
    if lamp is None:
        a = x
        b = t * (center - z) - s * y
        w = 1 + q * (t * y + s * (center - z))
        az = torch.zeros_like(x)
        bz = -t
        wz = -q * s
    else:
        dx, dy, _, inv = lamp[:, None].unbind(-1)
        horizon = 1 - inv * z
        depth = y + z * dy
        a = x + z * dx
        b = t * center * horizon - s * depth
        w = horizon + q * (t * depth + s * center * horizon)
        az = dx
        bz = -(inv * t * center + s * dy)
        wz = q * t * dy - inv * (1 + q * s * center)
    gate = ((w - 0.06) / 0.10).clamp(0, 1)
    inv_w = w.clamp_min(0.06).reciprocal()
    a, b = a * inv_w, b * inv_w
    m = scale * inv_w
    px, py = u + scale * a, v + scale * b
    jx = torch.stack((m, -m * a * q * t, m * (az - a * wz)), -1)
    jy = torch.stack((torch.zeros_like(m), -m * (s + b * q * t), m * (bz - b * wz)), -1)
    return px, py, gate, jx, jy


def covariance(jx, jy, basis, z, radius, minimum):
    def transformed(j):
        return (basis * j.unsqueeze(-2)).sum(-1)

    a, b = transformed(jx), transformed(jy)
    xx = a.square().sum(-1) + minimum
    yy = b.square().sum(-1) + minimum
    xy = (a * b).sum(-1)
    if radius is None:
        return xx, xy, yy, torch.ones_like(xx)
    width = (z * radius).square() / 3.0
    det = (xx * yy - xy.square()).clamp_min(minimum**2)
    xx = xx + width * jx[..., :2].square().sum(-1)
    yy = yy + width * jy[..., :2].square().sum(-1)
    xy = xy + width * (jx[..., :2] * jy[..., :2]).sum(-1)
    blurred = (xx * yy - xy.square()).clamp_min(minimum**2)
    return xx, xy, yy, (det / blurred).clamp(1.0e-7, 1).sqrt()


def raster(xyz, basis, mass, frame, grid, side, lamp=None):
    px, py, gate, jx, jy = project(xyz, frame, lamp)
    z = xyz[..., 2]
    minimum = (0.34 / side) ** 2
    radius = lamp[:, 2:3] if lamp is not None else None
    xx, xy, yy, atten = covariance(jx, jy, basis, z, radius, minimum)
    x = grid[0] - px.unsqueeze(-1)
    y = grid[1] - py.unsqueeze(-1)
    slope = xy / yy
    var = (xx - xy * slope).clamp_min(minimum)
    power = (x - slope.unsqueeze(-1) * y).square() / var.unsqueeze(-1)
    power = power + y.square() / yy.unsqueeze(-1)
    value = (mass * gate * atten).unsqueeze(-1) * (-0.5 * power).exp()
    total = value.sum(1, keepdim=True)
    opacity = (1 - (-total).exp()).reshape(-1, 1, side, side)
    return opacity, value, total


def axes(raw):
    rx, ry, rz, rot, tx, ty = raw.unbind(-1)
    rx, ry, rz = (0.009 + 0.27 * (r - 1.15).sigmoid() for r in (rx, ry, rz))
    phi = 0.5 * math.pi * rot.tanh()
    c, s = phi.cos(), phi.sin()
    zero = torch.zeros_like(rx)
    a = torch.stack((rx * c, rx * s, zero), -1)
    b = torch.stack((-ry * s, ry * c, zero), -1)
    k = torch.stack((rz * tx.tanh(), rz * ty.tanh(), rz), -1)
    return torch.stack((a, b, k), -2)


def unit_grid(side: int) -> torch.Tensor:
    q = (torch.arange(side, dtype=torch.float32) + 0.5) / side
    return torch.stack(torch.meshgrid(q, q, indexing="xy")).reshape(2, -1)


def mask_box(alpha, axis):
    keep = alpha > 0.45
    lo = torch.where(keep, axis, 1.0).amin(-1)
    hi = torch.where(keep, axis, 0.0).amax(-1)
    size = (hi - lo + 1.0 / axis.shape[-1]).clamp_min(0.0)
    return size, 0.5 * (lo + hi)


class Volumes(nn.Module):
    def __init__(self, widths, cfg: dict):
        super().__init__()
        count = cfg["ellipsoids"]
        dim = cfg.get("dim", 256)
        self.mode = cfg.get("volume_mode", "fusion")
        self.stop = bool(cfg.get("volume_stop"))
        self.anchor = bool(cfg.get("volume_anchor"))
        self.side = dim // 4
        self.count = count
        self.register_buffer("grid", unit_grid(self.side), persistent=False)
        self.register_buffer(
            "axis", (torch.arange(dim, dtype=torch.float32) + 0.5) / dim, persistent=False
        )
        seeds = unit_grid(4).T.repeat_interleave(count // 16, dim=0)
        self.register_buffer("seeds", seeds, persistent=False)
        self.box = nn.Sequential(
            nn.Linear(widths[0] * 2, 64), nn.SiLU(), nn.Linear(64, 3)
        )
        self.attributes = nn.Sequential(
            conv(widths[0] + 2, 64, 1),
            Residual(64),
            nn.Conv2d(64, (count // 16) * 10, 1),
        )
        self.register_buffer(
            "centers", unit_grid(4).reshape(1, 2, 4, 4) - 0.5, persistent=False
        )
        if self.mode != "auxiliary":
            self.fuse = nn.Sequential(conv(4, 16), Residual(16))
            self.patch = conv(16, widths[3], 1)
            self.wide = conv(16, widths[2], 1)

    def describe(self, rgba, k, view):
        a = rgba[:, 3]
        w, u = mask_box(a.amax(-2), self.axis)
        h, v = mask_box(a.amax(-1), self.axis)
        span = torch.maximum(w, h).clamp_min(0.04)
        scale, dx, dy = (
            self.box(torch.cat((k.mean((2, 3)), k.amax((2, 3))), 1)).float().unbind(-1)
        )
        center = torch.stack(
            (
                span * (1.1 * scale.tanh()).exp(),
                u + 0.4 * span * dx.tanh(),
                v + 0.4 * span * dy.tanh(),
            ),
            -1,
        )
        frame = torch.cat((view, center), 1)
        if self.side > 32:
            k = F.avg_pool2d(k, self.side // 32)
        grid = self.centers.expand(k.shape[0], -1, -1, -1)
        z = self.attributes(torch.cat([k.float(), grid], 1)).float()
        z = z.permute(0, 2, 3, 1).reshape(-1, self.count, 10)
        xy = 0.65 * z[..., :2].tanh()
        if self.anchor:
            sx, sy = self.seeds.unbind(-1)
            origin = torch.stack([sx - 0.5, 0.5 - sy], -1)
            xy = (0.68 * xy + origin).clamp(-0.69, 0.69)
        height = view[:, 3:4] * z[..., 2].sigmoid()
        xyz = torch.cat([xy, height.unsqueeze(-1)], -1)
        return xyz, axes(z[..., 3:9]), 3.0 * z[..., 9].sigmoid(), frame

    def forward(self, rgba, skips, aux, controls):
        xyz, basis, mass, frame = self.describe(rgba, skips[0], aux["view_used"])
        args = xyz, basis, mass, frame, self.grid, self.side
        aux["volume_frame"] = frame[:, 4:]
        if self.training:
            aux["volume_photo"] = raster(*args)[0]
        shadow, values, total = raster(*args, controls[:, :4])
        aux["volume_shadow"] = shadow
        if self.mode == "auxiliary":
            return skips
        z = xyz[..., 2:3]
        layers = torch.cat((z, (-z * 14).exp()), -1)
        with torch.autocast("cuda", enabled=False):
            means = layers.transpose(1, 2) @ values / (total + 0.05)
        patches = torch.cat(
            [
                shadow,
                total.reshape_as(shadow).log1p(),
                means.reshape(-1, 2, self.side, self.side),
            ],
            1,
        )
        features = self.fuse(patches.detach() if self.stop else patches)
        k, j, h, b, a = skips
        return (
            k,
            j,
            h + self.wide(F.avg_pool2d(features, 2)),
            b + self.patch(features),
            a,
        )
