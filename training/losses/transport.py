"""Match where the energy removed by the object ends up on a white receiver.

Compare 1-D projections of two opacity fields, or their spatial variation.
The line integral is accumulated with linear splats into adjacent bins.
Normalizing each histogram separates the movement of opacity from its mass.
All operations are training-only and work under CUDA graph capture.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def headings(x, controls, mode):
    """Unit image-plane directions. The second axis is perpendicular."""
    n = len(x)
    if mode == "light":
        if controls.shape != (n, 11):
            raise ValueError("Ground-plane directions need training cameras")
        # The scene stores the sine of the camera elevation at position four.
        # At zenith the direction is undefined. Horizontal is a finite fallback.
        a = torch.atan2(-controls[:, 1] * controls[:, 4], controls[:, 0])
        return torch.stack((a, a + math.pi / 2), 1)
    if mode not in ("cardinal", "octave"):
        raise ValueError("Unknown projection directions")
    k = 2 if mode == "cardinal" else 8
    return (torch.arange(k, device=x.device) * (math.pi / k))[None].expand(n, k)


def project(x, angles, side=32):
    """Input [batch, channels, height, width], output line integrals by channel.

    Pixel centres on a unit square project into [-sqrt(0.5), sqrt(0.5)].
    Choose exactly one side-th of the unit square per bin.
    """
    n, channels, h, w = x.shape
    if h != w or side <= 1 or h % side or angles.ndim != 2 or len(angles) != n:
        raise ValueError("Expected matched square images and angles")
    b = math.ceil(side * math.sqrt(0.5))
    coords = torch.arange(side, device=x.device) + (0.5 - side / 2)
    a = angles[:, :, None, None].float()
    u = (a.cos() * coords + a.sin() * coords[:, None] + b).flatten(2)
    lower = u.floor()
    i = lower.long().unsqueeze(1).expand(-1, channels, -1, -1)
    r = (u - lower)[:, None]
    pooled = F.avg_pool2d(x.float(), h // side).flatten(2) / side**2
    px = pooled[:, :, None, :]
    hist = px.new_zeros(n, channels, angles.size(1), 2 * b + 1)
    hist.scatter_add_(3, i, px * (1 - r))
    hist.scatter_add_(3, i + 1, px * r)
    return hist


def weight(x, alpha, what):
    if what == "direct":
        return x * (1 - alpha)
    if what == "full":
        return x
    if what != "edges":
        raise ValueError("Unknown projected density")
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()
    a = 1 - alpha
    dx = gx * a[:, :, :, 1:] * a[:, :, :, :-1]
    dy = gy * a[:, :, 1:, :] * a[:, :, :-1, :]
    # Split each finite difference equally over its endpoints. Avoid adding
    # edges on the cut of the cast at a frame boundary or product outline.
    return (
        F.pad(dx, (0, 1))
        + F.pad(dx, (1, 0))
        + F.pad(dy, (0, 0, 0, 1))
        + F.pad(dy, (0, 0, 1, 0))
    ) * (0.5 * x.shape[-1])


def distance(pred, truth, alpha, controls, cfg):
    """A discrete sliced Wasserstein-1 distance, with visible mass gating."""
    side = cfg.get("transport_side", 32)
    angles = headings(pred, controls, cfg.get("transport_axes", "octave"))
    what = cfg.get("transport_map", "direct")
    if pred.shape != truth.shape or pred.shape != alpha.shape or pred.shape[1] != 1:
        raise ValueError("Expected one opacity plane per prediction and target")
    data = weight(torch.cat((pred, truth), 1), alpha, what)
    p, t = project(data, angles, side).unbind(1)
    floor = 0.2 if what == "edges" else 0.01
    a, b = p.sum(2, keepdim=True), t.sum(2, keepdim=True)
    # Low-mass cases are downweighted. Avoid exploding derivatives for
    # near-empty predictions and retain the existing pixelwise losses.
    delta = p / a.clamp_min(floor / 20) - t / b.clamp_min(floor / 20)
    emd = delta.cumsum(2)[:, :, :-1].abs().sum(2) / side
    w = (((a.detach() * b).sqrt()) / floor).clamp_max(1).squeeze(2)
    return (w * emd).mean()
