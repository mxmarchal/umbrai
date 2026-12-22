"""Export straight RGBA from a photograph on a white or near-white field.

The operations are in display space, as for a cutout pasted on a white
background by common image editors. Original straight-RGBA files bypass
the inversion. The optional refinement is only for an inferred matte.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .matte import background


def field(rgb):
    plane, noise = background(rgb)
    if plane is None:
        return np.broadcast_to(np.float32(255), rgb.shape), 0.0
    return plane, noise


def local_max(x, radius):
    """Small separable maximum with edge replication."""
    if radius not in (1, 2, 3):
        raise ValueError("Unexpected filter radius")
    for axis in (1, 0):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        src = np.pad(x, pad, mode="edge")
        x = src[: x.shape[0], : x.shape[1]].copy()
        for k in range(1, 2 * radius + 1):
            crop = src[k : k + x.shape[0]] if axis == 0 else src[:, k : k + x.shape[1]]
            np.maximum(x, crop, out=x)
    return x


def refine(rgb, mask, plane, *, radius=1, mode="peak", noise=0.0, distance=None):
    """Estimate relative coverage using nearby contrast in a narrow edge band.

    A sufficiently dark interior contributes a foreground color anchor. Avoid
    extrapolating this rule across white paint, labels and texture away from
    the background. No colors that are hidden in the target are inspected.
    """
    if mask.shape != rgb.shape[:2] or rgb.shape != plane.shape:
        raise ValueError("Unaligned input")
    if mode not in ("peak", "floor", "adaptive"):
        raise ValueError("Unknown edge strategy")
    if mode == "floor":
        lower = 1 - rgb[..., 0] / plane[..., 0]
        for j in (1, 2):
            np.maximum(lower, 1 - rgb[..., j] / plane[..., j], out=lower)
        return np.maximum(mask, np.where(mask > 0.01, lower, 0))
    if distance is None:
        distance = np.abs(plane[..., 0] - rgb[..., 0])
        for j in (1, 2):
            np.maximum(distance, np.abs(plane[..., j] - rgb[..., j]), out=distance)
    elif distance.shape != mask.shape:
        raise ValueError("Unaligned contrast")
    peak = local_max(distance, radius)
    # Edge regions touching a nearly transparent sample here. Apply to
    # detected foreground only, to avoid amplifying remote JPEG artifacts.
    edge = local_max(mask < 0.065, radius) & (mask > 0.005)
    # A native-resolution border usually occupies <1% of a packshot.
    # Keep the dense calculation for noisy inputs and mixed numeric types.
    sparse = mask.dtype == distance.dtype and np.count_nonzero(edge) < mask.size // 8
    if sparse:
        result = mask.copy()
        idx = np.flatnonzero(edge)
        peak = peak.ravel()[idx]
        distance = distance.ravel()[idx]
        mask = mask.ravel()[idx]
    confidence = np.clip((peak - max(20.0, 5 * noise)) / 50.0, 0, 1)
    ratio = distance / np.maximum(peak, 1)
    if mode == "adaptive":
        # Avoid trust in a peak chosen from a distant, differently colored region.
        # Favor the local edge estimate near a dominant high-contrast transition.
        confidence *= np.clip(0.4 + np.abs(ratio - mask) * 0.6, 0, 1)
    adjusted = mask + confidence * (ratio - mask)
    if sparse:
        result.flat[idx] = adjusted
        return result.clip(0, 1, out=result)
    return np.where(edge, adjusted, mask).clip(0, 1)


def foreground(rgb, mask, plane=None):
    """Recover straight colors at fractional coverage, unchanged at opacity 1."""
    if (
        rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or mask.shape != rgb.shape[:2]
        or (plane is not None and plane.shape != rgb.shape)
    ):
        raise ValueError("Expected aligned RGB and coverage")
    if mask.dtype == np.uint8:
        a = mask
    elif np.issubdtype(mask.dtype, np.floating) and mask.min() >= 0 and mask.max() <= 1:
        a = np.rint(255 * mask).astype("u1")
    else:
        raise ValueError("Expected alpha bytes or a probability")
    out = np.empty((*a.shape, 4), dtype="u1")
    valid = a != 0
    for k in range(3):
        np.multiply(rgb[..., k], valid, out=out[..., k])
    out[..., 3] = a
    idx = np.flatnonzero(valid & (a != 255))
    if idx.size:
        # Use row and column arrays, since plane may be a broadcast colour.
        y, x = np.divmod(idx, a.shape[1])
        bg = np.float32(255) if plane is None else plane[y, x]
        scale = 255 / a[y, x, None].astype("f4")
        out[y, x, :3] = np.rint(bg + (rgb[y, x].astype("f4") - bg) * scale).clip(0, 255)
    return Image.fromarray(out)
