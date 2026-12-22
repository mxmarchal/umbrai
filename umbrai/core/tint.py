"""Optional product colour reflected onto a light studio floor.

The five frozen coefficients are the local-only calibration on 240 training
products in campaign21/results/spill_eval-weights.json (estimated/local).
No dependence on light coordinates, a separate model or a 3D scene.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

LOCAL = (
    0.18734601952006083,
    0.047118568588817515,
    -0.09698996529858145,
    0.18367007309887162,
    -0.05739156548738669,
)


def colour_map(product, offset=0):
    """Premultiplied average colour in a 5x5 neighbourhood on a 32x32 grid."""
    w, h = product.size
    if product.mode != "RGBA" or offset < 0 or 2 * offset >= min(w, h):
        raise ValueError("Need a valid RGBA canvas")
    image = (
        product.crop((offset, offset, w - offset, h - offset)) if offset else product
    )
    # PIL's RGBa mode stores premultiplied components. Transparent RGB
    # values, even if white or saturated, must not affect the estimate.
    thumb = image.convert("RGBa").resize((32, 32), Image.Resampling.BOX)
    x = np.asarray(thumb, dtype="f4") / 255
    x[:, :, :3] -= x[:, :, :3].mean(-1, keepdims=True)
    mean = x[:, :, :3].sum((0, 1)) / max(1e-6, x[:, :, 3].sum())
    z = np.pad(x, ((3, 2), (3, 2), (0, 0))).cumsum(0).cumsum(1)
    pooled = (z[5:, 5:] - z[:-5, 5:] - z[5:, :-5] + z[:-5, :-5]) / 25
    rgb = (pooled[:, :, :3] + 0.05 * mean) / (np.maximum(pooled[:, :, 3:], 0) + 0.05)
    return rgb - rgb.mean(-1, keepdims=True)


def tint(fields, amount, product, strength, *, offset=0):
    """Return per-channel extinction. Mean on white equals neutral opacity."""
    if not 0 <= strength <= 1:
        raise ValueError("Expected colour strength in [0,1]")
    w, h = product.size
    if amount.shape != (h, w):
        raise ValueError("Product size does not match shadow")
    local = colour_map(product, offset)
    # Keep the product-relative canvas independent of the requested export
    # margin. The extended area is lit by the same colour at the nearest edge.
    colour = np.stack(
        [
            np.asarray(
                Image.fromarray(channel).resize(
                    (w - 2 * offset, h - 2 * offset), Image.Resampling.BILINEAR
                )
            )
            for channel in local.transpose(2, 0, 1)
        ],
        axis=-1,
    )
    if offset:
        colour = np.pad(
            colour, ((offset, offset), (offset, offset), (0, 0)), mode="edge"
        )
    d, g, n, t = [fields[k] for k in ("direct", "ambient", "near", "tight")]
    a, b, c, e, f = LOCAL
    level = (a + e * d) * g + (b + f * d) * n + c * t
    rgb = colour * (strength * level)[:, :, None]
    # Chromatic shifts can have either sign. Reduce their amplitude together
    # to keep a valid colour in every channel. Never add light to empty air.
    hi = np.maximum(np.maximum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2])
    lo = np.minimum(np.minimum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2])
    limit = np.minimum(
        amount / np.maximum(hi, 1.0e-8), (1 - amount) / np.maximum(-lo, 1.0e-8)
    )
    return (amount[:, :, None] - rgb * np.clip(limit, 0, 1)[:, :, None]).clip(0, 1)


def layer8(amount):
    """Realize the rounded target sRGB on white exactly via straight RGBA.

    First round each desired attenuation to a byte, then choose the lowest
    feasible alpha. Rounding the straight colour back to eight bits changes
    premultiplied values by strictly less than half a unit at alpha < 255.
    At 255 the unassociated colour is already integral.
    """
    h, w, channels = amount.shape
    if channels != 3:
        raise ValueError("Expected an RGB attenuation")
    result = np.empty((h, w, 4), dtype="u1")
    for start in range(0, h, 192):
        rows = slice(start, start + 192)
        y = np.rint(255 * amount[rows].clip(0, 1)).astype("u2")
        a = np.maximum(np.maximum(y[:, :, 0], y[:, :, 1]), y[:, :, 2])[:, :, None]
        result[rows, :, 3:] = a
        result[rows, :, :3] = ((a - y) * 255 + a // 2) // np.maximum(a, 1)
    return Image.fromarray(result)
