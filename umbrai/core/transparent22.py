"""Write a standalone black RGBA shadow with bounded strip storage.

Use the same inference, contrast and edge gate as the full compositor.
Preserve the covered portion of the ground shadow for later recomposition.
A caller that only needs a PNG does not need the 5 full float images, an
enlarged foreground or the composed product. No PyTorch or network access.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from PIL import Image

from .portable import cubic_weights, fade, interpolate
from .studio21 import STYLES, composition
from .studio22 import BLANK, FADE, Boundary, Light, continuation, windows

DEFAULT_LIGHT = Light()


@dataclass
class Shadow:
    shadow: Image.Image
    metadata: dict


class Strip:
    """Keep x-interpolated rows. Interpolate y only within the active strip."""

    def __init__(self, area, source, size, names):
        self.area = area
        left, top, right, bottom = area.bounds
        self.x, self.y = max(0, left), max(0, top)
        self.r, self.b = min(size[0], right), min(size[1], bottom)
        if self.x >= self.r or self.y >= self.b:
            return
        h, w = source[names[0]].shape
        xx = cubic_weights(self.x - left, self.r - self.x, w, area.size)
        self.yy = cubic_weights(self.y - top, self.b - self.y, h, area.size)
        self.fields = {
            key: interpolate(np.ascontiguousarray(source[key].T), *xx).T.copy()
            for key in names
        }

    def paint(self, dest, start, end, gain=None):
        a, b = max(start, self.y), min(end, self.b)
        if self.x >= self.r or a >= b:
            return
        yr = tuple(v[a - self.y : b - self.y] for v in self.yy)
        if gain is not None:
            weight = fade(self.area, self.x, a, self.r - self.x, b - a)
            if gain != 1:
                weight *= gain
        for key, src in self.fields.items():
            dst = dest[key][a - start : b - start, self.x : self.r]
            data = interpolate(src, *yr)
            np.clip(data, 0, 1, out=data)
            if gain is None:
                dst[:] = data
            else:
                dst += weight * (data - dst)


class Extra:
    def __init__(self, size, direct, area, old, amount, *, fade_edges=False):
        self.extra = Strip(area, {"direct": direct}, size, ("direct",))
        self.boundary = Boundary(size, area.bounds) if fade_edges else None
        self.amount = amount

        def distance(n, origin):
            coord = (np.arange(n, dtype="f4") + 0.5 - origin) / (old[2] - old[0])
            return 0.5 - abs(coord - 0.5)

        self.x = distance(size[0], old[0])
        self.y = distance(size[1], old[1])

    def paint(self, plane, start, end):
        edge = np.minimum(self.x, self.y[start:end, None])
        f = np.clip((edge - BLANK) / FADE, 0, 1)
        weight = self.amount * (1 - f * f * (3 - 2 * f))
        if not weight.any():
            return
        aux = np.zeros_like(plane)
        self.extra.paint({"direct": aux}, start, end)
        if self.boundary:
            self.boundary.paint(aux, start)
        plane += weight * (aux - plane)


def channels(style, weights):
    if style == "linear":
        if weights is not None:
            raise ValueError("Linear style uses fixed weights")
        return ("direct", "ambient")
    if style not in STYLES:
        raise ValueError("Unknown composition style")
    _, near, tight = weights if weights is not None else STYLES[style]
    return ("direct",) + (("near",) if near else ()) + (("tight",) if tight else ())


def raster(
    areas,
    raw,
    gains,
    size,
    tail,
    style,
    strength,
    weights,
    *,
    pixels=131072,
    fade_edges=False,
):
    names = channels(style, weights)
    layers = [
        Strip(win, data, size, names) for win, data in zip(areas, raw, strict=True)
    ]
    extra = Extra(size, *tail, fade_edges=fade_edges) if tail is not None else None
    boundary = Boundary(size, areas[0].bounds) if fade_edges else None
    width, height = size
    step = max(1, pixels // width)
    alpha = np.empty((height, width), dtype="u1")
    for start in range(0, height, step):
        end = min(height, start + step)
        parts = {k: np.zeros((end - start, width), dtype="f4") for k in names}
        for i, item in enumerate(layers):
            blend = None if i == 0 else gains[i] if gains is not None else 1
            item.paint(parts, start, end, blend)
        if boundary:
            boundary.paint(parts["direct"], start)
        if extra:
            extra.paint(parts["direct"], start, end)
        values = composition(parts, style, strength, weights)
        alpha[start:end] = np.rint(255.0 * np.clip(values, 0, 1)).astype("u1")
    shadow = Image.new("RGBA", size, 0)
    shadow.putalpha(Image.fromarray(alpha))
    return shadow


def shadow_only(
    model,
    product,
    light=DEFAULT_LIGHT,
    *,
    padding=0.0,
    relay=True,
    preserve=True,
    fade_edges=True,
    framing="standard",
    style="studio",
    strength=1.0,
    weights=None,
):
    """Return shadow RGBA and positioning metadata. Input is a prepared product.

    The alpha remains nonzero under the foreground. Put the cutout at the
    returned integer offset with ordinary source-over. Foreground corrections
    like inner shading and coloured bounce require the full Studio path.
    """
    channels(style, weights)
    if not 0 <= strength <= 1:
        raise ValueError("Strength must be in [0,1]")
    areas, raw, gains, meta = windows(model, product, light, padding, framing)
    tail = None
    if relay and light.policy == "pair":
        tail = continuation(
            model, product, light, meta, raw[0], preserve, fade_edges=fade_edges
        )
    start = perf_counter()
    image = raster(
        areas,
        raw,
        gains,
        meta["size"],
        tail,
        style,
        strength,
        weights,
        fade_edges=meta.get("relay", {}).get("softened", False),
    )
    meta.update(
        style=style,
        strength=strength,
        weights=weights,
        shadow_only=True,
        restore_s=meta["restore_s"] + perf_counter() - start,
    )
    return Shadow(image, meta)
