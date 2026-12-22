"""Conditional continuation of the direct shadow beyond the photo.

The 2.1 input, camera extraction, foreground layers and export contract remain
unchanged. Extrapolation is only requested where there is both room for it in
the output canvas and a signal at the edge of the wide prediction. No torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .portable import cubic_weights, interpolate
from .product import Window, box, window_for_box
from .studio21 import Light as LegacyLight
from .studio21 import _predict_windows, _restore_fields, prepare, sharpen

__all__ = ["Light", "predict", "prepare"]

FADE = 0.032
BLANK = 0.015
GATE = 0.36
RIM = 0.035


@dataclass(frozen=True)
class Light(LegacyLight):
    contrast: float = 2.7


def displaced(bounds, controls, *, anchored=False):
    """Same camera-independent shift as range22.opposed_window on GPU."""
    l, t, r, b = bounds
    if anchored:
        area = displaced((0, 0, r - l, b - t), controls)
        return Window(l + area.left, t + area.top, area.size)
    u, v = np.array(controls[:2], dtype="f4")
    scale = np.float32(0.209) / np.sqrt(1.0 + u * u + 0.36 * v * v)
    x, y = 0.5 - u * scale, 0.46 + 0.6 * v * scale
    side = max(1, round(np.float32(max(r - l, b - t)) / np.float32(0.24)))
    return Window(
        round((l + r) * 0.5 - x * side), round((t + b) * 0.5 - y * side), side
    )


def gate(direct):
    k = max(1, round(direct.shape[0] / 64))
    peak = max(
        float(v.max()) for v in (direct[:k], direct[-k:], direct[:, :k], direct[:, -k:])
    )
    t = min(1.0, max(0.0, (peak - GATE / 4) / (0.75 * GATE)))
    return peak, t * t * (3 - 2 * t)


def clearance(bounds, size, offset=0):
    x, y, r, b = bounds
    w, h = size
    return min(offset - x, offset - y, r - offset - w, b - offset - h) + 0.5


class Boundary:
    """Smooth the edge of a *model window*, never the requested canvas."""

    def __init__(self, size, bounds):
        left, top, right, bottom = bounds
        if right - left != bottom - top or right <= left:
            raise ValueError("Expected a square window")
        width = (right - left) * RIM

        def axis(n, a, b):
            u = np.arange(n, dtype="f4") + 0.5
            return np.clip(np.minimum(u - a, b - u) / width, 0, 1)

        self.x = axis(size[0], left, right)
        self.y = axis(size[1], top, bottom)

    def paint(self, plane, start):
        x = np.minimum(self.x, self.y[start : start + len(plane), None])
        plane *= x * x * (3 - 2 * x)


def extend(plane, direct, area, old, amount, *, fade_edges=False):
    """In-place relay in strips. Outside the shifted frame the target is 0.

    Near and wide are nested well inside the non-fading region, so blending
    after restoring the pair is equivalent to blending the two outer maps
    first. Avoid a second full-size float canvas.
    """
    if not 0 <= amount <= 1:
        raise ValueError("Expected a unit activation")
    rows, cols = plane.shape
    end_fade = Boundary((cols, rows), area.bounds) if fade_edges else None
    left, top, r, b = area.bounds
    x, y = max(0, left), max(0, top)
    r, b = min(cols, r), min(rows, b)
    size = old[2] - old[0]

    def border(n, origin):
        u = (np.arange(n, dtype="f4") + 0.5 - origin) / size
        return 0.5 - abs(u - 0.5)

    u, v = border(cols, old[0]), border(rows, old[1])
    if x < r and y < b:
        xx = cubic_weights(x - left, r - x, direct.shape[1], area.size)
        yy = cubic_weights(y - top, b - y, direct.shape[0], area.size)
        src = interpolate(np.ascontiguousarray(direct.T), *xx).T.copy()

    step = max(1, 131072 // cols)
    for start in range(0, rows, step):
        end = min(start + step, rows)
        part = plane[start:end]
        fade = np.minimum(u, v[start:end, None])
        fade = np.clip((fade - BLANK) / FADE, 0, 1)
        weight = amount * (1 - fade * fade * (3 - 2 * fade))
        if not weight.any():
            continue
        far = np.zeros_like(part)
        a, z = max(y, start), min(b, end)
        if x < r and a < z:
            band = tuple(value[a - y : z - y] for value in yy)
            far[a - start : z - start, x:r] = interpolate(src, *band).clip(0, 1)
        if end_fade is not None:
            end_fade.paint(far, start)
        part += weight * (far - part)


LAYOUTS = {
    "wide31": ((0.31, 0.43, 1), (0.52, 0.50, 1)),
    "cascade": ((0.24, 0.43, 1), (0.44, 0.50, 1), (0.64, 0.50, 1)),
    "mix": ((0.24, 0.43, 1), (0.44, 0.50, 1), (0.64, 0.50, 0.55)),
}


def layout(alpha, framing, *, bounds=None):
    if framing == "standard":
        return None
    if bounds is None:
        bounds = box(alpha)
    if framing == "anchored":
        # Round offsets from the product. Odd changes of the canvas origin
        # must not affect which half-pixel ties move to the even coordinate.
        l, t, r, b = bounds
        plan = LAYOUTS["mix"]
        local = [
            window_for_box((0, 0, r - l, b - t), fill, (0.5, center))
            for fill, center, _ in plan
        ]
        return (
            [Window(l + a.left, t + a.top, a.size) for a in local],
            [gain for _, _, gain in plan],
        )
    if framing not in LAYOUTS:
        raise ValueError("Unknown 2.2 crop sequence")
    plan = LAYOUTS[framing]
    return (
        [window_for_box(bounds, fill, (0.5, center)) for fill, center, _ in plan],
        [gain for _, _, gain in plan],
    )


def windows(model, product, light, padding, framing):
    capture = getattr(model, "capture_window", None)
    bounds = model.bounds if capture is not None else None
    plan = layout(product.alpha, framing, bounds=bounds)
    parts = _predict_windows(
        model, product, light, padding, product.alpha, layout=plan, capture=capture
    )
    meta = parts[-1]
    meta["framing"] = framing
    if plan is not None:
        meta["gains"] = list(plan[1])
    return parts


def continuation(model, product, light, meta, outer, preserve, *, fade_edges=True):
    """Share edge detection and optional extra inference with the striped writer."""
    start = perf_counter()
    offset = meta["offset"][0]
    old = meta["windows"][0]
    peak, amount = gate(outer["direct"])
    margin = (old[2] - old[0]) * (BLANK + FADE)
    touches = clearance(old, meta["original"], offset) <= margin + 1.0e-4
    inside = clearance(old, meta["size"]) > margin + 1.0e-4
    audit = {
        "peak": peak,
        "activation": amount,
        "protected": bool(preserve),
        "touches": touches,
        "softened": bool(fade_edges and not inside and not (touches and preserve)),
    }
    meta["relay"] = audit
    if not amount:
        audit["state"] = "empty"
    elif inside:
        audit["state"] = "inside"
    elif touches and preserve:
        audit["state"] = "protected"
    else:
        control = np.asarray(meta["controls"], dtype="f4")
        area = displaced(
            box(product.alpha), control, anchored=meta.get("framing") == "anchored"
        )
        rgba = area.model_image(
            product.photo, product.alpha, model.side, light.sampling
        )
        np.maximum(rgba[:, :, :3], 255 - rgba[:, :, 3:], out=rgba[:, :, :3])
        direct = model.predict(rgba, control)["direct"]
        direct = sharpen(
            direct, rgba[:, :, 3].astype("f4") / 255, control[2], light.contrast
        )
        win = Window(area.left + offset, area.top + offset, area.size)
        audit.update(state="active", window=win.bounds)
        meta["forward_calls"] += 1
        meta["inference_s"] += perf_counter() - start
        audit["seconds"] = perf_counter() - start
        return direct, win, old, amount
    audit["seconds"] = perf_counter() - start
    return None


def predict(
    model,
    product,
    light=Light(),
    *,
    padding=0.0,
    relay=True,
    preserve=True,
    fade_edges=True,
    framing="standard",
):
    """Return a studio prediction fit for recomposition and RGBA export.

    With preserve=True the extension must leave the original photo exactly
    unchanged versus the same light with relay disabled. For a tiny or
    off-centre subject, pass preserve=False to continue *inside* the photo.
    """
    parts = windows(model, product, light, padding, framing)
    result = _restore_fields(model, product, *parts)
    if not relay or light.policy != "pair":
        return result
    meta = result.metadata
    tail = continuation(
        model, product, light, meta, parts[1][0], preserve, fade_edges=fade_edges
    )
    start = perf_counter()
    soften = meta["relay"]["softened"]
    if soften:
        original = Boundary(meta["size"], meta["windows"][0])
        direct = result.fields["direct"]
        step = max(1, 131072 // direct.shape[1])
        for i in range(0, len(direct), step):
            original.paint(direct[i : i + step], i)
    if tail is not None:
        extend(result.fields["direct"], *tail, fade_edges=soften)
    elapsed = perf_counter() - start
    meta["restore_s"] += elapsed
    meta["relay"]["seconds"] += elapsed
    return result
