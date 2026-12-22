"""Run the fixed foreground network only where its prediction is useful.

The largest dependency radius is 29 pixels for the key03 model. The
32-pixel margin covers both this context and the phases of its two
strided convolutions. Tile origins are multiples of 4 in image coordinates.
"""

from __future__ import annotations
import numpy as np

from .matte import background, infer_mask, thresholds


CELL = 32
MARGIN = 32


def solid_core(mask):
    """Same interior floor as matte.protect(..., 'inside')."""
    a = np.pad(mask >= 0.95, 1, mode="edge")
    w = a[:, :-2] & a[:, 1:-1] & a[:, 2:]
    return w[:-2] & w[1:-1] & w[2:]


def protect_core(observed, policy):
    """A grey residual cannot explain a strongly coloured or very dark interior."""
    mask = observed[..., 3]
    if policy is True:
        return solid_core(mask)
    if policy is False:
        return np.zeros_like(mask, dtype=bool)
    if policy not in ("neutral", "cautious"):
        raise ValueError("Unknown foreground protection rule")
    # The first planes are the absolute RGB distances from the fitted white.
    a, b, c = np.moveaxis(observed[..., :3], -1, 0)
    peak = np.maximum(np.maximum(a, b), c)
    span = peak - np.minimum(np.minimum(a, b), c)
    dark = peak > (0.46 if policy == "neutral" else 0.24)
    colour = span > 3 / 255 + 0.13 * peak
    return solid_core(np.where(dark | colour, mask, 0.0))


def active(opaque, signal):
    """Coarsen two binary images and expand observed deviations by one cell."""
    if opaque.shape != signal.shape or signal.ndim != 2:
        raise ValueError("Unaligned mask inputs")
    h, w = signal.shape
    margins = ((0, (-h) % CELL), (0, (-w) % CELL))

    def any_blocks(m):
        a = np.pad(m, margins)
        return a.reshape(a.shape[0] // CELL, CELL, -1, CELL).any((1, 3))

    need = any_blocks(~opaque)
    p = np.pad(any_blocks(signal), 1)
    w = p[:, :-2] | p[:, 1:-1] | p[:, 2:]
    return need & (w[:-2] | w[1:-1] | w[2:])


def rectangles(mask):
    """Cover all active cells exactly once.

    At each split, compare the total cost of two child rectangles (including
    context and a small fixed overhead) with one call over the bounding box.
    This avoids both large expanses of empty pixels and many tiny requests.
    """

    def reduce(y, x, b, r):
        if not (0 <= y < b and 0 <= x < r):
            return 0, []
        yy, xx = np.nonzero(mask[y:b, x:r])
        if len(yy) == 0:
            return 0, []
        y, b = int(yy.min() + y), int(yy.max() + y + 1)
        x, r = int(xx.min() + x), int(xx.max() + x + 1)
        dy, dx = b - y, r - x
        cost = (dy + 2) * (dx + 2) + 2
        leaf = cost, [(y, x, b, r)]
        if min(dx, dy) < 1 or max(dx, dy) <= 3 or len(yy) > 0.76 * dx * dy:
            return leaf
        if dy >= dx:
            m = (y + b) // 2
            left, a = reduce(y, x, m, r)
            right, c = reduce(m, x, b, r)
        else:
            m = (x + r) // 2
            left, a = reduce(y, x, b, m)
            right, c = reduce(y, m, b, r)
        if left + right >= cost:
            return leaf
        return left + right, a + c

    return reduce(0, 0, *mask.shape)[1]


def tile_mask(session, observed, *, approximate=False, stats=None, keep_core=True):
    """Return the native matte and protect solid pixels, without any scaling."""
    if observed.dtype != np.float32 or observed.ndim != 3 or observed.shape[-1] != 4:
        raise ValueError("Expected unscaled four-channel features")
    mask = observed[..., 3]
    opaque = protect_core(observed, keep_core)
    if not mask.any():
        return np.zeros_like(mask)
    signal = (mask > 0) if approximate else (observed[:, :, :3] != 0).any(2)
    return _run_cores(session, observed.transpose(2, 0, 1), opaque, signal, stats)


def _run_cores(session, x, opaque, signal, stats):
    """Execute the same rectangles for packed and planar input layouts."""
    h, w = signal.shape
    cores = rectangles(active(opaque, signal))
    # Only pad the far edges, exactly like the dense predictor.
    if h % 4 or w % 4:
        x = np.pad(x, ((0, 0), (0, (-h) % 4), (0, (-w) % 4)))
    result = np.zeros((h, w), dtype="f4")
    count = 0
    for gy, gx, gb, gr in cores:
        y, x0 = gy * CELL, gx * CELL
        b, r = min(h, gb * CELL), min(w, gr * CELL)
        top, left = max(0, y - MARGIN), max(0, x0 - MARGIN)
        local = x[:, top : b + MARGIN, left : r + MARGIN]
        count += int(local.shape[1] * local.shape[2])
        tile = np.ascontiguousarray(local[None])
        pred = session.run(["mask"], {"observed": tile})[0][0, 0]
        result[y:b, x0:r] = pred[y - top : b - top, x0 - left : r - left]
    if stats is not None:
        stats.update(calls=len(cores), fraction=count / (h * w))
    result[opaque] = 1.0
    return result


def planar_input(rgb):
    """Create the standard four channels directly in network memory order.

    Keep unscaled contrast available for tile selection and edge refinement.
    If the corner fit fails, the original keyer uses fixed white thresholds.
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected an RGB uint8 photo")
    plane, noise = background(rgb)
    fallback = plane is None
    if fallback:
        plane = np.broadcast_to(np.float32(255), rgb.shape)
        noise = 0.0
    channels = np.empty((4, *rgb.shape[:2]), dtype="f4")
    for k in range(3):
        np.subtract(plane[..., k], rgb[..., k], out=channels[k])
        np.abs(channels[k], out=channels[k])
    distance = np.maximum(channels[0], channels[1])
    np.maximum(distance, channels[2], out=distance)
    low, high = (4, 20) if fallback else thresholds(distance, noise)
    channels[:3] /= 255
    np.subtract(distance, low, out=channels[3])
    channels[3] /= high - low
    np.clip(channels[3], 0.0, 1.0, out=channels[3])
    return channels, distance, plane, noise


def native_mask(session, rgb, *, stats=None):
    """Compute the protected native matte, retaining the fitted background."""
    x, distance, plane, noise = planar_input(rgb)
    if not x[3].any():
        alpha = np.zeros_like(distance)
    else:
        alpha = _run_cores(session, x, solid_core(x[3]), distance != 0, stats)
    return alpha, plane, noise, distance


def half(rgb):
    """2x2 box reduction, repeat the outermost row and column if needed."""
    h, w = rgb.shape[:2]
    x = np.pad(rgb, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    result = x[::2, ::2].astype(np.uint16)
    result += x[1::2, ::2]
    result += x[::2, 1::2]
    result += x[1::2, 1::2]
    return ((result + 2) // 4).astype(np.uint8)


def lift(field, shape, factor):
    """Bilinear interpolation with pixel centres kept in the same frame."""
    h, w = shape

    def linear(n, source):
        z = ((np.arange(n, dtype="f4") + 0.5) / factor - 0.5).clip(0, source - 1)
        a = z.astype(np.int32)
        b = np.minimum(a + 1, source - 1)
        return a, b, z - a.astype(np.float32)

    x, u, dx = linear(w, field.shape[1])
    y, v, dy = linear(h, field.shape[0])
    tmp = (1 - dx) * field[:, x] + dx * field[:, u]
    return (1 - dy[:, None]) * tmp[y] + dy[:, None] * tmp[v]


def multiscale(session, rgb, observed, policy):
    """Use a wider view to bound the native prediction away from fine edges."""
    factor = 1
    small = rgb
    while max(small.shape[:2]) > 480:
        small = half(small)
        factor *= 2
    protected = policy == "pyramid_colour"
    base = extract(session, small, keep_core=False)
    if factor == 1 or policy == "coarse":
        result = base if factor == 1 else lift(base, rgb.shape[:2], factor)
    else:
        result = tile_mask(session, observed, keep_core=False)
        # Keep the fine edge in a one-cell band. Far from the edge, clip
        # the prediction within the local confidence envelope of the guide.
        h, w = base.shape
        extended = np.pad(base, 1, mode="edge")
        lower, upper = base.copy(), base.copy()
        for j in range(3):
            for i in range(3):
                neighbor = extended[j : j + h, i : i + w]
                np.minimum(lower, neighbor, out=lower)
                np.maximum(upper, neighbor, out=upper)
        np.minimum(result, lift(upper, result.shape, factor), out=result)
        np.maximum(result, lift(lower, result.shape, factor), out=result)
    if protected:
        result[protect_core(observed, "neutral")] = 1.0
    return result


def extract(session, rgb, *, approximate=False, stats=None, keep_core=True):
    observed = infer_mask(rgb, "relative", packed=True)
    if keep_core in ("coarse", "pyramid", "pyramid_colour"):
        if approximate or stats is not None:
            raise ValueError("Multiscale requires exact full input")
        return multiscale(session, rgb, observed, keep_core)
    return tile_mask(
        session, observed, approximate=approximate, stats=stats, keep_core=keep_core
    )
