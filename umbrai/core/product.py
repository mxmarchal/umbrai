"""White-background product, framing and compositing. CPU, Pillow and NumPy only.

The model sees sRGB on white plus a separate straight alpha. We modify
only exposed white background, never the fully opaque object.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from PIL import Image, ImageOps


def white_mask(im: Image.Image, low=4, high=20):
    """Simple soft threshold for an already white studio background."""
    if not (0 <= low < high <= 255):
        raise ValueError("Invalid white thresholds")
    x = np.asarray(im.convert("RGB"), dtype=np.uint8)
    d = 255.0 - x.min(axis=-1).astype(np.float32)
    a = np.clip((d - low) / (high - low), 0.0, 1.0)
    return Image.fromarray(np.rint(a * 255).astype("uint8"))


def read_product(path, mask=None, method="default"):
    with Image.open(path) as f:
        rgba = ImageOps.exif_transpose(f).convert("RGBA")
    rgb = rgba.convert("RGB")
    provided = rgba.getchannel("A")
    has_alpha = provided.getextrema()[0] < 255
    if has_alpha:
        rgb = Image.composite(rgb, Image.new("RGB", rgb.size, "white"), provided)
    if mask is not None:
        with Image.open(mask) as source:
            alpha = ImageOps.exif_transpose(source).convert("L")
        if alpha.size != rgb.size:
            raise ValueError("Photo and mask sizes differ")
    elif has_alpha:
        alpha = provided
    elif callable(method):
        alpha = Image.fromarray(np.rint(method(np.asarray(rgb)) * 255).astype("uint8"))
    elif method == "relative":
        from .matte import infer_mask

        estimated = infer_mask(np.asarray(rgb), method)
        alpha = Image.fromarray(np.rint(estimated * 255).astype("uint8"))
    elif method != "default":
        raise ValueError("Unknown mask policy")
    else:
        alpha = white_mask(rgb)
    return rgb, alpha


def box(alpha):
    """Threshold only for framing. Filter isolated speckles near the edges."""
    # Thresholding a median of nine is a majority vote. Reproduce edge
    # replication and avoid sorting nine bytes at every output pixel.
    data = np.pad((np.asarray(alpha) >= 96).astype(np.uint8), 1, mode="edge")
    rows = data[:, :-2] + data[:, 1:-1] + data[:, 2:]
    core = Image.fromarray(rows[:-2] + rows[1:-1] + rows[2:] >= 5)
    bbox = core.getbbox() or alpha.getbbox()
    if bbox is None:
        raise ValueError("No object found. Supply a separate white-on-black mask.")
    return bbox


@dataclass(frozen=True)
class Window:
    left: int
    top: int
    size: int

    @property
    def bounds(self):
        return (self.left, self.top, self.left + self.size, self.top + self.size)

    def extract(self, im, dim, white=False):
        """Use a square window, extended with the background when needed."""
        # Compose in resized coordinates. Work stays bounded even for very
        # large product photos, and the same transform applies to the mask.
        x, y, r, b = self.bounds
        a = max(x, 0)
        t = max(y, 0)
        e = min(r, im.width)
        f = min(b, im.height)
        scale = dim / self.size
        left, top, right, bottom = [
            round(v * scale) for v in (a - x, t - y, e - x, f - y)
        ]
        color = "white" if white else "black"
        canvas = Image.new(im.mode, (dim, dim), color)
        if right > left and bottom > top and e > a and f > t:
            crop = im.resize(
                (right - left, bottom - top), Image.Resampling.LANCZOS, box=(a, t, e, f)
            )
            canvas.paste(crop, (left, top))
        return canvas

    def aligned(self, im, dim, white=False, kernel="lanczos"):
        """Resize with a fractional source box, retaining exact output centers.

        A large physical window can exceed the input area many times over.
        Copy only the overlap and enough white pixels for filter support.
        """
        filters = {
            "lanczos": Image.Resampling.LANCZOS,
            "cubic": Image.Resampling.BICUBIC,
            "linear": Image.Resampling.BILINEAR,
            "nearest": Image.Resampling.NEAREST,
        }
        if dim < 1 or self.size < 1 or kernel not in filters:
            raise ValueError("Invalid window sampling")
        color = "white" if white else "black"
        scale = self.size / dim
        margin = math.ceil(3 * max(1, 1 / scale)) + 1

        def bounds(offset, width):
            lo = max(0, math.floor(-offset / scale) - margin)
            hi = min(dim, math.ceil((width - offset) / scale) + margin)
            a = (offset * dim + lo * self.size) / dim
            b = (offset * dim + hi * self.size) / dim
            return lo, hi, a, b

        left, right, a, b = bounds(self.left, im.width)
        top, bottom, c, d = bounds(self.top, im.height)
        canvas = Image.new(im.mode, (dim, dim), color)
        if left >= right or top >= bottom:
            return canvas
        x, y = math.floor(a), math.floor(c)
        pad = Image.new(im.mode, (math.ceil(b) - x, math.ceil(d) - y), color)
        pad.paste(im, (-x, -y))
        resized = pad.resize(
            (right - left, bottom - top),
            filters[kernel],
            box=(a - x, c - y, b - x, d - y),
        )
        canvas.paste(resized, (left, top))
        return canvas

    def model_image(self, photo, alpha, dim, sampling="rounded"):
        if sampling == "rounded":
            rgb = self.extract(photo, dim, True)
            a = self.extract(alpha, dim, False)
        else:
            rgb = self.aligned(photo, dim, True, sampling)
            a = self.aligned(alpha, dim, False, sampling)
        return np.concatenate([np.asarray(rgb), np.asarray(a)[..., None]], 2)

    def restore(self, shadow, size):
        """Return the predicted scalar shadow in the original pixel frame."""
        sh = Image.fromarray(np.asarray(shadow, dtype="f4"))
        q = sh.width / self.size
        return sh.transform(
            size,
            Image.Transform.AFFINE,
            (q, 0, -q * self.left, 0, q, -q * self.top),
            resample=Image.Resampling.BICUBIC,
            fillcolor=0.0,
        )


def window(alpha, fill=0.52, center=(0.5, 0.5)):
    return window_for_box(box(alpha), fill, center)


def window_for_box(bounds, fill, center, *, mirror_center=False):
    if not 0.1 <= fill <= 1 or not all(0 <= v <= 1 for v in center):
        raise ValueError("Invalid product framing")
    x, y, r, b = bounds
    width = max(r - x, b - y)
    if mirror_center:
        if center[0] != 0.5:
            raise ValueError("A symmetric frame requires horizontal centring")
        parity = (r - x) % 2
        side = round((width / fill - parity) * 0.5) * 2 + parity
    else:
        side = round(width / fill)
    return Window(
        round((x + r) * 0.5 - center[0] * side),
        round((y + b) * 0.5 - center[1] * side),
        side,
    )


def composite(photo, alpha, shadow, strength=0.64):
    """sRGB contact sheet convention. Supply a full shadow, before masking."""
    if not 0 <= strength <= 1:
        raise ValueError("Intensity must be in [0,1]")
    if photo.size != alpha.size or np.shape(shadow) != (photo.height, photo.width):
        raise ValueError("Image and shadow sizes differ")
    rgb = np.array(photo, dtype=np.uint8)
    a = np.asarray(alpha)
    density = np.asarray(shadow, dtype=np.float32)
    rows = max(1, 262144 // photo.width)
    for y in range(0, photo.height, rows):
        band = slice(y, y + rows)
        amount = np.clip(density[band], 0, 1)
        amount *= strength
        amount *= 255.0 - a[band].astype(np.float32)
        color = rgb[band] - amount[..., None]
        np.clip(color, 0, 255, out=color)
        rgb[band] = np.rint(color, out=color)
    return Image.fromarray(rgb)


def light(azimuth=155.0, elevation=48.0, softness=0.22, inv_height=0.12):
    """0° to the right, 90° behind. Size is lamp half-side / height."""
    if not (
        math.isfinite(azimuth)
        and 5 <= elevation <= 90
        and 0 <= softness <= 1
        and 0 <= inv_height <= 0.75
    ):
        raise ValueError("Check light angles, softness and inverse height")
    cot = 1 / math.tan(math.radians(elevation))
    a = math.radians(azimuth)
    return np.array(
        [-math.cos(a) * cot, -math.sin(a) * cot, softness, inv_height], dtype="f4"
    )


def viewpoint(elevation=28.0, inv_distance=0.24):
    if not (1 <= elevation <= 90 and 0 <= inv_distance <= 0.70):
        raise ValueError("Camera range is [1,90] degrees and inverse distance [0,.70]")
    e = math.radians(elevation)
    return np.array([math.sin(e), math.cos(e), inv_distance], dtype="f4")


def opacity(direct, ambient=None, key=0.64, sky=0.31, linear=True):
    """Black layer opacity over white, with key and diffuse sky components.

    When linear=True, combine energy loss before converting white to sRGB.
    The remaining unblocked fraction represents a uniform reflected fill.
    """
    if not (0 <= key <= 1 and 0 <= sky <= 1 and key + sky <= 1.000001):
        raise ValueError(
            "Key and sky fractions must be nonnegative and sum to at most one"
        )
    reduction = np.clip(np.asarray(direct, dtype=np.float32), 0.0, 1.0) * key
    if ambient is not None:
        reduction = (
            reduction + np.clip(np.asarray(ambient, dtype=np.float32), 0.0, 1.0) * sky
        )
    if not linear:
        return reduction
    y = (1.0 - reduction).clip(0, 1)
    gray = np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055)
    return np.clip(1.0 - gray, 0, 1)


def framing(controls, policy="fixed"):
    """Fraction of a square window occupied by the product and its center.

    The only inputs are the user's light parameters. In the image plane a
    positive Y cast slope moves away from the camera, towards smaller rows.
    """
    dx, dy, size, inv_h = np.asarray(controls, dtype=np.float32).T[:4]
    defaults = {"fixed": 0.52, "broad": 0.36, "near": 0.65, "medium": 0.44}
    if policy == "wide":
        fill = np.full_like(dx, 0.24)
        x, y = np.full_like(dx, 0.5), np.full_like(dx, 0.43)
    elif policy in defaults:
        fill = np.full_like(dx, defaults[policy])
        x = y = np.full_like(dx, 0.5)
    else:
        if policy not in ("shift", "adaptive", "extended", "stable"):
            raise ValueError("Unknown frame policy")
        # No camera or object height is known. Shift away from the likely
        # shadow and reserve space proportionally to projected light slope.
        ux = dx
        uy = 0.45 - 0.58 * dy
        span = np.maximum(abs(ux), abs(uy)) * (1.0 + inv_h * 0.5) + 0.6 * size
        limit = 0.16 if policy == "extended" else 0.09
        x = 0.5 - limit * np.tanh(2.0 * ux)
        y = 0.5 - limit * np.tanh(2.0 * uy)
        fill = np.clip(0.56 / (0.84 + 0.42 * span), 0.325, 0.58)
        if policy == "shift":
            fill = np.full_like(dx, 0.52)
        if policy == "extended":
            fill = np.clip(0.58 / (0.8 + 0.56 * span), 0.22, 0.56)
        if policy == "stable":
            x = np.full_like(dx, 0.5)
            y = np.full_like(dx, 0.42)
            fill = np.full_like(dx, 0.40)
    return np.stack((fill, x, y), axis=-1).astype("f4")
