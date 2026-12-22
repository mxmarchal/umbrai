"""One portable image-to-shadow interface. No renderer, PyTorch or network calls."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .product import (
    Window,
    box,
    composite,
    framing,
    light,
    opacity,
    read_product,
    viewpoint,
    window_for_box,
)


@dataclass(frozen=True)
class Settings:
    azimuth: float = 155.0
    elevation: float = 48.0
    softness: float = 0.22
    inverse_height: float = 0.12
    camera: float | None = None
    inverse_distance: float = 0.24
    height: float | None = None
    key: float = 0.64
    sky: float | None = None
    linear: bool = True
    contrast: float = 1.0
    policy: str = "extended"
    extend: bool = False
    bounce: float = 0.0
    matte: str = "relative"
    normalize_white: bool = True
    sampling: str = "rounded"
    # Optional second distant lamp (azimuth, elevation, softness, share of key).
    second: tuple[float, float, float, float] | None = None

    def second_vector(self):
        if self.second is None:
            return None
        az, el, size, share = self.second
        if self.inverse_height != 0 or not 0.0 <= share <= 1.0:
            raise ValueError(
                "Two lamps need an inverse height of zero and a second share in [0,1]"
            )
        return light(az, el, size, 0.0)

    def controls(self, info):
        row = np.full(8, -1.0, dtype=np.float32)
        row[:4] = light(
            self.azimuth, self.elevation, self.softness, self.inverse_height
        )
        if self.camera is not None:
            if not info.get("camera"):
                raise ValueError("This model cannot override the camera angle")
            row[4:7] = viewpoint(self.camera, self.inverse_distance)
        if self.height is not None:
            if not info.get("height"):
                raise ValueError("This model has no relative height control")
            if not 0 < self.height <= 1:
                raise ValueError("Object height / largest dimension must be in (0,1]")
            row[7] = self.height
        if not 0.5 <= self.contrast <= 3.5:
            raise ValueError("Contrast must be between 0.5 and 3.5")
        if not 0 <= self.bounce <= 1:
            raise ValueError("Bounce strength must lie in [0,1]")
        if self.bounce and (not self.linear or not info.get("sky")):
            raise ValueError("Reflected color requires a sky layer and linear energy")
        self.energy(info)
        return row

    def energy(self, info):
        sky = self.sky
        if sky is None:
            sky = min(0.31, 1.0 - self.key) if info.get("sky") else 0.0
        if sky != 0.0 and not info.get("sky"):
            raise ValueError("This model has no sky component")
        if not (0 <= self.key <= 1 and 0 <= sky <= 1 and self.key + sky <= 1.000001):
            raise ValueError("Key and sky must be non-negative with sum <= 1")
        return sky


class Predictor:
    def __init__(self, filename, threads=2):
        import onnxruntime as ort

        if threads < 1:
            raise ValueError("At least one thread is required")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(filename), options, providers=["CPUExecutionProvider"]
        )
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.info = json.loads(metadata.get("umbrai", "{}"))
        if self.info.get("format") != "umbrai.v2.1":
            raise ValueError("Expected an UmbrAI 2 ONNX model with metadata")
        s = self.info["side"]
        expected = {"rgba": [1, 4, s, s], "controls": [1, 8]}
        if {p.name: p.shape for p in self.session.get_inputs()} != expected:
            raise ValueError("Input shapes do not match model metadata")

    def __call__(self, x, c):
        return self.session.run(
            ["direct", "ambient", "estimate"], {"rgba": x, "controls": c}
        )

    def diagnostics(self, x, c):
        if self.info.get("spread") != ["angle_degrees", "relative_height"]:
            raise ValueError("Model does not expose camera and height dispersion")
        return self.session.run(
            ["direct", "ambient", "estimate", "spread"], {"rgba": x, "controls": c}
        )


def contrasted(p, alpha, size, contrast):
    """Size-dependent sharpening with approximate conservation of visible mass."""
    if contrast == 1.0 or size >= 0.6:
        return p
    v = 1.0 - alpha
    a = np.clip(p, 1e-7, 1.0 - 1e-7)
    z = (np.log(a) - np.log1p(-a)) * (
        1.0 + (contrast - 1.0) * max(0.0, 1.0 - float(size) / 0.6)
    )
    for _ in range(5):
        b = 1.0 / (1.0 + np.exp(-z))
        delta = ((b - p) * v).mean() / max((b * (1.0 - b) * v).mean(), 1.0e-6)
        z -= np.clip(delta, -1.0, 1.0)
    return 1.0 / (1.0 + np.exp(-z))


def pad_to_window(photo, alpha, win):
    """Enlarge the canvas to include the whole inference window, at 1:1 scale."""
    x, y, r, b = win.bounds
    dx, dy = max(0, -x), max(0, -y)
    size = (max(r, photo.width) + dx, max(b, photo.height) + dy)
    rgb = Image.new("RGB", size, "white")
    mask = Image.new("L", size, 0)
    rgb.paste(photo, (dx, dy))
    mask.paste(alpha, (dx, dy))
    return rgb, mask, Window(x + dx, y + dy, win.size), (dx, dy)


def gray(a):
    return Image.fromarray(np.rint(255.0 * np.clip(a, 0.0, 1.0)).astype(np.uint8))


def layer(a):
    if a.ndim == 3:
        # Straight RGBA whose composition over white equals 1 - a in sRGB.
        # Choose the smallest alpha for which all three channels are valid.
        strength = a.max(axis=-1, keepdims=True)
        color = 1.0 - a / np.maximum(strength, 1e-8)
        rgba = np.concatenate((color, strength), axis=2)
        return Image.fromarray(np.rint(255 * rgba.clip(0, 1)).astype("uint8"))
    x = gray(a)
    result = Image.new("RGBA", x.size, 0)
    result.putalpha(x)
    return result


def estimate_color(pixels):
    """Uniform albedo proxy on the interior of the resized cutout."""
    alpha = pixels[..., 3]
    interior = alpha >= 0.95 * alpha.max()
    if not alpha.max():
        return np.zeros(3, dtype=np.float32)
    c = np.median(pixels[..., :3][interior], axis=0).astype("f4") / 255.0
    rho = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.78 * rho


def reflected(direct, ambient, key, sky, color, strength):
    """Optional diffuse approximation calibrated on a white studio floor."""
    y = np.clip(1 - key * direct - sky * ambient, 0, 1)
    amount = 0.5 * strength * ambient * (sky + 0.78 * y)
    result = np.empty((*y.shape, 3), dtype=np.float32)
    for c in range(3):
        v = np.minimum(1, y + amount * color[c])
        gray = np.where(v < 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
        result[..., c] = 1 - gray
    return result.clip(0, 1)


def estimate_values(raw):
    se, ce, q, h = map(float, raw)
    result = {}
    if se >= 0 and ce >= 0:
        result["camera_degrees"] = math.degrees(math.atan2(se, ce))
    if q >= 0:
        result["inverse_distance"] = q
    if h >= 0:
        result["relative_height"] = h
    return result


def suggested_checks(spread, settings):
    """Highlight ambiguous automatic controls without overriding the user."""
    keys = []
    if settings.camera is None and spread["angle_degrees"] >= 16:
        keys.append("camera")
    if settings.height is None and spread["relative_height"] >= 0.15:
        keys.append("height")
    return keys


@dataclass
class Prediction:
    image: Image.Image
    alpha: Image.Image
    direct: np.ndarray
    ambient: np.ndarray
    strength: np.ndarray
    metadata: dict

    def save(self, directory, details=False, compression=2):
        dest = Path(directory)
        dest.mkdir(parents=True, exist_ok=True)
        self.image.save(dest / "composite.png", compress_level=compression)
        # The full transparent layer should be placed UNDER a cutout.
        layer(self.strength).save(dest / "shadow.png", compress_level=compression)
        if details:
            self.alpha.save(dest / "mask.png")
            gray(self.direct).save(dest / "direct.png")
            if self.metadata["model"].get("sky"):
                gray(self.ambient).save(dest / "ambient.png")
            free = 1.0 - np.asarray(self.alpha, dtype=np.float32) / 255.0
            exposed = self.strength * (
                free if self.strength.ndim == 2 else free[..., None]
            )
            layer(exposed).save(dest / "visible.png")
        (dest / "settings.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def plan(alpha, controls, policy, *, mirror_center=False):
    """Order windows from largest (background) to tightest (contact)."""
    options = {
        "pair": ("wide", "fixed"),
        "double": ("wide", "stable"),
        "triple": ("wide", "stable", "fixed"),
        "locked": ("wide", "stable", "fixed"),
    }
    bounds = box(alpha)
    windows = []
    for mode in options.get(policy, (policy,)):
        fill, cx, cy = map(float, framing(controls, mode))
        windows.append(
            window_for_box(bounds, fill, (cx, cy), mirror_center=mirror_center)
        )
    return windows


def fade(win, x, y, width, height):
    u = (np.arange(width, dtype="f4") + x + 0.5 - win.left) / win.size
    v = (np.arange(height, dtype="f4") + y + 0.5 - win.top) / win.size
    border = 0.5 - np.maximum(abs(u - 0.5), abs(v[:, None] - 0.5))
    w = np.clip((border - 0.015) / 0.15, 0.0, 1.0)
    return w * w * (3.0 - 2.0 * w)


def cubic_weights(start, length, dim, size):
    """Indices and four cubic weights matching Pillow's affine sampler.

    Pixel centers and phases are computed in float64. The separable passes
    use float32, as do the network outputs and the resulting maps.
    """
    coords = (np.arange(length, dtype=np.float64) + start + 0.5) * (dim / size) - 0.5
    i = np.floor(coords).astype(np.int64)
    t = coords - i
    s = 1 - t
    index = np.stack((i - 1, i, i + 1, i + 2), -1).clip(0, dim - 1)
    w = np.stack((-t * s * s, 1 - t * t * (2 - t), 1 - s * s * (2 - s), -s * t * t), -1)
    return index, w.astype(np.float32)


def interpolate(array, indices, weights):
    return np.einsum("ij,ijw->iw", weights, array[indices], optimize=False)


def restore_nested(windows, maps, size, sky, *, gains=None):
    """Resample the horizontal axis once, then interpolate and blend in strips."""
    if gains is not None and (
        len(gains) != len(windows)
        or not len(gains)
        or gains[0] != 1
        or any(not 0 < gain <= 1 for gain in gains)
    ):
        raise ValueError("One unit gain on the outer window, then (0,1] per level")
    direct, ambient = [np.zeros(size[::-1], np.float32) for _ in range(2)]
    for i, (win, (d, a)) in enumerate(zip(windows, maps, strict=True)):
        x, y, r, b = win.bounds
        x, y = max(0, x), max(0, y)
        r, b = min(size[0], r), min(size[1], b)
        if r <= x or b <= y:
            continue
        xx = cubic_weights(x - win.left, r - x, d.shape[1], win.size)
        yy = cubic_weights(y - win.top, b - y, d.shape[0], win.size)

        def horizontal(p):
            return interpolate(np.ascontiguousarray(p.T), *xx).T.copy()

        outputs = [(direct, horizontal(d))]
        if sky:
            outputs.append((ambient, horizontal(a)))
        # The four-row gather uses at most about 2 MiB for a normal image.
        step = max(1, 131072 // (r - x))
        for top in range(y, b, step):
            bottom = min(top + step, b)
            band = tuple(v[top - y : bottom - y] for v in yy)
            weight = fade(win, x, top, r - x, bottom - top) if i else None
            if i and gains is not None and gains[i] != 1:
                weight *= gains[i]
            for output, src in outputs:
                base = output[top:bottom, x:r]
                new = interpolate(src, *band)
                np.clip(new, 0, 1, out=new)
                if i:
                    base += weight * (new - base)
                else:
                    base[:] = new
    return direct, ambient


def predict(model, photo, alpha, settings=Settings()):
    """Provide RGB composited over white and a separate straight alpha mask."""
    started = perf_counter()
    if photo.mode != "RGB" or alpha.mode != "L" or photo.size != alpha.size:
        raise ValueError("Use a white-composited RGB image and matching grayscale mask")
    c = settings.controls(model.info)
    extra = settings.second_vector()
    windows = plan(alpha, c, settings.policy)
    d = model.info["side"]
    inputs = []
    for win in windows:
        pixels = win.model_image(photo, alpha, d, settings.sampling)
        if settings.normalize_white:
            # Bound only the network input. The original foreground is untouched.
            pixels[..., :3] = np.maximum(pixels[..., :3], 255 - pixels[..., 3:])
        inputs.append(
            np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32)
            / 255.0
        )
    pre = perf_counter()
    # Ask the close crop first. Never overwrite a user hint or replace the
    # other marginal conditioned on that hint with an unconditional estimate.
    share = (
        settings.policy == "locked"
        and model.info.get("camera")
        and settings.camera is None
        and settings.height is None
    )
    spread = None

    def closest():
        nonlocal spread
        if not model.info.get("spread"):
            return model(inputs[-1], c[None])
        *values, sd = model.diagnostics(inputs[-1], c[None])
        if sd.shape != (1, 2) or not np.isfinite(sd).all() or (sd < 0).any():
            raise ValueError("Invalid camera spread")
        spread = dict(angle_degrees=float(sd[0, 0]), relative_height=float(sd[0, 1]))
        return values

    wide = c.copy()
    if share:
        close = closest()
        value = close[2]
        if value.shape != (1, 4) or not np.isfinite(value).all():
            raise ValueError("Invalid network output")
        wide[4:7] = value[0, :3]
        if model.info.get("height"):
            wide[7] = value[0, 3]
        outputs = [model(x, wide[None]) for x in inputs[:-1]] + [close]
    else:
        outputs = [model(x, c[None]) for x in inputs[:-1]] + [closest()]
    additions = []
    if extra is not None:
        # Both lamps use the same crops, camera and foreground estimate.
        # Reuse the sky once. Change only the four lighting controls.
        for j, x in enumerate(inputs):
            second = (wide if j < len(inputs) - 1 else c).copy()
            second[:4] = extra
            direct_b = model(x, second[None])[0]
            if direct_b.shape != (1, 1, d, d) or not np.isfinite(direct_b).all():
                raise ValueError("Invalid second-lamp output")
            additions.append(direct_b[0, 0])
    end = perf_counter()
    maps = []
    for x, (direct, ambient, estimate) in zip(inputs, outputs, strict=True):
        if (
            direct.shape != (1, 1, d, d)
            or ambient.shape != direct.shape
            or estimate.shape != (1, 4)
            or not all(np.isfinite(t).all() for t in (direct, ambient, estimate))
        ):
            raise ValueError("Invalid network output")
        field = contrasted(direct[0, 0], x[0, 3], c[2], settings.contrast)
        if extra is not None:
            share_b = settings.second[3]
            other = contrasted(
                additions[len(maps)], x[0, 3], extra[2], settings.contrast
            )
            field = (1.0 - share_b) * field + share_b * other
        maps.append((field, ambient[0, 0]))
    original = photo.size
    offset = (0, 0)
    if settings.extend:
        photo, alpha, _, offset = pad_to_window(photo, alpha, windows[0])
        windows = [
            Window(win.left + offset[0], win.top + offset[1], win.size)
            for win in windows
        ]
    direct, ambient = restore_nested(windows, maps, photo.size, model.info.get("sky"))
    sky = settings.energy(model.info)
    if settings.bounce:
        color = estimate_color(pixels)
        amount = reflected(direct, ambient, settings.key, sky, color, settings.bounce)
        background = 255.0 - np.asarray(alpha, "f4")
        image = np.asarray(photo, "f4") - amount * background[..., None]
        rgb = Image.fromarray(np.rint(image.clip(0, 255)).astype("uint8"))
    else:
        amount = opacity(direct, ambient, settings.key, sky, linear=settings.linear)
        rgb = composite(photo, alpha, amount, strength=1.0)
    finished = perf_counter()
    data = dict(
        model=model.info,
        settings=asdict(settings),
        sky_fraction=float(sky),
        bounce_color=color.tolist() if settings.bounce else None,
        estimate=estimate_values(outputs[-1][2][0]),
        control_vector=c.tolist(),
        wider_controls=wide.tolist() if share else None,
        original=original,
        size=photo.size,
        offset=offset,
        window=windows[0].bounds,
        windows=[win.bounds for win in windows],
        ms=dict(
            prepare=1000 * (pre - started),
            network=1000 * (end - pre),
            composite=1000 * (finished - end),
            total=1000 * (finished - started),
        ),
    )
    if extra is not None:
        data["second_vector"] = extra.tolist() + c[4:].tolist()
    if spread:
        data["spread"] = spread
        data["check"] = suggested_checks(spread, settings)
    return Prediction(rgb, alpha, direct, ambient, amount, data)


def from_file(model, filename, mask=None, settings=Settings(), *, keyer=None):
    """Estimate a foreground only when both explicit forms of alpha are absent."""
    start = perf_counter()
    used = False

    def estimate(rgb):
        nonlocal used
        used = True
        return keyer(rgb)

    method = settings.matte if keyer is None else estimate
    photo, alpha = read_product(filename, mask, method=method)
    ms = 1000 * (perf_counter() - start)
    result = predict(model, photo, alpha, settings)
    result.metadata["ms"]["read"] = ms
    if used:
        result.metadata["settings"]["matte"] = "learned"
        result.metadata["matte_sha256"] = keyer.sha256
        result.metadata["matte_protection"] = getattr(keyer, "protection", "none")
    return result
