"""White-background photograph to independent product and shadow layers.

Public entry points use Pillow images. The only learned components are the
optional white-background mask and a single UmbrAI shadow model. Both run on
the CPU and are loaded by the caller, so editing a light can reuse a cutout.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageChops, ImageOps

from .layer_model import MAPS
from .matte import infer_mask
from .matte_tiles import extract, native_mask
from .portable import (
    Settings,
    contrasted,
    estimate_values,
    gray,
    layer,
    plan,
    restore_nested,
    suggested_checks,
)
from .product import Window, opacity
from .unmatte import field, foreground, refine

STYLES = {
    "studio": (0.46, 0.72, 0.65),
    "close": (0.06, 0.86, 0.72),
    "side": (0.70, 0.44, 0.60),
    "cast": (1.0, 0.0, 0.0),
    "contact": (0.0, 0.72, 0.65),
}


@dataclass(frozen=True)
class Light:
    azimuth: float = 155.0
    elevation: float = 48.0
    softness: float = 0.22
    inverse_height: float = 0.12
    camera: float | None = None
    inverse_distance: float = 0.24
    height: float | None = None
    contrast: float = 1.7
    policy: str = "pair"
    sampling: str = "lanczos"

    def controls(self, info):
        if self.policy not in (
            "wide",
            "fixed",
            "stable",
            "pair",
            "mirror",
            "triple",
            "locked",
            "extended",
        ):
            raise ValueError("Unknown framing policy")
        if self.sampling not in ("rounded", "lanczos", "linear", "cubic"):
            raise ValueError("Unknown input filter")
        v = Settings(**asdict(self)).controls(info)
        if not np.isfinite(v).all():
            raise ValueError("Expected finite controls")
        return v


@dataclass
class Product:
    rgba: Image.Image
    photo: Image.Image
    alpha: Image.Image
    source: str
    seconds: float


def over_white(image):
    bg = Image.new("RGB", image.size, "white")
    bg.paste(image, mask=image.getchannel("A"))
    return bg


def prepare(
    image,
    keyer=None,
    *,
    mask=None,
    correction="auto",
    force_alpha=False,
    keep_core=True,
):
    """Return straight RGBA and the 2D input. Explicit mask then file alpha win.

    A mask paired with an RGB photograph is considered coverage on white.
    If the file already carries varying alpha, its RGB is straight color.
    """
    start = perf_counter()
    is_jpeg = image.format == "JPEG"
    im = ImageOps.exif_transpose(image)
    has_alpha = "A" in im.getbands() or "transparency" in im.info
    if has_alpha:
        im = im.convert("RGBA")
    cutout = has_alpha and (force_alpha or im.getchannel("A").getextrema()[0] < 255)
    if force_alpha and not has_alpha:
        raise ValueError("An alpha channel was requested but none was found")
    if mask is not None:
        coverage = ImageOps.exif_transpose(mask).convert("L")
        if coverage.size != im.size:
            raise ValueError("The mask must match the oriented photo")
        if cutout:
            product = im.copy()
            product.putalpha(coverage)
        else:
            rgb = np.asarray(im.convert("RGB"))
            product = foreground(rgb, np.asarray(coverage), field(rgb)[0])
        source = "mask"
    elif cutout:
        product = im
        source = "alpha"
    else:
        rgb = np.asarray(im.convert("RGB"))
        distance = None
        if keyer is not None and keep_core is True:
            a, plane, noise, distance = native_mask(keyer.session, rgb)
            source = "network"
        else:
            plane, noise = field(rgb)
            if keyer is not None:
                a = extract(keyer.session, rgb, keep_core=keep_core)
                source = "network-clean" if keep_core == "pyramid_colour" else "network"
            else:
                a = infer_mask(rgb, "relative")
                source = "relative"
        if correction == "auto":
            correction = "adaptive" if is_jpeg and keyer is not None else "peak"
        if correction not in ("none", "peak", "adaptive"):
            raise ValueError("Unknown edge correction")
        if correction != "none":
            radius = 2 if keyer is None and is_jpeg else 1
            a = refine(
                rgb,
                a,
                plane,
                mode=correction,
                noise=noise,
                radius=radius,
                distance=distance,
            )
            source += f"-{correction}-{radius}"
        product = foreground(rgb, a, plane)
    alpha = product.getchannel("A")
    if alpha.getbbox() is None:
        raise ValueError("No product found. Supply a white-on-black mask or a cutout.")
    return Product(product, over_white(product), alpha, source, perf_counter() - start)


def sharpen(direct, alpha, softness, contrast):
    """Keep integrated visible direct opacity, using the measured light falloff."""
    slope = 1 + (contrast - 1) / (1 + (float(softness) / 0.12) ** 2)
    # The shared five Newton steps accept the effective slope at size zero.
    return contrasted(direct, alpha, 0.0, slope)


def composition(fields, style="studio", strength=1.0, weights=None):
    if not 0 <= strength <= 1:
        raise ValueError("Strength must be in [0,1]")
    if style == "linear":
        if weights is not None:
            raise ValueError("Layer weights are only available for display presets")
        return strength * opacity(fields["direct"], fields["ambient"])
    if style not in STYLES:
        raise ValueError("Unknown style")
    key, near, tight = weights if weights is not None else STYLES[style]
    if not all(0 <= w <= 1 for w in (key, near, tight)):
        raise ValueError("Layer weights must lie in [0,1]")
    result = 1 - key * fields["direct"]
    if near:
        result *= 1 - near * fields["near"]
    if tight:
        result *= 1 - tight * fields["tight"]
    return strength * (1 - result)


@dataclass
class Output:
    product: Image.Image
    shadow: Image.Image
    combined: Image.Image
    metadata: dict
    fields: dict

    @property
    def visible(self):
        # This diagnostic already contains the cutout, never paste it under
        # the same product again, which would apply coverage twice.
        a = ImageChops.multiply(
            self.shadow.getchannel("A"), ImageOps.invert(self.product.getchannel("A"))
        )
        image = self.shadow.copy()
        image.putalpha(a)
        return image

    @property
    def white(self):
        return over_white(self.combined)

    def save(self, folder, *, details=False, preview=False, compress_level=2):
        path = Path(folder)
        path.mkdir(exist_ok=True, parents=True)
        for key in ("shadow", "product", "combined"):
            getattr(self, key).save(
                path / (key + ".png"), compress_level=compress_level
            )
        if preview:
            self.white.save(path / "white.png", compress_level=compress_level)
        if details:
            self.visible.save(path / "visible.png", compress_level=compress_level)
            for k, values in self.fields.items():
                gray(values).save(path / (k + ".png"), compress_level=compress_level)
        (path / "settings.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


@dataclass
class Prediction:
    product: Image.Image
    fields: dict
    metadata: dict

    def compose(
        self, style="studio", strength=1.0, *, weights=None, inner=0.0, tint=0.0
    ):
        start = perf_counter()
        if not 0 <= inner <= 1 or (inner and "skin" not in self.fields):
            raise ValueError(
                "Inner shading requires its own prediction and a strength in [0,1]"
            )
        if tint:
            from .tint import layer8
            from .tint import tint as add_colour

            if not 0 <= strength <= 1:
                raise ValueError("Strength must be in [0,1]")
            amount = composition(self.fields, style, 1.0, weights)
            amount = (
                add_colour(
                    self.fields,
                    amount,
                    self.product,
                    tint,
                    offset=self.metadata.get("offset", [0])[0],
                )
                * strength
            )
        else:
            amount = composition(self.fields, style, strength, weights)
        shadow = layer8(amount) if tint else layer(amount)
        product = self.product
        if inner:
            # Explicit opt-in. Preserve the straight alpha of every pixel.
            mask = gray(inner * self.fields["skin"])
            black = Image.new("RGB", product.size, "black")
            tmp = Image.composite(black, product.convert("RGB"), mask)
            tmp.putalpha(product.getchannel("A"))
            product = tmp
        combined = Image.alpha_composite(shadow, product)
        data = dict(
            self.metadata,
            style=style,
            strength=strength,
            weights=weights,
            inner=inner,
            tint=tint,
            compose_s=perf_counter() - start,
        )
        return Output(product, shadow, combined, data, self.fields)


def predict(model, product, light=Light(), *, padding=0.0):
    """Retain opacity below the foreground, even for a partly covered pixel."""
    return _predict_in_frame(model, product, light, padding, product.alpha)


def _predict_windows(
    model, product, light, padding, frame, *, layout=None, capture=None
):
    """Return tiny prediction fields and locations before allocating the canvas."""
    if frame.size != product.alpha.size or frame.mode != "L":
        raise ValueError("Expected a framing mask at product resolution")
    if not 0 <= padding <= 1:
        raise ValueError("Padding is a fraction of the longest original side in [0,1]")
    start = perf_counter()
    c = light.controls(model.info)
    mirror = light.policy == "mirror"
    gains = None
    if layout is None:
        windows = plan(
            frame, c, "pair" if mirror else light.policy, mirror_center=mirror
        )
    else:
        if light.policy != "pair":
            raise ValueError("Only replace the standard pair of windows")
        windows, gains = layout
    wide = c.copy()
    raw = []
    for index in reversed(range(len(windows))):
        win = windows[index]
        if capture is not None:
            rgba, data = capture(product, win, light.sampling, wide)
        else:
            rgba = win.model_image(
                product.photo, product.alpha, model.side, light.sampling
            )
            # Lanczos ringing can yield impossible white-composited dark pixels.
            np.maximum(rgba[:, :, :3], 255 - rgba[:, :, 3:], out=rgba[:, :, :3])
            data = model.predict(rgba, wide)
        if (
            index == len(windows) - 1
            and light.policy == "locked"
            and light.camera is None
            and light.height is None
        ):
            wide[4:8] = data["estimate"]
        data["direct"] = sharpen(
            data["direct"], rgba[:, :, 3].astype("f4") / 255, c[2], light.contrast
        )
        if mirror:
            # Average the corrected maps in the same crop, before feathering.
            # Keep the diagnostic camera values from the original photograph.
            other = wide.copy()
            other[0] *= -1
            opposite = model.predict(rgba[:, ::-1], other)
            opposite["direct"] = sharpen(
                opposite["direct"],
                rgba[:, ::-1, 3].astype("f4") / 255,
                c[2],
                light.contrast,
            )
            for name in MAPS:
                if name in data:
                    data[name] = 0.5 * (data[name] + opposite[name][:, ::-1])
        raw.insert(0, data)
    inferred = perf_counter()
    estimate = estimate_values(raw[-1]["estimate"])
    spread = {
        "angle_degrees": float(raw[-1]["spread"][0]),
        "relative_height": float(raw[-1]["spread"][1]),
    }
    offset = round(padding * max(product.rgba.size))
    if offset:
        windows = [Window(w.left + offset, w.top + offset, w.size) for w in windows]
    metadata = {
        "model": model.info,
        "sha256": model.sha256,
        "source": product.source,
        "light": asdict(light),
        "estimate": estimate,
        "spread": spread,
        "suggested_checks": suggested_checks(spread, light),
        "controls": c.tolist(),
        "forward_calls": len(windows) * (2 if mirror else 1),
        "wider_controls": wide.tolist(),
        "original": product.rgba.size,
        "size": tuple(n + 2 * offset for n in product.rgba.size),
        "offset": [offset, offset],
        "windows": [w.bounds for w in windows],
        "prepare_s": product.seconds,
        "inference_s": inferred - start,
        "restore_s": perf_counter() - inferred,
    }
    return windows, raw, gains, metadata


def _restore_fields(model, product, windows, raw, gains, metadata):
    start = perf_counter()
    offset = metadata["offset"][0]
    rgba = product.rgba
    if offset:
        rgba = ImageOps.expand(rgba, border=offset, fill=(0, 0, 0, 0))
    fields = {}
    for i in (0, 2):
        x, y = MAPS[i : i + 2]
        pairs = [(p[x], p[y]) for p in raw]
        fields[x], fields[y] = restore_nested(
            windows, pairs, rgba.size, True, gains=gains
        )
    if model.info.get("skin"):
        pairs = [(p["skin"], None) for p in raw]
        fields["skin"] = restore_nested(windows, pairs, rgba.size, False, gains=gains)[
            0
        ]
    metadata["restore_s"] += perf_counter() - start
    return Prediction(rgba, fields, metadata)


def _predict_in_frame(model, product, light, padding, frame, *, layout=None):
    """Vary the framing independently for controlled mask experiments."""
    return _restore_fields(
        model,
        product,
        *_predict_windows(model, product, light, padding, frame, layout=layout),
    )
