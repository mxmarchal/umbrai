"""White-background mask estimators and optional local foreground model."""

from __future__ import annotations

import numpy as np


def samples(rgb, step):
    """Equally sized rectangles near the four corners."""
    return np.stack(
        (rgb[:step, :step], rgb[:step, -step:], rgb[-step:, :step], rgb[-step:, -step:])
    )


def background(rgb):
    """Fit a bilinear white surface from corner medians.

    Decline the fit when a corner is dark or textured. This is not a
    segmentation algorithm for products over arbitrary backgrounds.
    """
    h, w = rgb.shape[:2]
    edge = max(1, min(h, w) // 16)
    data = samples(rgb, edge).reshape(4, -1, 3).astype("f4")
    anchors = np.median(data, axis=1)
    error = np.abs(data - anchors[:, None]).max(2)
    if anchors.min() < 226 or np.quantile(error, 0.90) > 7:
        return None, None
    if (anchors == anchors[:1]).all():
        return np.broadcast_to(anchors[0], (h, w, 3)), float(np.quantile(error, 0.99))
    xs = (np.arange(w, dtype="f4") + 0.5 - 0.5 * edge) / max(1, w - edge)
    ys = (np.arange(h, dtype="f4") + 0.5 - 0.5 * edge) / max(1, h - edge)
    top = anchors[0] + xs[:, None] * (anchors[1] - anchors[0])
    bottom = anchors[2] + xs[:, None] * (anchors[3] - anchors[2])
    field = top[None] + ys[:, None, None] * (bottom - top)[None]
    return field.clip(0, 255), float(np.quantile(error, 0.99))


def thresholds(diff, noise, method="relative"):
    # Sensitivity tracks the contrast of a likely interior sample.
    sample = diff[:: max(1, diff.shape[0] // 320), :: max(1, diff.shape[1] // 320)]
    level = float(np.quantile(sample, 0.985))
    low = max(1.0 + noise, min(5.0, 0.10 * level))
    high = max(low + 2.0, min(20.0, 0.65 * level))
    if method == "flex":
        # Select one of two slopes according to the global contrast.
        high = max(low + 2.0, min(10.0, 0.8 * level))
    return low, high


def infer_mask(rgb, method, *, packed=False):
    """Estimate a soft foreground alpha as float32 in [0,1]."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected an RGB uint8 photo")
    if method in ("default", "tight"):
        diff = 255 - rgb.min(-1).astype("f4")
        low, high = (4, 20) if method == "default" else (1, 6)
    elif method in ("plane", "relative", "flex"):
        plane, noise = background(rgb)
        if plane is None:
            return infer_mask(rgb, "default", packed=packed)
        if packed:
            distance = np.abs(plane - rgb)
            diff = distance.max(2)
        else:
            diff = np.abs(plane[..., 0] - rgb[..., 0])
            for i in (1, 2):
                np.maximum(diff, np.abs(plane[..., i] - rgb[..., i]), out=diff)
        if method == "plane":
            low, high = 4, 20
        else:
            low, high = thresholds(diff, noise, method)
    else:
        raise ValueError("Unknown mask policy")
    alpha = np.clip((diff - low) / (high - low), 0.0, 1.0).astype("f4")
    if packed:
        if method in ("default", "tight"):
            distance = 255.0 - rgb.astype("f4")
        return np.concatenate((distance / 255, alpha[..., None]), -1).astype("f4")
    return alpha


def protect(rgb, probability, mode):
    """Floor a learned mask with confident, observed deviations from white."""
    if mode == "none":
        return probability
    if mode not in ("maximum", "inside", "solid"):
        raise ValueError("Unknown foreground protection")
    relative = infer_mask(rgb, "relative")
    if mode == "inside":
        a = np.pad(relative >= 0.95, 1, mode="edge")
        solid = a[:, :-2] & a[:, 1:-1] & a[:, 2:]
        relative = (solid[:-2] & solid[1:-1] & solid[2:]).astype("f4")
    elif mode == "solid":
        relative = (relative >= 1.0).astype("f4")
    return np.maximum(relative, probability)


class KeyMask:
    """Optional small color-to-opacity adapter on a bounded photo size."""

    def __init__(
        self, path, sha256=None, max_side=640, protection="none", *, threads=1
    ):
        import hashlib
        from pathlib import Path
        import onnxruntime as ort

        if not 64 <= max_side <= 4096:
            raise ValueError("Bad mask resolution")
        self.max_side = max_side
        self.protection = protection
        blob = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(blob).hexdigest()
        if sha256 is not None and self.sha256 != sha256:
            raise ValueError("Foreground model differs from the expected file")
        opts = ort.SessionOptions()
        if not isinstance(threads, int) or not 1 <= threads <= 16:
            raise ValueError("Bad CPU thread count")
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            blob, opts, providers=["CPUExecutionProvider"]
        )

    def __call__(self, rgb):
        from PIL import Image

        original = rgb
        h, w = rgb.shape[:2]
        scaled = max(h, w) > self.max_side
        if scaled:
            photo = Image.fromarray(rgb)
            photo.thumbnail((self.max_side, self.max_side), Image.Resampling.LANCZOS)
            rgb = np.asarray(photo)
        x = infer_mask(rgb, "relative", packed=True)
        hh, ww = x.shape[:2]
        if not np.any(x[:, :, 3]):
            return protect(original, np.zeros((h, w), np.float32), self.protection)
        x = np.pad(x, ((0, (-hh) % 4), (0, (-ww) % 4), (0, 0)))
        p = self.session.run(
            ["mask"], {"observed": np.ascontiguousarray(x.transpose(2, 0, 1)[None])}
        )[0][0, 0, :hh, :ww]
        if scaled:
            p = np.asarray(Image.fromarray(p).resize((w, h), Image.Resampling.BILINEAR))
        return protect(original, p, self.protection)
