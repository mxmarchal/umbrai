"""Portable CPU path for relighting one product under multiple lights.

Each Series owns an immutable snapshot of the product and caches up to four
encoded crops so moving the light only re-runs the lightweight lamp decoder.
"""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np

from .core.layer_model import FORMAT, MAPS
from .core.product import box


class Pair:
    def __init__(self, root, role, manifest, threads):
        import onnxruntime as ort

        if role not in ("primary", "compact"):
            raise ValueError(f"Unknown model role: '{role}'")
        desc = manifest[role]
        spec = desc.get("relight")
        if not spec or spec["source"] != desc["sha256"]:
            raise ValueError(
                "Weights directory does not include matching factored relighting graphs"
            )
        self.sha256 = spec["source"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def load(name):
            blob = (root / "series" / (role + "-" + name + ".onnx")).read_bytes()
            if (
                len(blob) != spec[name]["bytes"]
                or sha256(blob).hexdigest() != spec[name]["sha256"]
            ):
                raise ValueError(f"Checksum mismatch for relighting graph '{name}'")
            result = ort.InferenceSession(
                blob, opts, providers=["CPUExecutionProvider"]
            )
            meta = result.get_modelmeta().custom_metadata_map
            if meta.get("umbrai.release") != self.sha256:
                raise ValueError("Relighting graph does not match parent model")
            return result, meta

        self.photo, original = load("photo")
        self.lamp, other = load("lamp")
        self.info = json.loads(original["umbrai"])
        self.side = s = self.info["side"]
        if (
            other != original
            or self.info["format"] != FORMAT
            or s != spec["side"]
            or s not in (128, 256)
        ):
            raise ValueError("Incompatible ONNX metadata")
        self.boundary = tuple(spec["boundary"])
        if not self.boundary or set(self.boundary) & {
            "controls",
            "rgba",
            *MAPS,
            "estimate",
            "spread",
            "posterior",
        }:
            raise ValueError("Unexpected shared feature names")
        self.names = tuple(o.name for o in self.photo.get_outputs())
        fixed = {k: [1, 1, s, s] for k in MAPS if k != "direct"}
        fixed.update(estimate=[1, 4], spread=[1, 2], posterior=[1, 9])
        self.public = tuple(fixed)
        for nodes, shape in [
            (self.photo.get_inputs(), {"rgba": [1, 4, s, s]}),
            (self.photo.get_outputs(), {**fixed, **spec["boundary"]}),
            (self.lamp.get_inputs(), {"controls": [1, 8], **spec["boundary"]}),
            (self.lamp.get_outputs(), {"direct": [1, 1, s, s]}),
        ]:
            if {n.name: n.shape for n in nodes} != shape or any(
                n.type != "tensor(float)" for n in nodes
            ):
                raise ValueError("Invalid ONNX relighting interface")

    def encode(self, rgba):
        if rgba.dtype != np.uint8 or rgba.shape != (self.side, self.side, 4):
            raise ValueError("Expected one square 8-bit rendering")
        x = np.ascontiguousarray(rgba.transpose(2, 0, 1)[None], dtype="f4") / 255
        result = self.photo.run(None, {"rgba": x})
        if not all(np.isfinite(v).all() for v in result):
            raise FloatingPointError("Nonfinite features")
        return dict(zip(self.names, result, strict=True))

    def project(self, cache, controls):
        c = np.ascontiguousarray(controls, dtype="f4")
        if c.shape != (8,) or not np.isfinite(c).all():
            raise ValueError("Expected eight lamp and camera values")
        feed = {k: cache[k] for k in self.boundary}
        (direct,) = self.lamp.run(None, dict(feed, controls=c[None]))
        if not np.isfinite(direct).all():
            raise FloatingPointError("Nonfinite projection")
        return dict(
            direct=direct[0, 0],
            **{k: cache[k][0, 0] if k in MAPS else cache[k][0] for k in self.public},
        )


class Capture:
    """One fixed photo, one pair of sessions, at most four stored crops."""

    def __init__(self, pair, item):
        self.pair = pair
        self.info, self.side, self.sha256 = pair.info, pair.side, pair.sha256
        self.item = item
        self.bounds = box(item.alpha)
        self.cache = {}
        self.encoding_calls = 0
        self.projection_calls = 0

    def capture_window(self, product, area, sampling, controls):
        if product is not self.item:
            raise ValueError("This cache belongs to another product")
        key = (*area.bounds, sampling)
        state = self.cache.pop(key, None)
        if state is None:
            rgba = area.model_image(product.photo, product.alpha, self.side, sampling)
            np.maximum(rgba[:, :, :3], 255 - rgba[:, :, 3:], out=rgba[:, :, :3])
            state = (rgba, self.pair.encode(rgba))
            self.encoding_calls += 1
        self.cache[key] = state
        if len(self.cache) > 4:
            self.cache.pop(next(iter(self.cache)))
        self.projection_calls += 1
        return state[0], self.pair.project(state[1], controls)

    def predict(self, rgba, controls):
        self.encoding_calls += 1
        self.projection_calls += 1
        return self.pair.project(self.pair.encode(rgba), controls)

    def retained(self):
        return sum(
            rgba.nbytes + sum(v.nbytes for v in data.values())
            for rgba, data in self.cache.values()
        )


class Series:
    def __init__(self, studio, item, model, pair):
        self._studio = studio
        self._model = model
        snapshot = replace(
            item,
            rgba=item.rgba.copy(),
            alpha=item.alpha.copy(),
            photo=item.photo.copy(),
        )
        self._capture = Capture(pair, snapshot)

    def render(self, recipe, *, only_shadow=False):
        c = self._capture
        a, b = c.encoding_calls, c.projection_calls
        out = self._studio._render(c, c.item, recipe, self._model, only_shadow)
        if getattr(out, "product", None) is c.item.rgba:
            out.product = c.item.rgba.copy()
        out.metadata["series"] = {
            "photo_calls": c.encoding_calls - a,
            "lamp_calls": c.projection_calls - b,
            "retained_crops": len(c.cache),
            "retained_bytes": c.retained(),
        }
        return out
