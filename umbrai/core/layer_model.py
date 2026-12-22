"""Standalone UmbrAI layer predictor. NumPy and ONNX Runtime CPU only."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


FORMAT = "umbrai.layers.v1"
MAPS = ("direct", "ambient", "near", "tight", "skin")
OUTPUTS = (*MAPS, "estimate", "spread")


class LayerModel:
    """Run an exported shadow predictor, with optional weight verification."""

    def __init__(self, filename, threads=1, digest=None):
        import onnxruntime as ort

        if threads < 1:
            raise ValueError("Use one or more CPU threads")
        data = Path(filename).read_bytes()
        self.sha256 = sha256(data).hexdigest()
        if digest is not None and digest != self.sha256:
            raise ValueError("Unexpected shadow model checksum")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            data, options, providers=["CPUExecutionProvider"]
        )
        self.info = json.loads(
            self.session.get_modelmeta().custom_metadata_map.get("umbrai", "{}")
        )
        if self.info.get("format") != FORMAT:
            raise ValueError("Expected a multilayer UmbrAI graph")
        self.side = s = self.info["side"]
        if not isinstance(s, int) or not 32 <= s <= 1024:
            raise ValueError("Unsupported network resolution")
        expected = {"rgba": [1, 4, s, s], "controls": [1, 8]}
        outputs = {name: [1, 1, s, s] for name in MAPS}
        outputs.update(estimate=[1, 4], spread=[1, 2])
        if "camera_prior" in self.info:
            prior = np.asarray(self.info["camera_prior"], dtype=float)
            if (
                prior.shape != (9,)
                or np.any(prior <= 0)
                or not np.isclose(prior.sum(), 1)
            ):
                raise ValueError("Expected a normalized camera prior")
            outputs["posterior"] = [1, 9]
        self.labels = tuple(outputs)
        for nodes, schema in (
            (self.session.get_inputs(), expected),
            (self.session.get_outputs(), outputs),
        ):
            if {p.name: p.shape for p in nodes} != schema or any(
                p.type != "tensor(float)" for p in nodes
            ):
                raise ValueError(
                    "Graph dimensions or types disagree with the interface"
                )

    def diagnostics(self, rgba, controls):
        return self.session.run(list(self.labels), {"rgba": rgba, "controls": controls})

    def predict(self, rgb_mask, controls):
        """Pass white-composited RGB + alpha (uint8 HWC) and 8 controls."""
        if rgb_mask.shape != (self.side, self.side, 4) or rgb_mask.dtype != np.uint8:
            raise ValueError("Expected an 8-bit square four-channel input")
        c = np.ascontiguousarray(controls, dtype="f4")
        if c.shape != (8,) or not np.isfinite(c).all():
            raise ValueError("Expected eight finite controls")
        x = np.ascontiguousarray(rgb_mask.transpose(2, 0, 1)[None], dtype="f4") / 255
        result = self.diagnostics(x, c[None])
        if not all(np.isfinite(a).all() for a in result):
            raise FloatingPointError("Nonfinite prediction")
        return {
            k: v[0, 0] if k in MAPS else v[0]
            for k, v in zip(self.labels, result, strict=True)
        }
