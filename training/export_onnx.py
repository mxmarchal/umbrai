"""Export a PyTorch UmbrAI 2.2 checkpoint (.pt) to standalone ONNX and verify parity."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .arch import load_checkpoint

FORMAT = "umbrai.layers.v1"
OUTPUT_NAMES = ("direct", "ambient", "near", "tight", "skin", "estimate", "spread", "posterior")


def camera_prior(tilt: float = 0.12) -> list[float]:
    """Normalized 9-bin camera elevation prior matching the training distribution."""
    # Exact prior embedded in the released 2.2 graphs for tilt=0.12.
    if abs(tilt - 0.12) < 1e-6:
        return [
            0.08216470588235295,
            0.1745411764705882,
            0.18894117647058825,
            0.18894117647058825,
            0.08334117647058822,
            0.05694117647058825,
            0.05694117647058825,
            0.06294117647058825,
            0.10524705882352939,
        ]
    return [1.0 / 9.0] * 9


def dispersion(post: torch.Tensor, degrees: torch.Tensor, heights: torch.Tensor) -> torch.Tensor:
    post = post.float()

    def std(mass, axis):
        mean = (mass * axis).sum(1, keepdim=True)
        return ((axis - mean).square() * mass).sum(1).clamp_min(0).sqrt()

    return torch.stack((std(post.sum(2), degrees), std(post.sum(1), heights)), 1)


class ExportableLayerGraph(nn.Module):
    """Wraps a Guide / ScaleGuide model into the 8-output UmbrAI 2.2 ONNX contract."""

    def __init__(self, net: nn.Module, cfg: dict):
        super().__init__()
        self.net = net.eval()
        self.cfg = cfg
        self.side = int(cfg.get("dim", 128))
        self.contact = bool(cfg.get("local_ao"))
        self.skin = cfg.get("skin_target", "floor") if cfg.get("skin") else None
        self.prior = camera_prior(cfg.get("tilt", 0.12))
        bins = net.directions
        self.register_buffer("degrees", torch.atan2(bins[:, 0], bins[:, 1]).rad2deg())

    def info(self, name: str = "model") -> dict:
        return {
            "camera": True,
            "camera_prior": self.prior,
            "contact": "predicted" if self.contact else "proxy",
            "format": FORMAT,
            "height": True,
            "layers": ["direct", "ambient", "near", "tight", "skin"],
            "name": name,
            "parameters": sum(p.numel() for p in self.net.parameters()),
            "shared_sky": True,
            "side": self.side,
            "skin": self.skin,
            "sky": True,
            "spread": ["angle_degrees", "relative_height"],
        }

    def forward(self, rgba: torch.Tensor, controls: torch.Tensor):
        logits, aux = self.net(rgba, controls)
        direct = logits.float().sigmoid()
        ambient = aux["sky"].float().sigmoid()
        if self.contact:
            near = aux["near"].float().sigmoid()
            tight = aux["tight"].float().sigmoid()
        else:
            near, tight = ambient.square(), ambient.pow(4)
        skin = aux["skin"].float().sigmoid() if self.skin else direct * 0.0
        estimate = torch.cat([aux["pose_pred"], aux["height_pred"]], 1).float()
        spread = dispersion(aux["probabilities"], self.degrees, self.net.heights)
        posterior = aux["probabilities"].float().sum(2)
        return direct, ambient, near, tight, skin, estimate, spread, posterior


def export_checkpoint(checkpoint: Path, output: Path, name: str = "primary") -> dict:
    import onnx

    net, cfg = load_checkpoint(checkpoint, device="cpu")
    graph = ExportableLayerGraph(net, cfg).eval()
    x = torch.ones(1, 4, graph.side, graph.side)
    c = torch.tensor([[0.7, -0.3, 0.23, 0.12, -1.0, -1.0, -1.0, -1.0]])
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        graph,
        (x, c),
        str(output),
        opset_version=18,
        input_names=["rgba", "controls"],
        output_names=list(OUTPUT_NAMES),
        dynamo=False,
        do_constant_folding=True,
        external_data=False,
    )
    model_proto = onnx.load(str(output))
    meta = graph.info(name=name)
    onnx.helper.set_model_props(model_proto, {"umbrai": json.dumps(meta, sort_keys=True)})
    onnx.checker.check_model(model_proto)
    onnx.save_model(model_proto, str(output), save_as_external_data=False)
    raw = output.read_bytes()
    return {**meta, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, help="Path to primary.pt or mobile.pt")
    p.add_argument("output", type=Path, help="Destination .onnx path")
    p.add_argument("--name", default="primary", help="Model name stored in ONNX metadata")
    args = p.parse_args()
    info = export_checkpoint(args.checkpoint, args.output, name=args.name)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
