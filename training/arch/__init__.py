"""Clean PyTorch implementation of UmbrAI 2.2 shadow networks.

Loads the shipped ``weights/pytorch/primary.pt`` (Precision 2.2, 1.27M params)
and ``weights/pytorch/mobile.pt`` (Compact 2.2, 343K params) checkpoints with
``strict=True``.
"""

from __future__ import annotations

from pathlib import Path
import torch

from .blocks import Residual, Tiny, conv, light_code, up
from .ellipsoids import Volumes
from .guide import Guide
from .scale_guide import ScaleGuide
from .sky import ContactDecoder, Sky


def build_model(cfg: dict):
    """Instantiate Precision 2.2 (ScaleGuide + Volumes) or Compact 2.2 (Guide)."""
    arch = cfg.get("arch", "guide")
    if arch != "guide":
        raise ValueError(f"Unsupported architecture '{arch}' (expected 'guide')")
    net = ScaleGuide(cfg) if cfg.get("scale_guide") else Guide(cfg)
    if cfg.get("secondary") == "sky":
        if cfg.get("local_ao"):
            net.freeze_direct = bool(cfg.get("freeze_direct", False))
            if net.freeze_direct:
                net.requires_grad_(False)
            net.sky = ContactDecoder(net.widths, cfg)
        else:
            net.sky = Sky(
                net.widths,
                w=cfg.get("sky_width", 12),
                detached=bool(cfg.get("detach_sky", False)),
                pose=bool(cfg.get("sky_pose", False)),
            )
            net.freeze_direct = bool(cfg.get("freeze_direct", False))
    return net


def load_checkpoint(path: str | Path, *, device: str = "cpu"):
    """Load an UmbrAI 2.2 PyTorch checkpoint and return ``(model, config)``."""
    state = torch.load(path, map_location=device, weights_only=True)
    cfg = state["config"]
    net = build_model(cfg)
    net.load_state_dict(state["net"], strict=True)
    net.to(device).eval()
    return net, cfg


__all__ = [
    "ContactDecoder",
    "Guide",
    "Residual",
    "ScaleGuide",
    "Sky",
    "Tiny",
    "Volumes",
    "build_model",
    "conv",
    "light_code",
    "load_checkpoint",
    "up",
]
