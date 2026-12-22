"""Guide architecture: joint camera/height posterior + optional manual overrides."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from torch import nn

from .blocks import Tiny, light_code


def select_hints(controls, training: bool, camera_p: float, height_p: float, jitter: bool):
    b = controls.shape[0]
    invalid = controls.new_full((b, 4), -1.0)
    if not training:
        if controls.shape[1] == 8:
            return controls[:, 4:8]
        if controls.shape[1] == 7:
            return torch.cat((controls[:, 4:], invalid[:, 3:]), 1)
        return invalid
    if controls.shape[1] != 11:
        raise ValueError("Training requires the 11-channel scene vector")
    draw = torch.rand_like(controls[:, :5])
    camera = controls[:, 4:7]
    height = controls[:, 7:8]
    if jitter:
        angle = torch.atan2(camera[:, :1], camera[:, 1:2])
        angle = (angle + (draw[:, 2:3] - 0.5) * math.pi / 12).clamp(0.015, math.pi / 2)
        q = (camera[:, 2:3] + 0.18 * (draw[:, 3:4] - 0.5)).clamp(0, 0.65)
        camera = torch.cat((angle.sin(), angle.cos(), q), 1)
        height = (height + 0.18 * (draw[:, 4:5] - 0.5)).clamp(0.01, 1.0)
    return torch.cat(
        [
            torch.where(draw[:, :1] < camera_p, camera, invalid[:, :3]),
            torch.where(draw[:, 1:2] < height_p, height, invalid[:, 3:]),
        ],
        1,
    )


class Guide(Tiny):
    """Autonomous product shadow network with joint 9x10 (camera, height) inference."""

    def __init__(self, cfg: dict):
        if cfg.get("cue") != "mix" or cfg.get("camera"):
            raise ValueError("Guide expects cue='mix' and camera=False")
        super().__init__(cfg)
        self.local_ao = bool(cfg.get("local_ao"))
        self.distribution = cfg.get("distribution", "joint")
        self.reweight = cfg.get("adapt", True)
        self.height_mix = cfg.get("height_mix", 0.3)
        self.jitter = bool(cfg.get("jitter_cues", False))
        self.ordinal = False

        k = self.widths[0]
        heights = torch.tensor(
            [0.04, 0.14, 0.25, 0.36, 0.47, 0.58, 0.69, 0.80, 0.91, 1.0]
        )
        self.register_buffer("heights", heights)
        self.estimator = nn.Sequential(
            nn.Linear(2 * k, 160),
            nn.SiLU(),
            nn.Linear(160, 91 if self.distribution == "joint" else 20),
        )
        self.modulate[0] = nn.Linear(12 + self.extra_light, 128)

        if cfg.get("ellipsoids"):
            from .ellipsoids import Volumes

            self.volumes = Volumes(self.widths, cfg)

    def summarize(self, k: torch.Tensor):
        pooled = torch.cat([k.mean((2, 3)), k.amax((2, 3))], 1)
        return self.estimator(pooled).float()

    def posterior(self, logits: torch.Tensor, aux: dict):
        scores = logits[:, :90].reshape(-1, 9, 10)
        probs = logits[:, :90].softmax(1).reshape(-1, 9, 10)
        aux["joint_logits"] = scores
        aux["pose_logits"] = torch.logsumexp(scores, 2)
        return probs, logits[:, -1:].sigmoid() * 0.65

    def values(self, probs: torch.Tensor, q: torch.Tensor):
        a, h = probs.sum(2), probs.sum(1)
        orientation = (a @ self.directions).float()
        angle = F.normalize(orientation, dim=1)
        height = (h * self.heights).sum(1, keepdim=True)
        return torch.cat((angle, q), 1), height

    def guided(self, post, q, hints, cam, z):
        angle = hints[:, :3]
        height = hints[:, 3:]
        has_camera = angle[:, :1] >= 0
        has_height = height > 0
        if self.reweight and self.distribution == "joint":
            # Condition the unobserved marginal on any user-supplied hint.
            d2 = (self.directions[None] - angle[:, None, :2]).square().sum(2)
            h2 = (height - self.heights).square()
            wa = torch.where(has_camera, torch.exp(-d2 / (2 * 0.15**2)), 1.0)
            wh = torch.where(has_height, torch.exp(-h2 / (2 * 0.10**2)), 1.0)
            joint = post * wa[:, :, None] * wh[:, None, :]
            mass = joint.sum((1, 2), keepdim=True)
            joint = torch.where(mass > 1.0e-8, joint / mass.clamp_min(1.0e-8), post)
            cam, z = self.values(joint, q)
        return torch.where(has_camera, angle, cam), torch.where(has_height, height, z)

    def forward(self, rgba: torch.Tensor, controls: torch.Tensor):
        skips, aux = self.encode(rgba)
        scores = self.summarize(skips[0])
        post, q = self.posterior(scores, aux)
        cam, z = self.values(post, q)
        aux.update(
            pose_pred=cam,
            height_pred=z,
            probabilities=post,
            height_levels=self.heights,
        )
        hints = select_hints(
            controls, self.training, self.pose_mix, self.height_mix, self.jitter
        )
        view, height = self.guided(post, q, hints, cam, z)
        aux["view_used"] = torch.cat([view, height], 1)
        if hasattr(self, "sky") and self.sky.pose:
            aux["sky"] = self.sky(skips, aux["view_used"])
        if self.local_ao:
            self.sky.separate_layers(aux)
        code = torch.cat(
            [light_code(controls, embedding=self.embedding), view, height], 1
        )
        if hasattr(self, "volumes"):
            skips = self.volumes(rgba, skips, aux, controls)
        x = self.decode(skips, code)
        output = F.interpolate(
            self.final(x).float(),
            scale_factor=2.0,
            mode="bilinear",
            align_corners=False,
        )
        return output, aux
