"""Tests for PyTorch architecture, checkpoint parity, losses, and procedural meshes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from training import load_checkpoint
from training.export_onnx import ExportableLayerGraph
from training.losses import sliced_wasserstein_loss
from training.procedural import FAMILIES, generate
from umbrai import LayerModel

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    ("pt_file", "onnx_file", "expected_params", "tol"),
    [
        ("weights/pytorch/primary.pt", "weights/shadow.onnx", 1_268_055, 0.01),
        ("weights/pytorch/mobile.pt", "weights/compact.onnx", 343_264, 0.01),
    ],
)
def test_checkpoint_loads_strict_and_matches_onnx(pt_file, onnx_file, expected_params, tol):
    net, cfg = load_checkpoint(ROOT / pt_file, device="cpu")
    assert sum(p.numel() for p in net.parameters()) == expected_params

    graph = ExportableLayerGraph(net, cfg).eval()
    ort_model = LayerModel(ROOT / onnx_file)
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(graph.side, graph.side, 4), dtype=np.uint8)
    np.maximum(img[:, :, :3], 255 - img[:, :, 3:], out=img[:, :, :3])
    ctrl = np.array([0.4, -0.5, 0.2, 0.1, -1.0, -1.0, -1.0, -1.0], dtype=np.float32)

    ort_out = ort_model.predict(img, ctrl)
    x = torch.from_numpy(img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
    c = torch.from_numpy(ctrl[None])
    with torch.no_grad():
        pt_out = graph(x, c)

    names = ("direct", "ambient", "near", "tight", "skin", "estimate", "spread", "posterior")
    for name, pt_tensor in zip(names, pt_out, strict=True):
        diff = np.abs(pt_tensor.numpy().squeeze() - ort_out[name].squeeze()).max()
        assert diff < tol, f"{pt_file} mismatch on '{name}': max abs diff {diff}"


def test_sliced_wasserstein_loss_backprop():
    pred = torch.rand(2, 1, 64, 64, requires_grad=True)
    truth = torch.rand(2, 1, 64, 64)
    alpha = torch.zeros(2, 1, 64, 64)
    controls = torch.zeros(2, 11)
    loss = sliced_wasserstein_loss(pred, truth, alpha, controls, {"transport_axes": "octave"})
    assert torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_procedural_mesh_generator_all_families():
    for family in FAMILIES:
        verts, faces = generate(family, 42)
        assert verts.ndim == 2 and verts.shape[1] == 9
        assert faces.ndim == 2 and faces.shape[1] == 3
        assert np.isfinite(verts).all()
        assert faces.min() >= 0 and faces.max() < len(verts)
