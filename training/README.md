# UmbrAI 2.2 · PyTorch Architecture & Training

This directory contains the clean PyTorch implementation of the UmbrAI 2.2 networks, key training losses, the procedural 3D stress-shape generator, and the ONNX export script.

Both shipped checkpoints (`weights/pytorch/primary.pt` and `weights/pytorch/mobile.pt`) load directly with `strict=True`:

```python
from training import load_checkpoint

precision, cfg = load_checkpoint("weights/pytorch/primary.pt")
compact, cfg_c = load_checkpoint("weights/pytorch/mobile.pt")
print("Precision params:", sum(p.numel() for p in precision.parameters()))  # 1,268,055
print("Compact params:  ", sum(p.numel() for p in compact.parameters()))    # 343,264
```

---

## Architecture Overview

Both models belong to the **Guide** family (`training/arch/`):

1. **Image Encoder (`blocks.py`)**: 5-stage Conv-BN-SiLU + Residual encoder (strides 2, 4, 8, 16, 32) consuming `[1 - RGB_on_white, alpha]`.
   - **Compact 2.2** (`width=8`, 128×128 input): `Guide`.
   - **Precision 2.2** (`width=16`, 256×256 input): `ScaleGuide` (`scale_guide.py`) replaces deep 3×3 convolutions with zero-extra-parameter dual tied-dilation convolutions (`(conv_d1 + conv_d2) / 2`) so the receptive field matches the full product while shallow skips stay sharp.
2. **Joint Camera & Height Estimator (`guide.py`)**: Predicts a 9×10 joint posterior over camera elevation (9 bins, 5°–85°) and relative object height (10 bins, 0.04–1.0), plus inverse camera distance. Optional user overrides smoothly reweight the joint distribution via Gaussian likelihoods.
3. **32-Ellipsoid Differentiable Volumetric Head (`ellipsoids.py`, Precision 2.2 only)**: Predicts 32 anisotropic 3D extinction ellipsoids in product coordinates from the 4×4 bottleneck, then analytically projects them onto the ground plane under the requested light using full perspective Jacobians — supplying a geometric shadow prior without needing a 3D mesh at inference.
4. **FiLM Light Modulation & Decoder (`blocks.py`, `guide.py`)**: Smoothly embeds the 4D light vector + estimated pose/height and modulates all 5 decoder skip levels via FiLM scale/shift pairs to output the `direct` shadow logit.
5. **Nested Ambient & Contact Decoder (`sky.py`)**: A lamp-independent branch sharing encoder features that decodes monotonically nested occlusion maps (`ambient >= near >= tight` enforced in log-odds via `softplus`) plus the optional `skin` interior grounding mask.

---

## On-the-Fly Training Loop

Unlike UmbrAI v1 (which pre-rendered 48,000 static Blender Cycles PNGs onto disk), UmbrAI 2.0–2.2 rendered every training batch **on the fly in GPU VRAM** using [`renderer/on_the_fly/studio.cu`](../renderer/on_the_fly/studio.cu):

- **Throughput:** 3,146 examples/s on a single NVIDIA A10 (5,056 examples/s under CUDA graph capture), rendering RGB, alpha, direct cast shadow, multi-horizon ambient/contact occlusion, and G-buffers simultaneously.
- **Key losses (`losses/`):**
  - Weighted L1 + BCE on visible/hidden shadow regions + soft overlap.
  - **1D Sliced Wasserstein optimal transport (`losses/transport.py`)** over projected shadow histograms across 8 directions, penalizing displaced shadow mass even when pixel overlap is small.
  - Auxiliary ellipsoid reprojection loss (matching both the product silhouette and the ground shadow).
  - Nested contact & boundary-band supervision for `near`, `tight`, and `skin`.
- **Encoder Weight Transfer (2.2):** Precision 2.2 merges 65% of the image encoder trained on 18,531 filtered Objaverse meshes with 35% of the core-sources continuation, keeping the core projection/contact decoders intact.

---

## Procedural 3D Stress Generator

`training/procedural.py` generates deterministic meshes across 8 geometric stress families (`knots`, `basket`, `branches`, `chain`, `lobed`, `lamp`, `spring`, `rosette`) with zero external assets:

```python
from training.procedural import FAMILIES, generate

vertices, faces = generate("rosette", seed=42)
print(vertices.shape, faces.shape)  # (N, 9) [xyz, normals, rgb], (M, 3)
```

---

## Exporting to ONNX

```bash
python3 -m training.export_onnx weights/pytorch/primary.pt /tmp/shadow.onnx --name primary
```
