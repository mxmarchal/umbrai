# UmbrAI 2.2 Model Card

UmbrAI 2.2 provides two compact, CPU-friendly neural networks that generate controllable cast shadows on a transparent RGBA layer from a single product photograph (either on a white background or already cut out).

- **Hugging Face Hub:** [mxmarchal/umbrai](https://huggingface.co/mxmarchal/umbrai)
- **Model Weights License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (commercial use permitted with attribution; see [NOTICE.md](NOTICE.md)).
- **Code License:** [MIT](LICENSE).

---

## Models Included

| Model | ONNX File | PyTorch Checkpoint | Internal Grid | Parameters | ONNX Size | CPU Time (1500 px) | Browser Relight | Recommended Use |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Precision 2.2** | `weights/shadow.onnx` | `weights/pytorch/primary.pt` | 256 × 256 | 1,268,055 | 2.72 MB | 0.513 s | ~296 ms | General products, furniture, fine contacts |
| **Compact 2.2** | `weights/compact.onnx` | `weights/pytorch/mobile.pt` | 128 × 128 | 343,264 | 0.75 MB | 0.416 s | ~111 ms | Fruits, compact objects, fast iteration |
| **Auto-Cutout** | `weights/key.onnx` | — | Tiled | — | 153 KB | — | — | Automatic foreground matting on white photos |
| **Shadow Cleaner** | `weights/clean.onnx` | — | Tiled | — | 153 KB | — | — | Experimental matting when photo already has a shadow |

Factored relighting graphs (`weights/series/{primary,compact}-{photo,lamp}.onnx`) are also included so repeated light changes on the same product skip re-running the image encoder.

### SHA-256 Checksums

| File | SHA-256 |
|---|---|
| `weights/shadow.onnx` | `99af0d70f323f3252f002da7e988e1420cd6e4e4adeec3736d395406e0dcfe2a` |
| `weights/compact.onnx` | `e158629ec9513f3f472062b4f481043e56b5a8c817e3ad27b60bb7710d9bc8c5` |
| `weights/key.onnx` | `d66adccc765e15c22735319d1b9cab1c4484ab0d99242cb7617c74273a145551` |
| `weights/clean.onnx` | `a4eaa451354af70cdb7da97ce9fa4a12b1e5481a977f0c46ebcf0eccd139f662` |

---

## Architecture & Interface

Both shadow models share the **Guide** encoder-decoder architecture (`training/arch/guide.py`):
- **Input:**
  - `rgba`: `[1, 4, N, N]` float32 (`N=256` for Precision, `N=128` for Compact) — product RGB composited over white (`a·C + (1 - a)`) plus alpha channel `a`.
  - `controls`: `[1, 8]` float32 — light cast slope `(-cos A / tan E, -sin A / tan E)`, light softness (`half_width / height`), inverse light height, optional camera `(sin θ, cos θ, inv_distance)` or `-1`, optional relative object height or `-1`.
- **Internal mechanism:**
  - Jointly estimates a `9 × 10` posterior over camera elevation and relative object height (with optional user override via soft Bayesian reweighting).
  - Modulates decoder skip features via FiLM conditioning from light + pose embeddings; Precision 2.2 additionally includes a 32-ellipsoid latent volume projection block.
- **Outputs:**
  - 5 spatial maps `[1, 1, N, N]` (post-sigmoid): `direct` (key-light occlusion), `ambient` (sky occlusion), `near` (diffuse contact), `tight` (crisp contact), `skin` (optional interior grounding mask).
  - Pose diagnostics: `estimate [1, 4]`, `spread [1, 2]`, `posterior [1, 9]`.
- **Multi-crop & Out-of-Frame Continuation:** At inference, each photo is evaluated across three nested crops (24%, 44%, 64% fill) to capture both fine contact and long cast shadows. When padding is added and the shadow reaches the outer crop boundary, a conditional shifted pass extends the shadow smoothly with zero hard seams.

### Weight Assembly (2.2)

- **Precision 2.2** retains the projection and contact blocks of a Transport 2.1 model continued on the core sources (960,000 presentations), while merging **65%** of the image encoder weights from the twin branch trained on 18,531 filtered Objaverse meshes and **35%** from the core continuation.
- **Compact 2.2** transfers 100% of the image encoder between two 128 px continuations (320,000 presentations each).

---

## Training Data

Trained from scratch via **on-the-fly CUDA rendering** (`renderer/on_the_fly/studio.cu`) directly inside PyTorch batches — no static rendered dataset on disk.

| Source | Training | Dev | Held-out Confirmation | Excluded |
|---|---:|---:|---:|---:|
| Objaverse (CC BY 4.0 & CC0 only) | 22,287 | 1,340 | 1,238 | 842 |
| UmbrAI Procedural v2 | 6,144 | 1,024 rosettes | 1,024 knots | 0 |
| Core Historical Stock (Procedural Food + GSO + Objaverse CC0 + 2.1 Food) | ~1,559 | 96 | 128 | — |

Author identities and visually similar meshes (detected via 4-view silhouette matching and vertex hashing) were grouped transitively before splitting to prevent train/test leakage. **Zero PhotoRoom images** and **zero NC/SA-licensed meshes** were used.

---

## Evaluation Summary

All confirmation metrics were locked and committed before opening the held-out test set. The primary metric is **soft visible opacity overlap** (0–100 scale, measuring agreement of shadow mass on the visible floor; 1 point is not 1% of "acceptable photos").

| Benchmark | Reference (2.1) | UmbrAI 2.2 | Delta | Win Rate |
|---|---:|---:|---:|---:|
| 1,238 held-out 3D objects × 6 views (Precision vs Transport recropped, 384 px) | 52.97 | **54.62** | **+1.65** [1.49, 1.81] | 949 / 1,238 |
| Same confirmation benchmark at 768 px | 52.89 | **54.54** | **+1.65** | 952 / 1,238 |
| Hard-shape subset (382 objects, 384 px) | 46.05 | **47.69** | **+1.65** | 293 / 382 |
| Compact 2.2 vs Compact 2.1 recropped (384 px) | 51.15 | **52.25** | **+1.10** | 878 / 1,238 |
| Independent Blender Cycles test (12 objects, 108 scenes, direct occlusion) | — | — | **+1.38** [0.23, 2.56] | — |
| Out-of-frame seam cuts across 1,296 padded canvases | 369 cuts | **0 cuts** | — | — |

### Known Limitations

1. **Sharpness, fine detail & light-angle artifacts:** Because the internal grids stay compact (256×256 for Precision, 128×128 for Compact), cast shadows can look softer or lack fine contour detail compared to a raytracer, and certain light angles (especially low/raking directions) can still introduce visible artifacts.
2. **Fine openings & thin legs:** Spindle chairs, open shelves, and thin handles remain challenging. Under hard raking light, the model frequently fills narrow gaps between legs rather than separating every slit cleanly (strict opening separation remains ~3.1/100 on hard cases).
3. **Occluded geometry ambiguity:** A single 2D photograph cannot uniquely determine hidden back supports (e.g., two shelves that look identical from three cameras can cast different shadows).
4. **No product relighting:** The model preserves the input product pixels and synthesizes a ground shadow. If the requested light direction strongly contradicts highlights already baked into the photo, the composite may look inconsistent.
5. **White-on-white & transparent objects:** Automatic white-background keying (`key.onnx`) can eat bright product edges or miss glass/translucent objects. Supplying an explicit PNG alpha channel or binary mask always takes precedence and is recommended for bright/white products.
6. **Real-photo ground truth:** Real-photo evaluations (Amazon Berkeley Objects, Fruits-360) still relied on simulated ground-truth shadows via mesh alignment rather than physically photographed empty-table vs. product-on-table pairs.
