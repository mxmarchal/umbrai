# UmbrAI 2.2 Technical Architecture

This document explains the shadow-layer representation, network design, coordinate conventions, multi-crop inference pipeline, and compositing math shared identically between the Python library (`umbrai/`), the browser Studio (`studio/`), and the PyTorch codebase (`training/`).

---

## 1. The Shadow-Layer Contract

UmbrAI predicts a **standalone straight-RGBA shadow layer** (`shadow.png`) whose alpha channel remains defined *underneath* the product cutout (`product.png`):

```text
composite = product_rgba  OVER  shadow_rgba
white     = composite     OVER  #FFFFFF
```

### Why Keeping Shadow Under the Product Matters
If you multiply the shadow alpha by `(1 - product_alpha)` before saving and then composite the product over it again in a downstream editor, semi-transparent product boundary pixels get masked *twice*, creating a bright fringe along the contour. UmbrAI avoids this by always exporting the full underlying shadow layer and letting standard Porter–Duff `source-over` handle the boundary cleanly.

### Linear Energy vs. sRGB Display Compositing
- **Natural (`linear`) mode:** Combines direct and ambient occlusion linearly in irradiance space ($Y = \text{clamp}(1 - k \cdot \text{direct} - s \cdot \text{ambient}, 0, 1)$), then applies the W3C sRGB transfer function to derive display-space black-layer alpha: $\alpha_{\text{sRGB}} = 1 - \text{sRGB}(Y)$.
- **Studio (`studio`, `close`, `side`) presets:** Combine `direct`, `near`, and `tight` channels multiplicatively in opacity space (`1 - (1 - w_d·direct)(1 - w_n·near)(1 - w_t·tight)`), scaled by global `power`, allowing artistic control over cast vs. contact density without re-running the network.
- **Optional Inner Grounding (`skin`):** Defaults to `0.0`. When enabled, gently darkens the base RGB pixels of `product.png` while preserving its straight alpha channel verbatim.

---

## 2. Neural Network Architecture (`Guide` Family)

Both shipped models are trained from scratch (no pretrained backbone) and live in `training/arch/`:

```mermaid
flowchart LR
    In["RGBA Crop (4 x N x N)\n[1-RGB_on_white, alpha]"] --> Enc["5-Stage Encoder\n(Strides 2..32)"]
    Enc --> Pose["Joint 9x10 Posterior\nCamera Angle & Rel. Height"]
    Pose --> Guide["Bayesian Override\n(Optional Manual Hints)"]
    Enc --> Sky["ContactDecoder (Lamp-Independent)\nambient >= near >= tight + skin"]
    Enc --> Vol["32-Ellipsoid Volumes\n(Precision 2.2 Only)"]
    Guide --> Vol
    Light["4D Light Controls\n(dx, dy, softness, invH)"] --> Vol
    Light --> FiLM["Smooth Light Embed\n+ FiLM Scale/Shift"]
    Guide --> FiLM
    Vol --> Dec["5-Stage Decoder\n(FiLM-Modulated Skips)"]
    Enc --> Dec
    FiLM --> Dec
    Dec --> Out["Direct Cast Shadow\n(1 x N x N)"]
```

### Precision 2.2 vs. Compact 2.2

| Component | Precision 2.2 (`shadow.onnx`) | Compact 2.2 (`compact.onnx`) |
|---|---|---|
| Base class | `ScaleGuide` (`width=16`, `dim=256`) | `Guide` (`width=8`, `dim=128`) |
| Deep receptive field | Dual tied-dilation 3×3 convs `(d=1 + d=2)/2` (0 extra params) | Standard 3×3 convs |
| Volumetric geometry head | `Volumes`: 32 anisotropic 3D ellipsoids projected via perspective Jacobians | None |
| Ambient & contact head | `ContactDecoder` (`sky_width=8`, nested log-odds) | `ContactDecoder` (`sky_width=6`, nested log-odds) |
| Parameters | 1,268,055 | 343,264 |
| FP16-packed ONNX size | 2.72 MB | 0.75 MB |

### Key Architectural Mechanisms
1. **Joint Camera & Height Posterior (`guide.py`):** From global average + max pooled bottleneck features, an MLP predicts a $9 \times 10$ discrete joint distribution over camera elevation (9 bins from 5° to 85°) and relative height (`height / longest_dim`, 10 bins from 0.04 to 1.0), plus inverse camera distance. If the user provides *only* camera elevation (or *only* relative height), the model softly reweights the joint table via Gaussian likelihoods to update the unobserved marginal consistently.
2. **Differentiable 32-Ellipsoid Projection (`ellipsoids.py`):** Predicts 32 oriented 3D extinction ellipsoids anchored on a $4 \times 4$ latent grid in product coordinates. Using the estimated camera and requested light, each ellipsoid is analytically projected onto the ground plane via full perspective Jacobians — adding area-light variance $\frac{(z \cdot r)^2}{3}$ directly into the projected 2D covariance before rasterizing a coarse shadow prior fused into the decoder skips.
3. **Monotonically Nested Contact (`sky.py`):** Rather than predicting independent channels that could contradict each other, `ContactDecoder` enforces $\text{ambient} \ge \text{near} \ge \text{tight}$ structurally in log-odds space:
   $$\text{near} = \text{sky} - \text{softplus}(z_1 + 2), \qquad \text{tight} = \text{near} - \text{softplus}(z_2 + 2).$$

---

## 3. Exact ONNX Interface & Coordinate Conventions

Both `shadow.onnx` ($N=256$) and `compact.onnx` ($N=128$) expose identical float32 tensor signatures:

### Inputs
| Tensor | Shape | Specification |
|---|---|---|
| `rgba` | `[1, 4, N, N]` | Product RGB **already composited over white** ($a C + (1 - a)$) + alpha $a$, all in $[0, 1]$ |
| `controls` | `[1, 8]` | Light and optional camera/height controls (table below) |

### Control Vector (`controls[0..7]`)
Azimuth $A \in [0^\circ, 359^\circ]$ defines the **source direction** ($0^\circ$ = right, $90^\circ$ = behind product, $180^\circ$ = left, $270^\circ$ = front). Elevation $E \in [5^\circ, 90^\circ]$ is measured up from the floor.

| Index | Formula / Range | Meaning |
|---|---|---|
| `0, 1` | $-\cos(A)/\tan(E),\ -\sin(A)/\tan(E)$ | Cast shadow slope on the ground plane |
| `2` | $[0, 1]$ | Area-light softness (`half_width / height`) |
| `3` | $[0, 0.75]$ | Inverse light height (`0` = distant directional source) |
| `4, 5, 6` | $(\sin \theta, \cos \theta, q)$ or `(-1, -1, -1)` | Optional camera elevation $\theta \in [1^\circ, 90^\circ]$ & inverse distance $q \in [0, 0.70]$ |
| `7` | $(0, 1]$ or `-1` | Optional relative height (`object_height / max_dim`) |

### Outputs
| Tensor | Shape | Meaning |
|---|---|---|
| `direct` | `[1, 1, N, N]` | Key-light occlusion (post-sigmoid) |
| `ambient` | `[1, 1, N, N]` | Diffuse sky occlusion (post-sigmoid) |
| `near`, `tight` | `[1, 1, N, N]` | Two nested ground-proximity contact maps |
| `skin` | `[1, 1, N, N]` | Optional interior grounding mask |
| `estimate` | `[1, 4]` | Estimated $(\sin \hat{\theta}, \cos \hat{\theta}, \hat{q}, \hat{h})$ |
| `spread` | `[1, 2]` | Posterior standard deviations `(angle_degrees, relative_height)` |
| `posterior` | `[1, 9]` | Marginal probability across the 9 camera elevation bins |

---

## 4. Multi-Crop Framing, Out-of-Frame Relay & Fast Relighting

A single $256 \times 256$ crop cannot simultaneously resolve crisp under-object contacts and long raking shadows extending several object-widths away. UmbrAI 2.2 solves this at inference time with three coordinated techniques (`umbrai/core/studio22.py` & `studio/optics.mjs`):

1. **Three Nested Crops (`mix` framing):** Each product is evaluated at **24%**, **44%**, and **64%** fill (with weights `1.0`, `1.0`, `0.55`), resampled via aligned separable Lanczos-3 and blended smoothly back onto the full output canvas with bicubic interpolation.
2. **Conditional Out-of-Frame Continuation (`relay`):** When canvas `--padding` is added and direct shadow energy approaches the border of the widest (24%) crop, a smooth gate activates a fourth crop shifted opposite the light source (`displaced`). A smoothstep crossfade blends the continuation into the outer crop while softening crop boundaries — eliminating hard rectangular cut lines (0 cuts across 1,296 padded canvases vs. 369 previously).
3. **Factored Relighting Graphs (`weights/series/`):** Because the image encoder, pose estimator, `ContactDecoder`, and ellipsoid attributes depend *only* on the photograph (and not on the lamp), each ONNX graph is split into `*-photo.onnx` and `*-lamp.onnx`. When dragging the light dial in the browser Studio or running `studio.series()` in Python, the photo encoder runs once and subsequent lights only execute the tiny lamp decoder.
