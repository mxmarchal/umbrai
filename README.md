# UmbrAI

**Controllable cast-shadow generation on transparent RGBA layers — from a single product photograph, running locally on CPU or in the browser.**

> *"I didn't need another image generator. I needed a shadow layer."*

[![Live Studio](https://img.shields.io/badge/Live_Studio-Try_in_Browser-ff602a?style=for-the-badge)](https://mxmarchal.github.io/umbrai/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Weights-ffd21e?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/mxmarchal/umbrai)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-blue?style=for-the-badge)](LICENSE)
[![Weights License: CC BY 4.0](https://img.shields.io/badge/Weights-CC_BY_4.0-green?style=for-the-badge)](MODEL_CARD.md)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776ab?style=for-the-badge)](pyproject.toml)

> [!NOTE]
> **Research & experimentation project — not recommended for production.**
> UmbrAI 2.2 is shared as an open-source technical study, interactive playground, and reusable renderer/training codebase. Output quality is not yet sufficient for real production use cases (lack of crispness/fine detail and artifacts under certain lighting angles — see [Limitations](#limitations)).

---

![Same product photograph relit under two opposing light directions](docs/images/light-direction-control.png)

*Left to right: input photograph on white, Precision 2.2 lit from the left (149°), lit from the right (31°), and the standalone transparent RGBA shadow layer (shown over a checkerboard). Foreground pixels are preserved untouched so white-background and transparent exports share the exact same shadow.*

---

## Try It in 30 Seconds

### 1. Live in Your Browser (Zero Backend)
Open the **[UmbrAI 2.2 Web Studio](https://mxmarchal.github.io/umbrai/)** — drop any white-background photo or transparent PNG cutout, drag the light dial, compare Precision 2.2 vs. Compact 2.2, expand the canvas for long shadows, and export transparent `shadow.png` or full layer packs. Everything executes client-side via ONNX Runtime WebAssembly; images never leave your device.

Or run the Studio locally from this repo:
```bash
python3 -m http.server 8000 --bind 127.0.0.1
# Open http://127.0.0.1:8000/studio/
```

### 2. Python CLI & Library (CPU Only, Zero PyTorch)
```bash
pip install -e .

# Generate transparent shadow + product + composite + white preview
umbrai studio/samples/mango.png -o out/mango --white

# Cast a dramatic side shadow with 50% canvas padding (shadow-only PNG)
umbrai studio/samples/spindle.png -o out/chair --preset side --padding 0.5 --only-shadow

# Use the ultra-lightweight 0.75 MB Compact model (great for fruits & fast iteration)
umbrai studio/samples/pear.png -o out/pear --model compact --azimuth 165 --elevation 25 --softness 0.30 --white
```

```python
from dataclasses import replace
from umbrai import Recipe, Studio

studio = Studio(threads=2)
product = studio.open("studio/samples/mango.png")

# Fast multi-light sweep using factored photo/lamp ONNX graphs
session = studio.series(product, model="primary")
base = Recipe(elevation=35, softness=0.18, padding=0.3)

for azimuth in (60, 120, 180):
    result = session.render(replace(base, azimuth=azimuth), only_shadow=True)
    result.shadow.save(f"shadow-{azimuth}.png")
```

### 3. Custom GPU Shadow Renderer (Zero Downloads)
```bash
python3 renderer/example.py          # C++17 CPU reference + symmetry check
python3 renderer/example.py --metal  # macOS Apple Silicon Metal parity check
```

---

## The Story Behind UmbrAI

UmbrAI started from a concrete production problem I ran into during professional e-commerce packshot work: **delivering 2K product images where a white-background export and a transparent PNG export share the exact same soft cast shadow**.

Three seemingly obvious approaches failed in sequence:
1. **Pure computational background subtraction** broke down at contact points and left matting halos.
2. **Generative transparent PNG APIs** (with a custom RGB + alpha split-upscaling pipeline to reach 2K) created vendor lock-in when transparency support churned — and even newer transparent-capable models still produce blocky artifacts in soft translucent shadows with no post-hoc light control.
3. **Commercial shadow APIs** proved the UX was possible, but cost ~$0.10/image at scale — and revealed the core insight: decompose the problem into **`product_rgba + predicted shadow_alpha -> deterministic compositing`**.

Building an open, local alternative from scratch on a tight budget took four distinct engineering phases:
- **Phase 1 — Pseudo-Labels:** Extracted 2,798 pairs, fixed contact halo bugs (`ignore_mask`, edge solidification), and trained a baseline U-Net. Proved the abstraction worked, but pseudo-labels lacked light or geometry control.
- **Phase 2 — Blender Cycles Synthetic Data & RunPod (S001–S016):** Built a 48,000-image Cycles pipeline on an M3 Max and trained on rented RTX 4090s. Uncovered RGB shortcut leakage, linear-vs-sRGB compositing bugs, floating-mesh placement bias (7.41% median float), and why 2D mask priors alone hit a geometric wall.
- **Phase 3 — Custom GPU Shadow Renderer:** Replaced slow Cycles baking with a specialized 64-sample area-light planar rasterizer written in C++, Apple Metal (**2,260 shadows/s** on M3 Max, ~1,480× faster than Cycles' shadow pass), and CUDA (**31,713 shadows/s** on RTX PRO 6000 — **1 million shadows in 31.5 seconds for $0.03**).
- **Phase 4 — On-the-Fly Training & Three 12-Hour Campaigns (2.0 → 2.1 → 2.2):** Embedded the CUDA renderer directly inside PyTorch batches (**up to 5,056 examples/s** with CUDA graphs), curated **41,776 permissively licensed 3D meshes**, and ran three disciplined, pre-registered 12-hour campaigns on Modal for **~$68.56 total compute** ($19.63 + $22.83 + $26.10).

Read the full narrative in **[`docs/story.md`](docs/story.md)**.

---

## Repository Map (4 Building Blocks)

| Directory | What It Contains | Key Dependencies |
|---|---|---|
| **[`umbrai/`](umbrai/)** | Portable CPU inference package & CLI (`Studio`, `Recipe`, `Series`), multi-crop framing, out-of-frame continuation, auto-keying, straight-RGBA compositing | `numpy`, `Pillow`, `onnxruntime` |
| **[`studio/`](studio/)** | Zero-backend, zero-bundler interactive browser Studio (deployed to GitHub Pages) using ONNX Runtime Web WASM & factored relighting graphs | Modern browser |
| **[`renderer/`](renderer/)** | Custom shadow renderer in C++17 (`cpu/`), Apple Metal (`metal/`), NVIDIA CUDA (`cuda/`), and PyTorch on-the-fly CUDA training kernel (`on_the_fly/studio.cu`) | C++17 / Metal / CUDA |
| **[`training/`](training/)** | Clean PyTorch `Guide` / `ScaleGuide` + 32-ellipsoid `Volumes` + nested `ContactDecoder` architectures, Sliced Wasserstein loss, 8-family procedural 3D generator, and ONNX exporter | `torch`, `onnx` |
| **[`weights/`](weights/)** | SHA-256 verified UmbrAI 2.2 ONNX graphs (`shadow.onnx`, `compact.onnx`, `key.onnx`, `clean.onnx`, factored `series/` graphs) + PyTorch checkpoints (`primary.pt`, `mobile.pt`) | — |
| **[`docs/`](docs/)** | Engineering story ([`story.md`](docs/story.md)), technical architecture ([`architecture.md`](docs/architecture.md)), campaign results & failure analysis ([`campaigns.md`](docs/campaigns.md)) | — |

---

## Models & Key Benchmarks

### Shipped UmbrAI 2.2 Networks

| Model | Parameters | ONNX Size | Internal Grid | White Photo → Shadow (1500 px CPU) | Browser Relight | Recommended For |
|---|---:|---:|---:|---:|---:|---|
| **Precision 2.2** (`shadow.onnx`) | 1,268,055 | **2.72 MB** | 256 × 256 | **0.513 s** | ~296 ms | General products, furniture, fine contacts |
| **Compact 2.2** (`compact.onnx`) | 343,264 | **0.75 MB** | 128 × 128 | **0.416 s** | ~111 ms | Fruits, compact objects, rapid iteration |

### Held-Out Confirmation Results (Pre-Registered Before Test Evaluation)

| Benchmark | Reference (2.1) | UmbrAI 2.2 | Gain | Win Rate |
|---|---:|---:|---:|---:|
| 1,238 unseen 3D objects × 6 views (Precision vs. Transport recropped, 384 px) | 52.97 | **54.62** | **+1.65** [1.49, 1.81] | **949 / 1,238** |
| Same confirmation benchmark at 768 px | 52.89 | **54.54** | **+1.65** | **952 / 1,238** |
| Hard-shape subset (382 unseen objects, 384 px) | 46.05 | **47.69** | **+1.65** | **293 / 382** |
| Compact 2.2 vs. Compact 2.1 recropped (384 px) | 51.15 | **52.25** | **+1.10** | **878 / 1,238** |
| Independent Blender Cycles test (12 objects, 108 scenes, direct occlusion) | — | — | **+1.38** [0.23, 2.56] | — |
| Out-of-frame hard seam cuts across 1,296 padded canvases | 369 cuts | **0 cuts** | −100% | — |

### Visual Comparisons Against Blender Cycles (Successes & Failure Modes)

![UmbrAI 2.1 vs 2.2 vs Blender Cycles under narrow side light](docs/images/cycles-direct-side.png)

*Left to right: Transport 2.1 (recropped), Precision 2.2, and Blender Cycles ground truth (33° camera, narrow side light). Both models receive only a 384 px photo on white — no 3D mesh. Notice how Precision 2.2 improves overall shape and density on the bread roll while both models still struggle to separate individual chair spindles.*

![UmbrAI 2.1 vs 2.2 vs Blender Cycles on hard shapes](docs/images/cycles-hard-shapes.png)

*Hard shapes under high 72° view (donut, mug, arc lamp, intertwined loops). Showing real failures is deliberate: thin arches, hollow handles, and complex loops remain genuinely ambiguous from a single 2D view.*

---

## Custom GPU Renderer Throughput

| Hardware / Backend (64 light samples, 512 → 256 px) | Resident in GPU Memory | With Host ↔ Device Copies |
|---|---:|---:|
| Apple M3 Max · C++ CPU (1 thread) | 25.2 shadows/s | — |
| **Apple M3 Max · Metal** | **2,260 shadows/s** | **2,181 shadows/s** |
| NVIDIA L4 · CUDA | 11,518 shadows/s | 6,895 shadows/s |
| NVIDIA A10 · CUDA | 11,794 shadows/s | 8,718 shadows/s |
| NVIDIA L40S · CUDA | 25,681 shadows/s | 14,890 shadows/s |
| **NVIDIA RTX PRO 6000 · CUDA** | **30,369 shadows/s** | **21,092 shadows/s** |

Parity against Blender Cycles (128 samples, 72 held-out scenes): **96.65% visible IoU**, **3.01 pts** mean opacity error; CUDA vs. Metal parity: **99.9968% IoU**. Full details in [`renderer/README.md`](renderer/README.md).

---

## Limitations

- **Sharpness, fine detail & light-angle artifacts:** Shadows can still lack crispness or fine contour detail (internal grids are 256×256 / 128×128), and certain light angles — especially low/raking ones — can produce visible artifacts.
- **Thin openings & legs:** Spindle chairs, wire baskets, and slatted shelves often have narrow light slits bridged over under hard raking light.
- **Hidden 3D geometry:** Two objects with identical visible silhouettes from a single camera (such as a shelf with or without a hidden rear panel) can physically cast different shadows.
- **No product relighting:** UmbrAI synthesizes the ground shadow while leaving product pixels intact; extreme light directions contradicting strong studio highlights baked into the input photo will look mismatched.
- **Bright white / transparent products:** Automatic white-background keying can clip white edges; pass a clean transparent PNG or `--mask` whenever possible.
- **Real-photo ground truth:** Real-product benchmarks (Amazon Berkeley Objects, Fruits-360) still used mesh-aligned simulated shadows rather than physically photographed empty-table pairs.

---

## Licenses & Attribution

- **Source Code:** [MIT License](LICENSE) — free for personal and commercial use.
- **Model Weights & Bundled Samples:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (commercial use permitted with attribution; see [`MODEL_CARD.md`](MODEL_CARD.md) and [`NOTICE.md`](NOTICE.md)).
- **Clean Data Provenance:** All 3D training meshes were strictly filtered to **CC BY 4.0**, **CC0 1.0**, and original procedural geometry (zero Non-Commercial, zero ShareAlike, and **zero PhotoRoom data** in training, validation, or releases).
