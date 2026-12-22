# UmbrAI Custom GPU Shadow Renderer

Why wait hours for Blender Cycles to bake static shadow datasets when soft area-light occlusion on a ground plane is a pure geometric projection problem?

This directory contains the custom shadow renderer that unlocked UmbrAI 2.0–2.2:
- **`cpu/`** — Single-threaded C++17 reference rasterizers (`cpu.cpp` 512→256 supersampled, `occlusion.cpp` single-res).
- **`metal/`** — Apple Silicon Metal shader (`ombre.metal`) and Objective-C++ runner (`bench.mm`).
- **`cuda/`** — NVIDIA CUDA 64-bit bitmask shadow rasterizer (`shadows.cu`, plus the 1M-shadow sustained benchmark `long.cu`).
- **`on_the_fly/`** — Full training-time PyTorch CUDA renderer (`studio.cu` + `visibility.cu`) that generates RGB, alpha, direct shadow, nested ambient/contact occlusion, and G-buffers directly in VRAM inside training batches.

---

## How It Works

1. **Input geometry:** World-space triangles placed on ground plane $z = 0$ plus a square area light (4×4 world transform + side length).
2. **Area-light sampling:** Sample the square lamp on a regular $8 \times 8$ grid (64 light points).
3. **Planar projection & rasterization:** Project every triangle from each light sample onto $z = 0$ and then into the camera frame.
   - **CPU (`cpu/`):** Rasterizes each light point sequentially.
   - **Metal (`metal/`):** Uses instanced vertex projection into a 64-layer `texture2d_array<half>` followed by a compute integration pass.
   - **CUDA (`cuda/`):** Packs all 64 light-sample occlusion bits into a 64-bit bitmask (`uint2`) per pixel via `atomicOr`, offloading large bounding-box triangles to a dedicated work queue (`finishLarge`), then integrates and 2×2 box-downsamples (512 → 256) in a single pass.
4. **Weighted integration:** Accumulate per-sample occlusion weighted by inverse-square distance and cosine incidence/emission terms, outputting a continuous $[0, 1]$ shadow opacity map.

---

## Quick Test (Zero Dependencies Beyond C++17 / Python)

Render a procedural 60-triangle table under mirrored left and right lights and verify symmetry (and Apple Metal parity on macOS):

```bash
python3 renderer/example.py
# On macOS (Apple Silicon / Metal):
python3 renderer/example.py --metal
```

Output is saved to `outputs/renderer-example.png`.

---

## Benchmarks & Cycles Parity

All benchmarks below measure **64 area-light samples, 512×512 rasterization with 2×2 supersampling down to 256×256**, across 72 held-out scenes (18 geometries × 4 lighting conditions: standard, soft, hard, raking).

### Throughput (Shadows / Second)

| Backend / Hardware | Resident in GPU Memory | Including Host ↔ Device Copies | Relative to Metal |
|---|---:|---:|---:|
| Apple M3 Max · CPU C++ (1 thread) | 25.2 / s | — | 0.011× |
| **Apple M3 Max · Metal** | **2,260 / s** | **2,181 / s** | **1.0×** |
| NVIDIA L4 · CUDA | 11,518 / s | 6,895 / s | 5.1× |
| NVIDIA A10 · CUDA | 11,794 / s | 8,718 / s | 5.2× |
| NVIDIA L40S · CUDA | 25,681 / s | 14,890 / s | 11.4× |
| **NVIDIA RTX PRO 6000 · CUDA** | **30,369 / s** | **21,092 / s** | **13.4×** |

- **Speedup vs Blender Cycles (M3 Max):** On a 4-light baguette control benchmark (Cycles GPU, 128 samples, 256 px), Cycles' shadow pass took **582.1 ms/shadow** (including EXR write), while Metal with host copies took **0.394 ms/shadow** in batches of 4 (**~1,479× faster**).
- **Sustained 1,000,008-shadow stress test (Modal):**
  - NVIDIA L4: **102.03 s** (9,801 shadows/s, **~$0.021** GPU cost).
  - NVIDIA RTX PRO 6000: **31.53 s** (31,713 shadows/s, **~$0.030** GPU cost).
- **On-the-fly training (`studio.cu`):** Up to **3,146 examples/s** (and **5,056 examples/s** under CUDA graph capture) on a single NVIDIA A10 *including* rendering and forward/backward training steps.

### Accuracy vs Blender Cycles (128 Samples)

Evaluated on 18 unseen geometries × 4 lights (72 scenes) against Blender Cycles 128-sample ground truth (with empirical calibration gain `0.9045` applied outside the kernel):

| Configuration | Visible IoU (@ 5% threshold) | Mean Absolute Opacity Error (Visible Union) |
|---|---:|---:|
| 256 px, 64 samples (uncalibrated) | 95.94% | 8.17 pts |
| 256 px, 16 samples (calibrated) | 94.51% | 3.97 pts |
| 256 px, 64 samples (calibrated) | 96.33% | 3.32 pts |
| 256 px, 256 samples (calibrated) | 96.78% | 3.20 pts |
| **512 → 256 px, 64 samples (calibrated)** | **96.65%** | **3.01 pts** |

- **CUDA vs Metal parity (512 → 256):** **99.9968% IoU**, mean opacity difference **0.0043 pts**; all 4 NVIDIA GPUs produced bit-identical outputs.
- **Scope:** Assumes opaque geometry under a single area light on a planar receiver ($z = 0$). Global illumination bounces, refractive glass, and translucent materials are outside the direct-shadow kernel scope (during 2.1/2.2 training, `studio.cu` adds separate multi-horizon diffuse ambient/contact passes).
