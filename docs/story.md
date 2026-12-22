# The Story of UmbrAI

*From an everyday e-commerce packshot headache to a custom 31,000-shadows/sec GPU renderer and sub-3 MB neural shadow models — built on a ~$70 cloud compute budget.*

---

## 1. A Deceptively Simple Production Spec

UmbrAI started from a real constraint I hit during professional e-commerce packshot work. We were using generative AI to produce studio product imagery, and the delivery spec looked trivial on paper:

1. **One 2K (`2048 × 2048`) image** of the product with a soft cast shadow on a pure white (`#FFFFFF`) background.
2. **One 2K transparent PNG** of the *exact same product* with the *exact same cast shadow*, ready to drop onto any page or colored banner.

In practice, this spec turned out to be surprisingly nasty:
- When I started this project, most state-of-the-art image generators only output RGB, not clean RGBA transparency. Even newer models that do support transparent PNG output (such as GPT-Image-2.5 or Nano Banana 3) still frequently leave noticeable blocky compression artifacts in soft, semi-transparent shadow gradients.
- Even when prompted for a "pure white background", RGB generators output near-white gradients (`#F8F8F8`), baked shadows, and soft edges that standard background removers either erase completely (deleting the shadow) or leave behind as muddy halos.
- Most importantly, any pipeline that treats the white export and transparent export independently risks subtle mismatches between the two — and bakes the shadow permanently with no control over light direction or softness.

---

## 2. Three Dead Ends (and One Crucial Insight)

### Attempt #1: Pure Computational Layer Splitting
My first instinct was purely deterministic: run a cutout mask on the product, subtract the white background from everything outside the mask, turn the residual into a black alpha layer, and recompose both deliverables.

Reality hit fast: **contact shadows are hard.** Where the bottom of a fruit or bottle meets the floor, product alpha, anti-aliasing, and cast shadow overlap. Erode the shadow too aggressively to avoid bleeding into the product and you get a bright floating halo; keep it tight and you contaminate the product's edges. Post-processing blurs never looked production-ready.

### Attempt #2: Native Transparent GenAI + Alpha Split-Upscaling
Next, I tried the only major model at the time capable of native transparent PNG output (`GPT-Image-1.5`). Its output was capped at 1024 px, and standard upscalers destroy transparency — so I split each RGBA output into two images (RGB channels + grayscale alpha channel), upscaled both independently, and re-merged them into a crisp 2K RGBA PNG.

That trick actually worked! But it left two structural flaws:
- Quality lagged behind newer RGB-only generators, and even when later models (like GPT-Image-2.5 and Nano Banana 3) added or brought back native transparency, soft translucent shadows still tended to show blocky PNG artifacts with no way to adjust lighting afterward.
- Total vendor lock-in to a single proprietary endpoint — a risk that materialized almost immediately when GPT-Image-2 temporarily dropped native transparent output altogether.

### Attempt #3: Commercial Shadow Services
Tools like Photoroom proved that controllable, studio-grade product shadows *could* be generated cleanly from a cutout — fast, adjustable, and realistic. At ~$0.10 per image, however, commercial APIs get expensive quickly at catalog scale.

More importantly, seeing them work sparked the single most important realization of the entire project:

> **I didn't need another image generator. I needed a shadow layer.**

Instead of asking a massive diffusion model to hallucinate a final RGBA packshot in one shot, decompose the problem cleanly:

```text
product RGBA + light controls  ──▶  shadow alpha matte  ──▶  deterministic compositing
```

Once you have a standalone straight-RGBA shadow layer that stays defined *underneath* the product, both deliverables become trivial and guaranteed identical:
- `transparent.png = product_rgba OVER shadow_rgba`
- `white.png = transparent.png OVER #FFFFFF`

---

## 3. Phase 1 — Pseudo-Labels & Proof of Abstraction (April 2026)

I started lean: could a tiny U-Net learn `product_rgba -> shadow_alpha` from ~2,800 existing production-style product pairs?

The very first obstacle wasn't even a machine learning bug — it was a compositing and data-extraction bug. Because the source transparent PNGs already had baked shadows, naive extraction eroded shadow pixels too far from the product contour, creating visible floating gaps on complex organic shapes. Fixing this required three careful changes:
- Using an `ignore_mask` to down-weight ambiguous boundary pixels in the loss *without* deleting real contact shadow from the target.
- Solidifying semi-transparent foreground RGB fringes from nearest opaque pixels.
- Lightly decontaminating white matte bleed before recomposing.

With that fixed, a compact U-Net learned surprisingly plausible shadows. **The representation worked.**

But pseudo-labels hit a hard structural ceiling:
- There was no ground-truth light direction, elevation, or softness — the model could only guess one fixed average shadow.
- Real photos hide the shadow *underneath* the product.
- Complex or upright shapes produced "curtain" artifacts and detached bases.

---

## 4. Phase 2 — Blender Cycles Synthetic Data & RunPod (April–May 2026)

Inspired by Jasper Research's [*Controllable Shadow Generation with Single-Step Diffusion Models from Synthetic Data*](https://arxiv.org/abs/2412.11972) ([project page](https://gojasper.github.io/controllable-shadow-generation-project/)), I pivoted to synthetic 3D supervision — starting from zero Blender experience by scripting headless Blender Cycles renders of a single cube, verifying the shadow math, and scaling up on a MacBook Pro M3 Max:

- **1,000 permissively licensed 3D assets:** 500 locally generated procedural food meshes, 381 Google Scanned Objects (CC BY 4.0), and 119 Objaverse CC0 meshes.
- **Dataset v1 → v2:** 16 deterministic lighting variations × 3 scales = **48,000 rendered samples** (46,312 passing automated QA), split strictly by object identity.
- **Training on rented RunPod RTX 4090s (Runs S001–S016)** + an early interactive ONNX/WebGPU browser demo (running S009).

This phase was packed with hard-won lessons that shaped everything afterward:
1. **RGB Shortcut Leakage (S001):** Because synthetic meshes had narrow material diversity, feeding raw RGB caused wave/lobe artifacts on real photographs. Removing RGB stabilized early runs — *at the cost of blinding the model to internal 3D shading cues*.
2. **Target Aliasing Bug (S012 → S014):** An audit caught that `shadow_full_matte` was missing under-object fill. Switching to a contact-aware matte target (`S014`) fixed grounding on compact fruits (like mangoes and watermelons), yet failed on upright or grouped objects (broccoli, bananas, grapes).
3. **2D Mask Priors Aren't Enough (S015–S016):** Adding hand-crafted support bands (`S015`) or an affine projected mask prior (`S016`) produced clean negative results: two 3D objects with the same 2D silhouette remain indistinguishable if the model has no depth/volume cues.
4. **The September 2026 Deep Audit:** Stepping back and auditing every line of the v1/v2 pipeline uncovered four structural flaws:
   - **Floating meshes:** Replaying the historical placement on 500 procedural foods revealed all 500 floated slightly above $z = 0$ (median gap **7.41%** of height!).
   - **Single fixed camera:** All 48,000 renders shared one camera elevation, and nearly 60% of shadows hit the canvas edge.
   - **Linear vs. sRGB mismatch:** Cycles shadow transmittance was extracted in linear space (`1 - L_shadow / L_empty`) but composited directly in sRGB display space, making shadows systematically too dark.
   - **Data bottleneck:** Rendering 48,000 static Cycles images took hours and froze lighting/camera distributions on disk.

---

## 5. Phase 3 — Building a Custom GPU Shadow Renderer (December 2026)

Instead of rendering another slow static Blender dataset, I asked a simpler question: **if we only need physically accurate direct occlusion from a square area light onto a flat ground plane $z = 0$, why are we raytracing 128-sample Cycles path bounces at 600–700 ms per image?**

I wrote a specialized planar triangle-projection shadow renderer from scratch across three backends:
1. **CPU C++17 reference (`renderer/cpu/`):** 25.2 shadows/s on 1 core.
2. **Apple Metal (`renderer/metal/`):** Instanced vertex projection into a 64-layer texture array + compute integration → **2,260 shadows/s** on M3 Max (**~1,480× faster** than Cycles' shadow pass on the same Mac!).
3. **NVIDIA CUDA (`renderer/cuda/`):** 64-bit bitmask (`uint2`) occlusion per pixel via `atomicOr` with a dedicated work queue for large triangles → **11,518 shadows/s** on L4 and **30,369 shadows/s** on RTX PRO 6000.

In a sustained 1,000,008-shadow stress test on Modal, an RTX PRO 6000 computed **one million shadows in 31.53 seconds for $0.03**. Validated against 72 held-out Blender Cycles (128-sample) scenes across 18 unseen objects, the 512→256 calibrated renderer achieved **96.65% visible IoU** and **3.01 pts MAE** (with **99.9968% IoU** parity between CUDA and Metal).

---

## 6. Phase 4 — On-the-Fly Training & Campaigns 2.0 → 2.1 → 2.2 (December 2026)

With rendering 1,000× faster, static datasets became obsolete. I extended the CUDA kernel (`renderer/on_the_fly/studio.cu`) to render **RGB, alpha, direct shadow, multi-horizon ambient/contact occlusion, and G-buffers directly into PyTorch VRAM during every training step** — hitting **3,146 examples/s** on a single NVIDIA A10 (and **5,056 examples/s** with CUDA graph capture).

Then came three disciplined, pre-registered 12-hour research campaigns on Modal, each strictly capped in compute budget:

### UmbrAI 2.0 ($19.63)
- Proved end-to-end training from scratch on 1,317 core assets + 12,800 procedural assemblies (293 experiments across 21 architecture variants).
- Settled on the **Guide** encoder-decoder architecture: jointly estimates camera elevation and relative object height from a single RGB+alpha crop, modulates skips via FiLM from smooth light embeddings, and separates lamp-dependent `direct` shadow from lamp-independent `ambient` occlusion.
- Delivered a 2.39 MB ONNX model running in < 0.7 s on CPU and an offline browser comparator.

### UmbrAI 2.1 ($22.83)
- Curated 1,583 clean CC BY 4.0 Objaverse food meshes (strictly deduplicated by 3D surface fingerprints and split by author).
- Upgraded the architecture to **256 px internal resolution** (`ScaleGuide` dual tied-dilation convolutions), **32 differentiable 3D ellipsoids** (`Volumes`) projected analytically onto the floor, a **monotonically nested `ContactDecoder`** (`ambient >= near >= tight` + optional `skin` mask), and **1D Sliced Wasserstein optimal transport loss** to penalize displaced shadow mass.
- Result: **+15.5 to +18.1 points** soft visible overlap on 128 unseen food objects over 2.0 (winning on 124/128 products).

### UmbrAI 2.2 ($26.10)
- Scaled the 3D asset bank to **41,776 curated meshes** (25,707 primary Objaverse CC BY 4.0 / CC0 + 7,877 reserve + 8,192 new procedural stress shapes across 8 families), grouped transitively by author and 4-view silhouette similarity to prevent train/test leakage.
- Added **3-crop weighted inference (24% / 44% / 64%)** and **seamless out-of-frame continuation**, dropping hard canvas-edge seam cuts across 1,296 padded canvases from **369 to 0**.
- Discovered that merging **65%** of the image encoder trained on 18,531 filtered Objaverse meshes into the core-sources continuation gave the strongest generalist (**Precision 2.2**, 1.27M params, **2.72 MB ONNX**), while a full encoder transfer at 128 px produced **Compact 2.2** (343K params, **0.75 MB ONNX**, faster and preferred on 15/20 fruit series).
- Locked model selection *before* opening the 1,238-object held-out confirmation set: **Precision 2.2 won on 949/1,238 unseen objects (+1.65 pts, 95% CI [1.49, 1.81])**, and **+1.38 pts** on independent Blender Cycles scenes.

**Total compute across all three 2.x campaigns: $68.56.**

---

## 7. What Still Breaks — And What Comes Next

UmbrAI 2.2 is fast, tiny, and works well on most studio packshots, but it still has clear limits:

- **Sharpness, fine detail & light-angle artifacts:** Certain light angles (especially low or raking directions) can still produce visible artifacts, and cast shadows can look softer or less detailed than a true raytraced render — partly because the internal grids stay at 256×256 (Precision) and 128×128 (Compact).
- **Thin openings & legs:** On spindle chairs and slatted shelves under hard raking light, the model still frequently bridges narrow gaps between legs.
- **Fundamental single-view ambiguity:** We constructed twin 3D shelves whose visible pixels match across three camera angles while their hidden rear panels cast genuinely different shadows — a reminder that some errors are physical ambiguity, not just model capacity.
- **Real-photo ground truth:** Real-product evaluations (Amazon Berkeley Objects and Fruits-360) relied on mesh-aligned simulated ground truth.

**What I would build next:** Shoot a small, fixed-camera benchmark of *real* paired photographs (empty table vs. product on table, fixed exposure, known light positions) covering fruits, white packaging, thin legs, and open structures — combining measured floor transmission with blind human preference testing.
