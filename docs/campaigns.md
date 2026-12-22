# Training Campaigns, Methodology & Results (2.0 → 2.2)

UmbrAI 2.0, 2.1, and 2.2 were developed through three time-boxed, budget-capped 12-hour research campaigns on Modal GPUs (primarily NVIDIA A10 and CPU workers). Every major confirmation test was **pre-registered and committed in Git before evaluating on the held-out test set**.

---

## 1. Budget & Compute Summary

| Campaign | Focus | Modal Jobs | Total Compute Spend | Cap |
|---|---|---:|---:|---:|
| **UmbrAI 2.0** | On-the-fly CUDA training from scratch, architecture search (293 runs, 21 archs) | 213 | **$19.63** | $26 |
| **UmbrAI 2.1** | 256 px `ScaleGuide`, 32 ellipsoids, nested contact, Sliced Wasserstein, food curation | 231 | **$22.83** | $33 |
| **UmbrAI 2.2** | 41,776-mesh 3D bank, multi-crop + out-of-frame continuation, encoder weight transfer | 166 | **$26.10** | $33 |
| **Total** | All 2.x campaigns (failed/aborted runs included) | **610** | **$68.56** | — |

---

## 2. The Curated 3D Asset Bank (Zero NC / SA / PhotoRoom)

To prevent train/test data leakage, all Objaverse meshes were deduplicated via file SHA-256, quantized vertex hashes, and 4-view silhouette similarity (64×64 projections, ≥ 96.5% mean overlap), then grouped **transitively by author and visual similarity** before splitting:

| Source | Training | Development | Held-Out Confirmation | Excluded / Reserve |
|---|---:|---:|---:|---:|
| Objaverse (CC BY 4.0 & CC0 only) | 22,287 | 1,340 | 1,238 | 842 excluded + 7,877 reserve |
| UmbrAI Procedural v2 (8 stress families) | 6,144 | 1,024 rosettes | 1,024 knots | 0 |
| Core Historical Stock (Procedural Food + GSO + Objaverse CC0 + 2.1 Food) | ~1,559 | 96 | 128 | — |

Key curation findings:
- **Diversity vs. scale:** In controlled short fine-tuning, adding 2,000 diverse new objects brought **+1.19 pts** on unseen shapes (+2.02 pts from scratch); scaling from 2,000 to 22,287 added another **+0.16 to +0.19 pts**. Over a long 960,000-presentation run, the branch enriched with **18,531 quality-filtered meshes** gained **+2.58 pts** over core sources alone.
- **Mesh fidelity audit:** 10,891 eligible high-poly training meshes were checked against their original GLBs; 2,013 simplifications were refined up to 32,768 faces without touching originals or test sets.

---

## 3. Confirmation Results (UmbrAI 2.2)

Primary metric: **soft visible opacity overlap** (0–100 scale, measuring overlap of visible ground shadow mass; averaged per object first, with 95% confidence intervals via bootstrap resampling over 800 author/geometry clusters).

### Held-Out 3D Confirmation (1,238 Unseen Objects × 6 Views)

| Comparison | Reference (2.1) | UmbrAI 2.2 | Delta | 95% CI | Win Rate |
|---|---:|---:|---:|---|---:|
| Precision 2.2 vs. Transport 2.1 (historical framing, 384 px) | 52.57 | **54.62** | **+2.05** | — | 975 / 1,238 |
| Precision 2.2 vs. Transport 2.1 (same 3-crop framing, 384 px) | 52.97 | **54.62** | **+1.65** | [+1.49, +1.81] | 949 / 1,238 |
| Precision 2.2 vs. Transport 2.1 (same 3-crop framing, 768 px) | 52.89 | **54.54** | **+1.65** | — | 952 / 1,238 |
| Hard-shape subset (382 unseen objects, 384 px) | 46.05 | **47.69** | **+1.65** | — | 293 / 382 |
| Compact 2.2 vs. Compact 2.1 (same 3-crop framing, 384 px) | 51.15 | **52.25** | **+1.10** | — | 878 / 1,238 |

- **Consistency across resolutions:** 933 of 1,238 objects improved at *both* 384 px and 768 px.
- **Worst-view lower tail:** Minimum score across the 6 views improved on 805 of 1,238 objects. Steep top-down camera angles remained the most frequent source of low-overlap views.

### Independent & External Benchmarks

| Benchmark | Setup | Key Result |
|---|---|---|
| **Blender Cycles (Independent Engine)** | 12 newly modeled objects × 9 scenes (108 scenes on white, auto-keying) | **+1.38 pts** [+0.23, +2.56] on direct occlusion vs. 2.1 recropped; +0.54 [−0.50, +1.66] with indirect floor bounce |
| **Amazon Berkeley Objects** | 39 real white-background catalog photos passing mesh-alignment & border filters (simulated GT) | +0.19 pts [−0.26, +0.67] (too small to separate reliably; photo-to-render domain gap dominated model delta on 28/39 items) |
| **Fruits-360** | 80 real fruit photos across 20 series (simulated GT under 3 support hypotheses) | **Compact 2.2 beat Precision 2.2 by +2.27 pts** (winning 15/20 series), motivating shipping both models |
| **Jasper Light-Steering Benchmark** *(eval-only, CC BY-NC 4.0)* | 555 light sweeps × 3 product illuminations (8,325 projections) | **85.9%** top-1 azimuth accuracy across 18 bins (2.81° mean error); **97.4–99.0%** consistency when product lighting flips to opposite side |
| **Out-of-Frame Padding Stress Test** | 1,296 padded canvases | Hard crop-border seam cuts reduced from **369 → 0** |

---

## 4. Visual Comparison Plates (Blender Cycles Ground Truth)

All plates below compare **Transport 2.1 (recropped)**, **Precision 2.2**, and **Blender Cycles** from a single 384 px input photo on white (auto-keyed, zero 3D input).

### Narrow Side Light (33° Camera)
![Narrow side light comparison](images/cycles-direct-side.png)

### Soft Daylight (33° Camera)
![Soft daylight comparison](images/cycles-soft-daylight.png)

### Direct Occlusion at 72° — Why Opening Metrics Matter
![Direct occlusion at 72 degrees showing bridged openings](images/cycles-openings-72deg.png)

*Even when overall overlap is high (87.36 on the shelf), narrow light openings between uprights are still filled in by both models.*

### Hard Shapes (72° Camera)
![Hard shapes comparison](images/cycles-hard-shapes.png)

---

## 5. What Worked vs. What Didn't

### Choices That Held Up
- **Encoder weight transfer (65/35 merge for Precision, 100% for Compact):** Training a long branch on 18,531 filtered Objaverse meshes boosted unseen shapes to 55.69, but regressed on development furniture (−1.02 pts). Merging 65% of the enriched image encoder into the core continuation preserved furniture stability while keeping the generalization gains — ranking #1 in 1,000/1,000 bootstrap group-drop perturbations before opening the test set.
- **Factored relighting graphs (`series/`):** Decoupling image encoding from lamp decoding cut interactive browser relighting latency dramatically without changing outputs.
- **Out-of-frame continuation (`relay`):** Eliminated all 369 detected crop-border seam artifacts on padded canvases while keeping unpadded frames bit-identical.

### Directions Tested and Discarded (173+ Runs in 2.2 Alone)
- **Explicit ray-traced blocker heights (`trace22`), 2-face feature splatting (`splat22`), light-conditioned spatial routing (`route22`), and spectral frequency filters (`spectral22`):** Explored across 17 architecture variants; none beat the simplicity and stability of the `ScaleGuide` + 32-ellipsoid `Volumes` backbone at comparable budget.
- **Strict opening-separation reward:** Recovered +5.79 pts on strict furniture opening separation, but lost −18.84 pts precision (hallucinating holes inside solid shadows) and hurt overall balance.
- **Two-model consensus / disagreement warping:** Disagreement between Precision and Compact did not reliably localize geometric displacements.
