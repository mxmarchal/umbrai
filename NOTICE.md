# Third-Party Notices and Attributions

UmbrAI source code is licensed under the [MIT License](LICENSE).
UmbrAI 2.2 trained model weights and bundled sample assets are distributed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) to preserve upstream dataset attributions while permitting unrestricted personal and commercial reuse.

---

## 1. Training Data Sources

All 3D training meshes were strictly filtered to exclude Non-Commercial (`NC`), ShareAlike (`SA`), and unspecified licenses. No third-party commercial shadow-service images (such as PhotoRoom) were used in training, validation, testing, or release assets.

### Objaverse
- **Creators:** Matt Deitke, Dustin Schwenk, Jordi Salvador, Luca Weihs, Oscar Michel, Eli VanderBilt, Ludwig Schmidt, Kiana Ehsani, Aniruddha Kembhavi, and Ali Farhadi (Allen Institute for AI and collaborators).
- **Dataset:** <https://objaverse.allenai.org/> · [Hugging Face Notice](https://huggingface.co/datasets/allenai/objaverse/blob/main/README.md) · [arXiv:2212.08051](https://arxiv.org/abs/2212.08051)
- **License:** Dataset metadata under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/); individual 3D assets filtered strictly to **CC BY 4.0** and **CC0 1.0** with concordant embedded GLB license metadata.
- **Note:** Cross-checking Objaverse metadata against embedded GLB headers does not constitute an independent legal audit of upstream creator ownership or third-party trademarks.

### Google Scanned Objects
- **Creators:** Google Research.
- **Dataset:** <https://app.gazebosim.org/GoogleResearch/fuel/collections/Scanned%20Objects%20by%20Google%20Research>
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

### UmbrAI Procedural 3D Assets
- **Creators:** Maxence Marchal (UmbrAI).
- **Description:** Parametrically generated food shapes (`procedural_food_v1`, 500 meshes) and geometric stress families (`umbrai_procedural_v2`, 8,192 meshes across 8 families: knots, baskets, branches, chains, lobed bowls, lamps, springs, rosettes).
- **License:** MIT / CC0.

---

## 2. Bundled Studio Sample Images

Sample images live in `studio/samples/` (with per-file metadata in `studio/samples/credits.json`).

### Amazon Berkeley Objects (8 sample photos)
- **Copyright:** © Amazon.com
- **Creators:** Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora (Amazon.com); Jasmine Collins, Jitendra Malik (UC Berkeley).
- **Dataset:** <https://amazon-berkeley-objects.s3.amazonaws.com/README.md>
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ([Full License](https://amazon-berkeley-objects.s3.amazonaws.com/LICENSE-CC-BY-4.0.txt)).
- **Modifications:** Resized, cropped onto a white background, and encoded as lossless WebP (`B071PDYKYB`, `B075X1T4ZS`, `B075ZBW1RR`, `B078JGHZT3`, `B07B7BRXCK`, `B07B7DPKRJ`, `B07QD6V1VT`, `B08G1YWN8L`). This independent project does not imply endorsement by Amazon or UC Berkeley.

### UmbrAI Original Samples (13 images)
- `mango.png`: Original project photograph.
- `bun.png`, `glaze.png`, `loop.png`, `mug.png`, `pear.png`, `petal.png`, `sconce.png`, `shelves.png`, `spindle.png`, `squash.png`, `teapot.png`, `whisk.png`: Original procedural shapes rendered in Blender Cycles 4.5.3 LTS for UmbrAI 2.2.

---

## 3. Evaluation-Only Benchmarks (Not Used in Training or Releases)

These external datasets were used strictly for offline evaluation metrics reported in `docs/campaigns.md`. None of their images were used for training or redistributed in this repository.

- **Controllable Shadow Generation Benchmark (Jasper Research):** Onur Tasar, Clément Chadebec, Benjamin Aubin — [arXiv:2412.11972](https://arxiv.org/abs/2412.11972) · [Hugging Face](https://huggingface.co/datasets/jasperai/controllable-shadow-generation-benchmark) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)). Used solely to evaluate light-direction steering response; excluded from all training and distributed assets.
- **Fruits-360:** Mihai Oltean — used solely for exploratory evaluation on real fruit photographs with simulated ground-truth shadows.

---

## 4. Software Dependencies

- **ONNX Runtime / ONNX Runtime Web** (`1.25.1` in Studio, `>=1.20` in Python): Copyright (c) Microsoft Corporation, [MIT License](https://github.com/microsoft/onnxruntime/blob/main/LICENSE). Full notices included in `studio/THIRD_PARTY_NOTICES.txt`.
- **NumPy**: BSD-3-Clause License.
- **Pillow**: MIT-CMU License.
- **PyTorch** (optional `[train]` extra): BSD-3-Clause License.
