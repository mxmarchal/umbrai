# UmbrAI 2.2 · Web Studio

A zero-backend, zero-bundler browser application that runs UmbrAI 2.2 locally via **ONNX Runtime Web (WebAssembly)**. Images never leave your browser.

## Run Locally

From the repository root:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Then open [http://127.0.0.1:8000/studio/](http://127.0.0.1:8000/studio/).

## Features

- **Drag & drop / paste** any white-background photo or transparent PNG cutout (or upload a custom white-on-black mask).
- **Interactive light dial**: drag to adjust azimuth (0°–359°) and elevation (5°–90°), plus softness, intensity, proximity, and 4 studio presets.
- **Fast relighting**: uses the factored `weights/series/` ONNX graphs so moving the light only re-runs the lightweight lamp decoder (~111–296 ms per update).
- **Split-screen comparison (`C`)**: compare Precision 2.2 vs Compact 2.2 or against the raw product.
- **Layer inspection & export**: inspect all 5 raw output maps (`direct`, `near`, `tight`, `ambient`, `skin`), expand canvas padding with seamless out-of-frame shadow continuation, and export transparent `shadow.png`, `combined.png`, `product.png`, `recipe.json`, or a full `layers.zip` bundle.

## GitHub Pages Deployment

The workflow in [`.github/workflows/pages.yml`](../.github/workflows/pages.yml) automatically packages `studio/` and `weights/` into a static site and deploys it to GitHub Pages on push to `main`. Enable **Settings → Pages → Source: GitHub Actions** once on GitHub.
