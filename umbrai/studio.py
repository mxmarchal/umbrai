"""High-level UmbrAI 2.2 CPU inference API."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .core.layer_model import LayerModel
from .core.matte import KeyMask
from .core.studio22 import predict, prepare
from .core.transparent22 import shadow_only
from .recipe import Recipe, read_recipe
from .series import Pair, Series

DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
DEFAULT = Recipe()
MODELS = ("primary", "compact")
FILES = {
    "primary": "shadow.onnx",
    "compact": "compact.onnx",
    "keyer": "key.onnx",
    "cleaner": "clean.onnx",
}


def _resolve_weights_dir(weights_dir=None) -> Path:
    if weights_dir is not None:
        return Path(weights_dir)
    env = os.environ.get("UMBRAI_WEIGHTS_DIR")
    if env:
        return Path(env)
    return DEFAULT_WEIGHTS_DIR


def _is_cleaned(source: str) -> bool:
    return source == "network-clean" or source.startswith("network-clean-")


def _json_write(path: Path, data) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_manifest(root: Path) -> dict:
    manifest_path = root / "weights.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing weights manifest at {manifest_path}. "
            "Pass weights_dir=... or set UMBRAI_WEIGHTS_DIR."
        )
    data = json.loads(manifest_path.read_bytes())
    if data.get("format") != "umbrai.package.2.2":
        raise ValueError("Unsupported weights.json format")
    for role, filename in FILES.items():
        value = data[role]
        if (
            value.get("filename") != filename
            or not re.fullmatch("[0-9a-f]{64}", value["sha256"])
            or (role in MODELS and value["info"]["sha256"] != value["sha256"])
        ):
            raise ValueError(f"Inconsistent model entry '{role}' in weights.json")
    if data["primary"]["sha256"] == data["compact"]["sha256"]:
        raise ValueError("Primary and compact models must be distinct")
    return data


def mask_pixels(image: Image.Image) -> Image.Image:
    """Convert an arbitrary mask image to white-on-black grayscale (EXIF-aware)."""
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode == "L":
        return oriented.copy()
    rgba = np.asarray(oriented.convert("RGBA"), dtype=np.float64)
    values = rgba[..., :3] @ np.array([0.299, 0.587, 0.114])
    return Image.fromarray(
        np.rint(values * rgba[..., 3] / 255).clip(0, 255).astype("u1")
    )


class Studio:
    """Keep ONNX sessions loaded in memory across requests.

    A prepared cutout can be rendered under many lighting recipes, or wrapped
    in ``studio.series(product)`` to cache image-encoder features across lights.
    """

    def __init__(self, weights_dir=None, *, threads: int = 2):
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be a positive integer")
        self.root = _resolve_weights_dir(weights_dir)
        self.threads = threads
        self.assets = load_manifest(self.root)
        self.engines = {}

    def _load(self, name: str):
        if name not in FILES:
            raise ValueError(f"Unknown model role: '{name}'")
        if name not in self.engines:
            src = self.root / FILES[name]
            sha = self.assets[name]["sha256"]
            if name in MODELS:
                model = LayerModel(src, digest=sha, threads=self.threads)
            else:
                model = KeyMask(
                    src, sha256=sha, threads=1 if name == "cleaner" else self.threads
                )
            self.engines[name] = model
        return self.engines[name]

    def recipe(self, file):
        settings, wanted, clean = Recipe.parse(read_recipe(file))
        for model in MODELS:
            if self.assets[model]["sha256"] == wanted:
                return settings, model, clean
        raise ValueError("This recipe targets a different model checksum")

    def prepare(self, image: Image.Image, *, mask=None, clean: bool = False):
        """Convert a Pillow image into a reusable Product cutout."""
        key = None
        if mask is not None:
            mask = mask_pixels(mask)
        else:
            has_alpha = "A" in image.getbands() or "transparency" in image.info
            if (
                not has_alpha
                or image.convert("RGBA").getchannel("A").getextrema()[0] == 255
            ):
                key = self._load("cleaner" if clean else "keyer")
        return prepare(
            image, key, mask=mask, keep_core="pyramid_colour" if clean else True
        )

    def open(self, file, *, mask=None, clean: bool = False):
        """Load an image file (and optional white-on-black mask) from disk."""
        with Image.open(file) as img:
            if mask is None:
                return self.prepare(img, clean=clean)
            with Image.open(mask) as m:
                return self.prepare(img, mask=m, clean=clean)

    def predict(self, product, recipe: Recipe = DEFAULT, *, model: str = "primary"):
        """Return floating-point shadow fields before compositing."""
        if model not in MODELS:
            raise ValueError(f"Invalid model choice: '{model}' (expected {MODELS})")
        return predict(self._load(model), product, recipe.light(), **recipe.viewport())

    def render(
        self,
        product,
        recipe: Recipe = DEFAULT,
        *,
        model: str = "primary",
        only_shadow: bool = False,
    ):
        """Render straight-RGBA shadow (and by default product + combined layers)."""
        if model not in MODELS:
            raise ValueError(f"Invalid model choice: '{model}' (expected {MODELS})")
        return self._render(self._load(model), product, recipe, model, only_shadow)

    def series(self, product, *, model: str = "primary") -> Series:
        """Create a cached relighting session for fast light sweeps on one photo."""
        if model not in MODELS:
            raise ValueError(f"Invalid model choice: '{model}' (expected {MODELS})")
        key = "series_" + model
        if key not in self.engines:
            self.engines[key] = Pair(self.root, model, self.assets, self.threads)
        return Series(self, product, model, self.engines[key])

    def _render(self, engine, product, recipe, model, only_shadow):
        if only_shadow and not recipe.tint:
            out = shadow_only(
                engine,
                product,
                recipe.light(),
                **recipe.viewport(),
                **recipe.layers(),
            )
        else:
            pred = predict(engine, product, recipe.light(), **recipe.viewport())
            out = pred.compose(
                **recipe.layers(),
                inner=0 if only_shadow else recipe.inner,
                tint=recipe.tint,
            )
        meta = out.metadata
        meta["active_model"] = model
        meta["recipe"] = recipe.browser()
        if product.source.startswith("network"):
            key = "cleaner" if _is_cleaned(product.source) else "keyer"
            meta["mask_sha256"] = self.assets[key]["sha256"]
        return out

    def write(
        self,
        result,
        folder,
        *,
        only_shadow: bool = False,
        details: bool = False,
        white: bool = False,
        credit=None,
    ) -> None:
        """Write PNG layers, metadata, and Studio-compatible recipe.json."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        meta = result.metadata
        if only_shadow:
            if details or white:
                raise ValueError("--only-shadow cannot be combined with --white or --details")
            result.shadow.save(folder / "shadow.png", compress_level=2)
            _json_write(folder / "settings.json", meta)
        else:
            result.save(folder, details=details, preview=white)
        model = self.assets[meta["active_model"]]["info"]
        using_clean = _is_cleaned(meta["source"])
        data = {
            "version": "2.2",
            "model": model,
            "settings": meta["recipe"],
            "source": meta["original"],
            "frame": {
                "w": meta["size"][0],
                "h": meta["size"][1],
                "offset": meta["offset"][0],
            },
            "matte": meta["source"],
            "removeShadow": using_clean,
        }
        if credit:
            data["credit"] = credit
        _json_write(folder / "recipe.json", data)
