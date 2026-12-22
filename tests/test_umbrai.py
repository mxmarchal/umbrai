"""End-to-end tests for the UmbrAI 2.2 CPU inference package and CLI."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from umbrai import Recipe, Studio
from umbrai.cli import main as cli_main

ROOT = Path(__file__).resolve().parent.parent
MANGO = ROOT / "studio/samples/mango.png"
PEAR = ROOT / "studio/samples/pear.png"


@pytest.fixture(scope="module")
def studio():
    return Studio(threads=2)


def test_recipe_presets_and_validation():
    r = Recipe.preset("side")
    assert r.style == "side"
    assert r.azimuth == 164
    assert r.elevation == 27
    with pytest.raises(ValueError):
        Recipe(elevation=2)
    with pytest.raises(ValueError):
        Recipe(padding=0.42)


def test_studio_inference_primary_and_compact(studio):
    product = studio.open(PEAR)
    recipe = Recipe.preset("studio")
    for model in ("primary", "compact"):
        out = studio.render(product, recipe, model=model)
        assert out.shadow.mode == "RGBA"
        assert out.combined.size == product.rgba.size
        alpha = np.asarray(out.shadow.getchannel("A"))
        assert alpha.max() > 40
        assert alpha.min() == 0


def test_only_shadow_matches_full_compose(studio):
    product = studio.open(PEAR)
    recipe = replace(Recipe.preset("side"), padding=0.3)
    full = studio.render(product, recipe, model="compact", only_shadow=False)
    fast = studio.render(product, recipe, model="compact", only_shadow=True)
    assert full.shadow.size == fast.shadow.size
    a = np.asarray(full.shadow, dtype=np.int16)
    b = np.asarray(fast.shadow, dtype=np.int16)
    assert np.abs(a - b).max() <= 1


def test_series_caches_photo_encoder(studio):
    product = studio.open(PEAR)
    session = studio.series(product, model="compact")
    r1 = Recipe(azimuth=60, elevation=45, softness=0.2)
    r2 = Recipe(azimuth=180, elevation=45, softness=0.2)
    out1 = session.render(r1, only_shadow=True)
    out2 = session.render(r2, only_shadow=True)
    assert out1.metadata["series"]["photo_calls"] > 0
    assert out2.metadata["series"]["photo_calls"] == 0
    assert out2.metadata["series"]["lamp_calls"] > 0


def test_cli_end_to_end_and_recipe_replay(tmp_path):
    out_dir = tmp_path / "mango_out"
    cli_main([str(MANGO), "-o", str(out_dir), "--model", "compact", "--preset", "side", "--white"])
    for fname in ("shadow.png", "product.png", "combined.png", "white.png", "recipe.json", "settings.json"):
        assert (out_dir / fname).is_file()
    recipe_data = json.loads((out_dir / "recipe.json").read_text(encoding="utf-8"))
    assert recipe_data["version"] == "2.2"

    replay_dir = tmp_path / "replay_out"
    cli_main([str(MANGO), "-o", str(replay_dir), "--recipe", str(out_dir / "recipe.json"), "--only-shadow"])
    assert (replay_dir / "shadow.png").is_file()
    assert not (replay_dir / "white.png").exists()
