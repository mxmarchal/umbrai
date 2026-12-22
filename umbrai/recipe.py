"""Portable lighting recipe format shared between the Python CLI and web Studio."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import ZipFile

from .core.studio22 import Light

LIMIT = 65536
RANGES = {
    "azimuth": (0, 359, 1),
    "elevation": (5, 90, 1),
    "softness": (0, 100, 100),
    "power": (0, 100, 100),
    "key": (0, 100, 100),
    "near": (0, 100, 100),
    "tight": (0, 100, 100),
    "inner": (0, 65, 100),
    "tint": (0, 100, 100),
    "camera": (1, 90, 1),
    "lens": (0, 70, 100),
    "height": (1, 100, 100),
    "inverse_height": (0, 75, 100),
    "contrast": (50, 350, 100),
}
STYLES = {
    "studio": (136, 61, 0.21, 0.90, 0.46, 0.72, 0.65, 0.12),
    "close": (124, 78, 0.07, 1, 0.06, 0.86, 0.72, 0),
    "side": (164, 27, 0.14, 0.95, 0.70, 0.44, 0.60, 0.12),
    "linear": (39, 52, 0.38, 1, 0.46, 0.72, 0.65, 0.12),
}
MARGINS = (0, 0.15, 0.3, 0.5, 0.75, 1)
FRAMINGS = ("mix", "anchored", "cascade", "standard", "wide31")
RECIPE_NAMES = ("recipe.json", "reglages.json")


def read_recipe(path):
    """Read a JSON recipe directly or from a Studio export ZIP archive."""
    f = Path(path)
    if f.suffix.lower() == ".zip":
        with ZipFile(f) as z:
            matches = [e for e in z.infolist() if e.filename in RECIPE_NAMES]
            if (
                len(matches) != 1
                or matches[0].file_size > LIMIT
                or matches[0].flag_bits & 1
            ):
                raise ValueError(
                    "ZIP archive must contain a single readable recipe.json"
                )
            with z.open(matches[0]) as stream:
                raw = stream.read(LIMIT + 1)
    else:
        with f.open("rb") as stream:
            raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Recipe file exceeds maximum allowed size (64 KiB)")
    return json.loads(raw)


@dataclass(frozen=True)
class Recipe:
    """Angles in degrees, dimensionless relative sizes and strengths in [0, 1]."""

    azimuth: int = 136
    elevation: int = 61
    softness: float = 0.21
    power: float = 0.90
    key: float = 0.46
    near: float = 0.72
    tight: float = 0.65
    inner: float = 0
    tint: float = 0
    camera: int | None = None
    lens: float = 0.24
    height: float | None = None
    inverse_height: float = 0.12
    contrast: float = 2.7
    style: str = "studio"
    framing: str = "mix"
    padding: float = 0.0
    relay: bool = True
    preserve: bool = True

    def __post_init__(self):
        for key, (lo, hi, rate) in RANGES.items():
            val = getattr(self, key)
            if key in ("height", "camera") and val is None:
                continue
            if (
                type(val) not in (int, float)
                or not lo / rate <= val <= hi / rate
                or not math.isclose(
                    val * rate, round(val * rate), rel_tol=0, abs_tol=1.0e-7
                )
            ):
                raise ValueError(f"Invalid setting value for '{key}': {val}")
        if (
            self.style not in (*STYLES, "cast", "contact")
            or self.framing not in FRAMINGS
            or type(self.padding) not in (int, float)
            or self.padding not in MARGINS
            or not isinstance(self.relay, bool)
            or not isinstance(self.preserve, bool)
        ):
            raise ValueError("Invalid style, framing, padding, or continuation flag")

    @classmethod
    def preset(cls, name):
        if name not in STYLES:
            raise ValueError(f"Unknown lighting preset: '{name}'")
        azimuth, elevation, softness, power, key, near, tight, inverse = STYLES[name]
        return cls(
            azimuth,
            elevation,
            softness,
            power,
            key,
            near,
            tight,
            style=name,
            inverse_height=inverse,
        )

    def browser(self):
        obj = asdict(self)
        obj["inverseHeight"] = obj.pop("inverse_height")
        return obj

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict) or raw.get("version") != "2.2":
            raise ValueError("Expected an UmbrAI 2.2 recipe export")
        settings = raw.get("settings")
        model = raw.get("model")
        clean = raw.get("removeShadow", False)
        if (
            not isinstance(settings, dict)
            or not isinstance(model, dict)
            or not isinstance(clean, bool)
            or not isinstance(model.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", model["sha256"])
        ):
            raise ValueError("Invalid model or settings block in recipe")
        names = cls().browser().keys()
        if not names <= settings.keys():
            raise ValueError("Incomplete settings block in recipe")
        args = {k: settings[k] for k in names}
        args["inverse_height"] = args.pop("inverseHeight")
        return cls(**args), model["sha256"], clean

    def light(self):
        return Light(
            azimuth=self.azimuth,
            elevation=self.elevation,
            softness=self.softness,
            inverse_height=self.inverse_height,
            camera=self.camera,
            inverse_distance=self.lens,
            height=self.height,
            contrast=self.contrast,
        )

    def viewport(self):
        return {
            "padding": self.padding,
            "relay": self.relay,
            "preserve": self.preserve,
            "framing": self.framing,
        }

    def layers(self):
        weights = None if self.style == "linear" else (self.key, self.near, self.tight)
        return {"style": self.style, "strength": self.power, "weights": weights}
