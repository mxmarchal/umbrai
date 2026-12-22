"""UmbrAI 2.2 — Controllable product shadow generation on transparent RGBA layers.

Runs locally on CPU via ONNX Runtime with no PyTorch, GPU, or network dependency.
"""

from .core.layer_model import FORMAT, MAPS, LayerModel
from .recipe import FRAMINGS, MARGINS, STYLES, Recipe, read_recipe
from .series import Series
from .studio import DEFAULT_WEIGHTS_DIR, MODELS, Studio

__version__ = "2.2.0"
__all__ = [
    "DEFAULT_WEIGHTS_DIR",
    "FORMAT",
    "FRAMINGS",
    "MAPS",
    "MARGINS",
    "MODELS",
    "STYLES",
    "LayerModel",
    "Recipe",
    "Series",
    "Studio",
    "__version__",
    "read_recipe",
]
