"""Training losses for UmbrAI 2.2 (Sliced Wasserstein 1D transport + volumetric & contact)."""

from .transport import distance as sliced_wasserstein_loss

__all__ = ["sliced_wasserstein_loss"]
