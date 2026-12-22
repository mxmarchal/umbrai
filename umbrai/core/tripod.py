"""Estimate one elevation for an explicitly selected set of independent products.

This optional feature only uses NumPy and the same portable ONNX weights.
Keep one distance estimate per object. Never pool unrelated images by default.
"""

from __future__ import annotations

from hashlib import sha256
import numpy as np

from .portable import plan


def observe(model, product):
    """One 52% crop, irrespective of the requested light or output frame."""
    if "camera_prior" not in model.info:
        raise ValueError("This model does not expose a camera elevation distribution.")
    control = np.array([1, 0, 0.2, 0, -1, -1, -1, -1], dtype="f4")
    win = plan(product.alpha, control, "fixed")[0]
    rgba = win.model_image(product.photo, product.alpha, model.side, "lanczos")
    np.maximum(rgba[:, :, :3], 255 - rgba[:, :, 3:], out=rgba[:, :, :3])
    data = model.predict(rgba, control)
    return (
        sha256(rgba.tobytes()).digest(),
        data["posterior"],
        float(data["estimate"][2]),
    )


def consensus(observations, prior):
    """Compute a robust product of prior-corrected camera probabilities."""
    observations = list(observations)
    if not 2 <= len(observations) <= 8:
        raise ValueError("Provide between two and eight products in total.")
    fingerprints, probabilities, lenses = zip(*observations, strict=True)
    if len(set(fingerprints)) < len(fingerprints):
        raise ValueError("Duplicate photos detected; provide distinct products.")
    p = np.asarray(probabilities, dtype=float)
    prior = np.asarray(prior, dtype=float)
    if (
        prior.shape != (9,)
        or not np.all(prior > 0)
        or not np.isclose(prior.sum(), 1)
        or p.shape != (len(observations), 9)
        or np.any(p < 0)
        or not np.allclose(p.sum(axis=1), 1, atol=1e-5)
        or not np.all(np.isfinite(lenses))
        or min(lenses) < 0
        or max(lenses) > 0.651
    ):
        raise ValueError("Invalid camera elevation distributions.")
    axes = np.arange(5, 90, 10)
    r = np.deg2rad(axes)

    def angle(v):
        return np.rad2deg(np.arctan2(v @ np.sin(r), v @ np.cos(r)))

    ratios = 0.88 * p / prior + 0.12
    score = np.log(ratios).sum(axis=0)
    weight = np.exp(score - score.max())
    joint = float(angle(weight / weight.sum()))
    weighted = weight * prior
    evidence = float(score.max() + np.log(weighted.sum()))
    reject = 0.12 * ((weighted / weighted.sum()) / ratios).sum(axis=1)
    limit = 0.12
    use = (evidence > 0) & (reject < limit)
    individual = angle(p)
    variance = (p * (axes - individual[:, None]) ** 2).sum(axis=1)
    scatter = float(np.mean((individual - joint) ** 2 / (variance + 25)))
    return dict(
        count=len(observations),
        camera=joint,
        individual=individual.tolist(),
        inverse_distances=list(lenses),
        scatter=scatter,
        log_evidence=evidence,
        threshold=limit,
        outlier_scores=reject.tolist(),
        compatible=use.tolist(),
        applied=bool(use[0]),
    )
