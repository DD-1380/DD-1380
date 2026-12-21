"""Checkbox reader that measures the ink inside the printed box.

The crop is a light field around a darker frame. The frame is the outer
band of the crop. The reading is how far the interior sits from the paper
toward that frame. An empty box stays near the paper. The stage applies the
manifest threshold.
"""

from __future__ import annotations

import numpy as np

from dd1380.readers.checkbox import FunctionClassifier, InputSpec, ModelManifest


def luminosity_manifest() -> ModelManifest:
    """Manifest for the interior-ink checkbox reader.

    The crop is 64 by 64 grayscale in byte range, the same shape the checkbox
    stage already builds. A pixel counts as ink once it has crossed 0.65 of the
    way from the paper to the frame. The score is that ink's share of the
    interior. The box is marked at 0.4.
    """

    return ModelManifest(
        id="luminosity",
        version="1",
        input=InputSpec(channels=1, width=64, height=64, scaling="byte"),
        context_margin=0.15,
        calibration_scale=1.0,
        calibration_bias=0.0,
        min_coverage=0.01,
        uncertainty_low=0.4,
        uncertainty_high=0.4,
        decision_threshold=0.4,
        min_sharpness=0.0,
        max_glare=1.0,
        min_contrast=0.0,
    )


def load_luminosity_classifier() -> FunctionClassifier:
    return FunctionClassifier(luminosity_manifest(), _score_batch)


def _score_batch(batch: np.ndarray) -> np.ndarray:
    images = np.asarray(batch, dtype=np.float32)
    if images.ndim == 3:
        images = images[..., None]
    return np.array([_interior_share(image[..., 0]) for image in images], dtype=np.float64)


def _interior_share(
    gray: np.ndarray,
    margin_div: int = 5,
    paper_pct: float = 90.0,
    frame_pct: float = 20.0,
    ink_cut: float | None = 0.65,
) -> float:
    height, width = gray.shape
    if height < 5 or width < 5 or margin_div < 3:
        return 0.0
    paper = float(np.percentile(gray, paper_pct))
    if paper <= 1.0:
        return 0.0
    margin_y = max(1, height // margin_div)
    margin_x = max(1, width // margin_div)
    frame = np.concatenate(
        (
            gray[:margin_y, :].ravel(),
            gray[-margin_y:, :].ravel(),
            gray[:, :margin_x].ravel(),
            gray[:, -margin_x:].ravel(),
        )
    )
    interior = gray[margin_y : height - margin_y, margin_x : width - margin_x]
    if interior.size == 0:
        return 0.0
    frame_level = float(np.percentile(frame, frame_pct))
    span = paper - frame_level
    if span < 0.05 * paper:
        return 0.0
    if ink_cut is None:
        share = (paper - float(interior.mean())) / span
    else:
        share = float(np.mean(interior < paper - ink_cut * span))
    return float(np.clip(share, 0.0, 1.0))
