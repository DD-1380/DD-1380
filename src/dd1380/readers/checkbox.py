"""Swappable checkbox classifier packages.

The stage crops and resizes. The package owns the input spec, the context
margin the model was trained with, the calibration to P(marked), and the
default uncertainty band.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
from pydantic import Field, model_validator

from dd1380.contract.geometry import StrictModel


class InputSpec(StrictModel):
    channels: int = Field(ge=1, le=3)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    scaling: str = Field(pattern=r"^(unit|byte)$")

    @model_validator(mode="after")
    def _channels(self) -> InputSpec:
        if self.channels not in (1, 3):
            raise ValueError("channels must be 1 or 3.")
        return self


class ModelManifest(StrictModel):
    id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    input: InputSpec
    context_margin: float = Field(ge=0)
    calibration_scale: float
    calibration_bias: float
    min_coverage: float = Field(gt=0, le=1)
    uncertainty_low: float = Field(ge=0, le=1)
    uncertainty_high: float = Field(ge=0, le=1)
    decision_threshold: float = Field(default=0.5, ge=0, le=1)
    min_sharpness: float = Field(ge=0)
    max_glare: float = Field(ge=0, le=1)
    min_contrast: float = Field(ge=0)

    @model_validator(mode="after")
    def _band(self) -> ModelManifest:
        if self.uncertainty_low > self.uncertainty_high:
            raise ValueError("uncertainty_low cannot exceed uncertainty_high.")
        return self


def calibrate(raw: float, manifest: ModelManifest) -> float:
    value = manifest.calibration_scale * raw + manifest.calibration_bias
    return float(np.clip(value, 0.0, 1.0))


def with_overrides(manifest: ModelManifest, values: dict[str, object]) -> ModelManifest:
    if not values:
        return manifest
    return manifest.model_validate({**manifest.model_dump(), **values})


class Classifier(Protocol):
    manifest: ModelManifest

    def score_batch(self, batch: np.ndarray) -> np.ndarray:
        """One raw score per crop. The same batch must always yield the same scores."""


class FunctionClassifier:
    def __init__(self, manifest: ModelManifest, score: Callable[[np.ndarray], np.ndarray]) -> None:
        self.manifest = manifest
        self._score = score

    def score_batch(self, batch: np.ndarray) -> np.ndarray:
        scores = np.asarray(self._score(np.asarray(batch)), dtype=np.float64).reshape(-1)
        if scores.shape[0] != len(batch):
            raise RuntimeError("Classifier returned a different number of scores than crops.")
        return scores
