"""Semi-structured text fields, split out before either reader sees them.

A text region is an id, a label, and a rectangle. The interpreter turns each
region into one field crop. A reader accepts that list and returns one guess
per field, in the same order. It does not see the page, the raw photo, or any
region it was not given. TrOCR and the LLM are separate packages that both
implement this shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, Sequence

import numpy as np
from pydantic import Field, model_validator

from dd1380.contract.geometry import StrictModel
from dd1380.contract.params import TEXT_MANIFEST_FIELDS


class TextManifest(StrictModel):
    id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    family: Literal["trocr", "llm"]
    reports_confidence: bool
    inset: float = Field(default=0.0, ge=0, lt=0.5)
    min_coverage: float = Field(default=0.85, ge=0, le=1)
    uncertainty_low: float = Field(default=0.35, ge=0, le=1)
    uncertainty_high: float = Field(default=0.65, ge=0, le=1)
    min_sharpness: float = Field(default=20.0, ge=0)
    max_glare: float = Field(default=0.15, ge=0, le=1)
    min_contrast: float = Field(default=12.0, ge=0)

    @model_validator(mode="after")
    def _band(self) -> TextManifest:
        if self.uncertainty_low > self.uncertainty_high:
            raise ValueError("uncertainty_low cannot exceed uncertainty_high")
        return self


@dataclass(frozen=True)
class TextField:
    """One split of the page: the region's id and label, and its crop."""

    id: str
    label: str
    image: np.ndarray


@dataclass(frozen=True)
class TextGuess:
    text: str
    score: float | None


class TextReader(Protocol):
    manifest: TextManifest

    def read_fields(self, fields: Sequence[TextField]) -> list[TextGuess]:
        """Read each field. The result has one guess per field, in the same order."""


def manifest_with_overrides(manifest: TextManifest, overrides: dict) -> tuple[TextManifest, list[str]]:
    picked = {
        key.removeprefix("text."): value
        for key, value in overrides.items()
        if key.startswith("text.") and key.removeprefix("text.") in TEXT_MANIFEST_FIELDS
    }
    updated = manifest.model_copy(update=picked) if picked else manifest
    return updated, sorted(f"text.{key}" for key in picked)
