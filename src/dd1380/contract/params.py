"""Parameter homes.

Alignment thresholds live on the side, classifier thresholds on the model
package, diagram thresholds on the diagram. Method constants live on the
stage that implements them. A job may replace any of the names below; the
stage echoes the values it actually used.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dd1380.contract.definition import AlignmentThresholds, DiagramThresholds, Side
from dd1380.contract.results import Violation


class StrictParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScanParams(StrictParams):
    time_budget_s: float = Field(default=5.0, gt=0)
    outline_long_side: int = Field(default=500, ge=64, le=4000)
    approx_ratio: float = Field(default=0.02, gt=0, lt=0.2)
    canny_low: int = Field(default=50, ge=0, le=255)
    canny_high: int = Field(default=150, ge=0, le=255)
    min_area_fraction: float = Field(default=0.05, gt=0, lt=1)
    min_fit: float = Field(default=0.72, gt=0, le=1)
    under_level: int = Field(default=12, ge=0, le=255)
    over_level: int = Field(default=245, ge=0, le=255)
    glare_value: int = Field(default=245, ge=0, le=255)
    glare_saturation: int = Field(default=30, ge=0, le=255)


class OrbParams(StrictParams):
    time_budget_s: float = Field(default=10.0, gt=0)
    nfeatures: int = Field(default=8000, ge=100, le=100000)
    ratio: float = Field(default=0.75, gt=0, lt=1)
    ransac: float = Field(default=0.005, gt=0, lt=0.2)
    work_long_side: int = Field(default=900, ge=64, le=4000)
    min_matches: int = Field(default=8, ge=4)
    min_reference_keypoints: int = Field(default=80, ge=8)


class DiagramMethodParams(StrictParams):
    time_budget_s: float = Field(default=10.0, gt=0)
    blank_threshold: int = Field(default=127, ge=0, le=255)
    outline_widths: float = Field(default=1.5, ge=0, le=10)
    close_widths: float = Field(default=0.5, ge=0, le=10)
    open_widths: float = Field(default=0.5, ge=0, le=10)
    merge_widths: float = Field(default=1.5, ge=0, le=10)
    score_gain: float = Field(default=4.0, gt=0, le=20)
    blur_size: int = Field(default=3, ge=1, le=15)
    glare_value: int = Field(default=245, ge=0, le=255)
    glare_saturation: int = Field(default=30, ge=0, le=255)

    @model_validator(mode="after")
    def _blur_odd(self) -> DiagramMethodParams:
        if self.blur_size % 2 == 0:
            raise ValueError("blur_size must be odd.")
        return self


class CheckboxParams(StrictParams):
    """Stage budget and the measurement definition of glare. Thresholds live on the model package."""

    time_budget_s: float = Field(default=10.0, gt=0)
    glare_value: int = Field(default=245, ge=0, le=255)
    glare_saturation: int = Field(default=30, ge=0, le=255)


class TextParams(StrictParams):
    time_budget_s: float = Field(default=30.0, gt=0)
    glare_value: int = Field(default=245, ge=0, le=255)
    glare_saturation: int = Field(default=30, ge=0, le=255)


class JobParams(StrictParams):
    wait_budget_s: float = Field(default=30.0, gt=0)


ALIGN_FIELDS = tuple(AlignmentThresholds.model_fields)
DIAGRAM_FIELDS = tuple(DiagramThresholds.model_fields)
SCAN_FIELDS = tuple(ScanParams.model_fields)
ORB_FIELDS = tuple(OrbParams.model_fields)
DIAGRAM_METHOD_FIELDS = tuple(DiagramMethodParams.model_fields)
CHECKBOX_PARAM_FIELDS = tuple(CheckboxParams.model_fields)
TEXT_PARAM_FIELDS = tuple(TextParams.model_fields)

# Classifier fields a job may replace. The input spec stays with the package.
CHECKBOX_MANIFEST_FIELDS = (
    "context_margin",
    "min_coverage",
    "uncertainty_low",
    "uncertainty_high",
    "decision_threshold",
    "min_sharpness",
    "max_glare",
    "min_contrast",
)

# Reader fields a job may replace. The family and whether it reports confidence stay with the package.
TEXT_MANIFEST_FIELDS = (
    "inset",
    "min_coverage",
    "uncertainty_low",
    "uncertainty_high",
    "min_sharpness",
    "max_glare",
    "min_contrast",
)


def checkbox_manifest_picks(overrides: dict[str, Any]) -> dict[str, Any]:
    """The overrides that replace classifier manifest fields, keyed by manifest field."""

    return {
        key.removeprefix("checkbox."): value
        for key, value in overrides.items()
        if key.startswith("checkbox.") and key.removeprefix("checkbox.") in CHECKBOX_MANIFEST_FIELDS
    }


def known_override(name: str, sides: set[str], diagrams: set[str]) -> bool:
    if name in {f"scan.{field}" for field in SCAN_FIELDS}:
        return True
    if name in {f"method.orb.{field}" for field in ORB_FIELDS}:
        return True
    if name in {f"method.diagram.{field}" for field in DIAGRAM_METHOD_FIELDS}:
        return True
    if name in {f"checkbox.{field}" for field in CHECKBOX_PARAM_FIELDS}:
        return True
    if name in {f"checkbox.{field}" for field in CHECKBOX_MANIFEST_FIELDS}:
        return True
    if name in {f"text.{field}" for field in TEXT_PARAM_FIELDS}:
        return True
    if name in {f"text.{field}" for field in TEXT_MANIFEST_FIELDS}:
        return True
    if name == "job.wait_budget_s":
        return True
    head, _, rest = name.partition(".")
    if head == "alignment":
        side, dot, field = rest.partition(".")
        if dot == "" and rest in ALIGN_FIELDS:
            return True
        return side in sides and field in ALIGN_FIELDS
    if head == "diagram":
        side_name, first, remainder = rest.partition(".")
        region, second, field = remainder.partition(".")
        return bool(first and second) and f"{side_name}/{region}" in diagrams and field in DIAGRAM_FIELDS
    return False


def check_overrides(overrides: dict[str, Any], sides: set[str], diagrams: set[str]) -> list[Violation]:
    problems: list[Violation] = []
    for name, value in overrides.items():
        if not known_override(name, sides, diagrams):
            problems.append(Violation(code="unknown_override", path=name, message=f"No parameter is named {name}."))
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            problems.append(Violation(code="override_type", path=name, message="Override values are numbers or declared enum strings."))
    return problems


def scan_params(overrides: dict[str, Any]) -> tuple[ScanParams, list[str]]:
    picked = {key.removeprefix("scan."): value for key, value in overrides.items() if key.startswith("scan.")}
    return ScanParams.model_validate(picked) if picked else ScanParams(), sorted(f"scan.{key}" for key in picked)


def orb_params(overrides: dict[str, Any]) -> tuple[OrbParams, list[str]]:
    picked = {key.removeprefix("method.orb."): value for key, value in overrides.items() if key.startswith("method.orb.")}
    params = OrbParams.model_validate(picked) if picked else OrbParams()
    return params, sorted(f"method.orb.{key}" for key in picked)


def diagram_method_params(overrides: dict[str, Any]) -> tuple[DiagramMethodParams, list[str]]:
    prefix = "method.diagram."
    picked = {key.removeprefix(prefix): value for key, value in overrides.items() if key.startswith(prefix)}
    params = DiagramMethodParams.model_validate(picked) if picked else DiagramMethodParams()
    return params, sorted(prefix + key for key in picked)


def checkbox_params(overrides: dict[str, Any]) -> tuple[CheckboxParams, list[str]]:
    picked = {
        key.removeprefix("checkbox."): value
        for key, value in overrides.items()
        if key.startswith("checkbox.") and key.removeprefix("checkbox.") in CHECKBOX_PARAM_FIELDS
    }
    params = CheckboxParams.model_validate(picked) if picked else CheckboxParams()
    return params, sorted(f"checkbox.{key}" for key in picked)


def text_params(overrides: dict[str, Any]) -> tuple[TextParams, list[str]]:
    picked = {
        key.removeprefix("text."): value
        for key, value in overrides.items()
        if key.startswith("text.") and key.removeprefix("text.") in TEXT_PARAM_FIELDS
    }
    params = TextParams.model_validate(picked) if picked else TextParams()
    return params, sorted(f"text.{key}" for key in picked)


def job_params(overrides: dict[str, Any]) -> JobParams:
    if "job.wait_budget_s" in overrides:
        return JobParams(wait_budget_s=float(overrides["job.wait_budget_s"]))
    return JobParams()


def effective_alignment(side_name: str, side: Side, overrides: dict[str, Any]) -> tuple[AlignmentThresholds, list[str]]:
    data = side.alignment.model_dump()
    applied: list[str] = []
    for field in ALIGN_FIELDS:
        generic = f"alignment.{field}"
        specific = f"alignment.{side_name}.{field}"
        if generic in overrides:
            data[field] = overrides[generic]
            applied.append(generic)
        if specific in overrides:
            data[field] = overrides[specific]
            applied.append(specific)
    return AlignmentThresholds.model_validate(data), applied


def effective_diagram(
    side_name: str,
    region_id: str,
    thresholds: DiagramThresholds,
    overrides: dict[str, Any],
) -> tuple[DiagramThresholds, list[str]]:
    data = thresholds.model_dump()
    applied: list[str] = []
    prefix = f"diagram.{side_name}.{region_id}."
    for field in DIAGRAM_FIELDS:
        name = prefix + field
        if name in overrides:
            data[field] = overrides[name]
            applied.append(name)
    return DiagramThresholds.model_validate(data), applied


def echo(params: BaseModel, applied: list[str]) -> dict[str, Any]:
    payload = params.model_dump(mode="json")
    payload["override_names"] = list(applied)
    return payload
