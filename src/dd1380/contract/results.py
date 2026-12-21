"""Result objects. Arrays travel on the objects that own the pixels; JSON fields stay typed."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from dd1380.contract.geometry import LocalOffset, Projective
from dd1380.contract.reasons import Status
from dd1380.contract.version import CONTRACT_VERSION


class ResultModel(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)


class Violation(ResultModel):
    code: str
    path: str
    message: str


class BreakingChange(ResultModel):
    code: Literal["region_removed", "kind_changed"]
    side: str
    region_id: str

    @property
    def token(self) -> str:
        return f"{self.code}:{self.side}:{self.region_id}"


class RegionChange(ResultModel):
    side: str
    region_id: str
    change: Literal["added", "removed", "kind_changed", "modified"]
    old_kind: str | None = None
    new_kind: str | None = None


class DefinitionDiff(ResultModel):
    previous_version: str | None
    regions: list[RegionChange]
    groups_added: list[str]
    groups_removed: list[str]
    groups_modified: list[str]


class PublishResult(ResultModel):
    accepted: bool
    violations: list[Violation]
    content_hash: str | None = None
    diff: DefinitionDiff | None = None
    breaking: list[BreakingChange] = Field(default_factory=list)


class StageReport(ResultModel):
    stage: str
    status: Status
    reasons: list[str]
    quality: dict[str, Any] = Field(default_factory=dict)
    method: str | None = None
    component_versions: dict[str, str] = Field(default_factory=dict)
    effective_params: dict[str, Any] = Field(default_factory=dict)
    duration_s: float
    detail: str | None = None
    contract_version: str = CONTRACT_VERSION


class CaptureQuality(ResultModel):
    sharpness: float
    under_exposure: float
    over_exposure: float
    glare: float
    card_pixels: int | None = None


class CardLocation(ResultModel):
    found: bool
    corners: list[list[float]]
    area_fraction: float
    quadrilateral_fit: float
    aspect: float | None = None
    aspect_error: float | None = None
    other_candidates: int = 0


class Capture(ResultModel):
    pixels: Any
    width: int
    height: int
    content_hash: str
    source_format: str
    orientation: int | None = None
    contract_version: str = CONTRACT_VERSION


class ScanResult(ResultModel):
    contract_version: str = CONTRACT_VERSION
    status: Status
    reasons: list[str]
    capture: Capture | None = None
    location: CardLocation | None = None
    quality: CaptureQuality | None = None
    stage: StageReport


class RegistrationQuality(ResultModel):
    inliers: int
    inlier_ratio: float
    residual: float
    spread: float
    visible: float
    page_short_side_px: float


class SideScore(ResultModel):
    form_id: str
    version: str
    content_hash: str
    side: str
    score: float
    status: Status
    reasons: list[str]
    quality: RegistrationQuality | None = None


class Registration(ResultModel):
    form_id: str
    version: str
    content_hash: str
    side: str
    status: Status
    reasons: list[str]
    scores: list[SideScore]
    margin: float | None
    transform: Projective
    quality: RegistrationQuality
    method: str
    contract_version: str = CONTRACT_VERSION


class RectifiedPage(ResultModel):
    """The only raster interpreters read.

    `pixels` and `mask` share the side's working resolution. `mask` is 255 where
    the pixel was sampled from the capture and 0 where it was not. `transform`
    on `registration` maps that raster back to capture-normalized coordinates.
    """

    pixels: Any
    mask: Any
    registration: Registration
    refinements: dict[str, LocalOffset] = Field(default_factory=dict)
    width: int
    height: int
    contract_version: str = CONTRACT_VERSION


class AlignResult(ResultModel):
    contract_version: str = CONTRACT_VERSION
    status: Status
    reasons: list[str]
    registration: Registration | None = None
    page: RectifiedPage | None = None
    scores: list[SideScore] = Field(default_factory=list)
    stage: StageReport


class Reading(ResultModel):
    address: str
    kind: Literal["checkbox", "diagram", "text"]
    status: Status
    reason: str
    value: bool | str | None = None
    score: float | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    contract_version: str = CONTRACT_VERSION


class GroupSummary(ResultModel):
    address: str
    marked: list[str]
    complete: bool
    conflict: bool


class Stroke(ResultModel):
    id: str
    polygon: list[list[float]]


class DiagramSummary(ResultModel):
    marked_zones: list[str]
    complete: bool
    any_marked: bool | None = None


class DiagramOutput(ResultModel):
    address: str
    marks: list[Stroke]
    summary: DiagramSummary
    registration_residual: float | None = None


class Unhandled(ResultModel):
    address: str
    kind: str


class ReviewItem(ResultModel):
    severity: Literal["degraded", "failed"]
    code: str
    scope: Literal["reading", "group", "stage"]
    address: str | None = None
    stage: str | None = None


class Pin(ResultModel):
    form_id: str
    version: str
    content_hash: str
    side: str


class PageIdentity(ResultModel):
    job_id: str
    capture_hash: str
    contract_version: str = CONTRACT_VERSION
    pins: list[Pin]
    form_id: str | None = None
    version: str | None = None
    content_hash: str | None = None
    side: str | None = None


class PageResult(ResultModel):
    contract_version: str = CONTRACT_VERSION
    identity: PageIdentity
    status: Status
    reasons: list[str]
    stages: dict[str, StageReport]
    readings: dict[str, Reading] = Field(default_factory=dict)
    groups: dict[str, GroupSummary] = Field(default_factory=dict)
    diagrams: dict[str, DiagramOutput] = Field(default_factory=dict)
    unhandled: list[Unhandled] = Field(default_factory=list)
    review: list[ReviewItem] = Field(default_factory=list)
    registration: Registration | None = None
    raster_ref: str | None = None
    mask_ref: str | None = None


class Card(ResultModel):
    """Two (or more) page results concatenated by side-scoped address."""

    contract_version: str = CONTRACT_VERSION
    pages: list[PageResult]
    readings: dict[str, Reading]
    groups: dict[str, GroupSummary]
    diagrams: dict[str, DiagramOutput]
    unhandled: list[Unhandled]
    review: list[ReviewItem]


class TextStageResult(ResultModel):
    contract_version: str = CONTRACT_VERSION
    status: Status
    reasons: list[str]
    readings: dict[str, Reading]
    stage: StageReport


class CheckboxStageResult(ResultModel):
    contract_version: str = CONTRACT_VERSION
    status: Status
    reasons: list[str]
    readings: dict[str, Reading]
    groups: dict[str, GroupSummary]
    stage: StageReport


class DiagramStageResult(ResultModel):
    contract_version: str = CONTRACT_VERSION
    status: Status
    reasons: list[str]
    readings: dict[str, Reading]
    diagrams: dict[str, DiagramOutput]
    stage: StageReport


class FieldComparison(ResultModel):
    address: str
    kind: Literal["checkbox", "diagram", "text"] | None = None
    expected: bool | str | list[str] | None = None
    actual: bool | str | list[str] | None = None
    match: bool
    present: bool


class TextTotals(ResultModel):
    compared: int = 0
    exact: int = 0
    presence: int = 0
    made_up: int = 0
    missed: int = 0
    unread: int = 0
    character_errors: int = 0
    characters: int = 0


class MarkTotals(ResultModel):
    compared: int = 0
    matched: int = 0
    false_marks: int = 0
    missed_marks: int = 0


class ScoreReport(ResultModel):
    """How readings compare to one source of truth. Addresses outside the truth are not scored."""

    contract_version: str = CONTRACT_VERSION
    compared: int
    matched: int
    text: TextTotals
    marks: MarkTotals
    fields: list[FieldComparison]


class JobSnapshot(ResultModel):
    job_id: str
    client_job_id: str | None = None
    execution: Literal["running", "done"]
    contract_version: str = CONTRACT_VERSION
    capture_hash: str
    stages: dict[str, StageReport] = Field(default_factory=dict)
    page: PageResult | None = None
    score: ScoreReport | None = None
    error: str | None = None
