"""The versioned form definition every stage reads.

Geometry is form space. The only authored pixel size is `working_resolution`,
the grid a capture of this side is rectified to. The reference image's own
pixel size is raster metadata discovered at publish time, not a coordinate system.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import ConfigDict, Field, model_validator

from dd1380.contract.geometry import Point, Rect, Size, StrictModel

ID = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
VERSION = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")]
MarkRule = Literal["zone_share", "stroke_share", "either", "both"]
BodyView = Literal["anterior", "posterior"]


class AlignmentThresholds(StrictModel):
    """What a usable registration means on this side.

    Hard floors reject the registration. The `ok_*` lines mark a fit that is
    usable but flagged. Lengths are fractions of page width except counts and
    `min_page_pixels`, which is the mapped page's short side in capture pixels.
    """

    min_inliers: int = Field(default=30, ge=4)
    min_inlier_ratio: float = Field(default=0.2, ge=0, le=1)
    max_residual: float = Field(default=0.05, gt=0)
    min_spread: float = Field(default=0.25, ge=0, le=1)
    min_visible: float = Field(default=0.05, ge=0, le=1)
    min_margin: float = Field(default=0.08, ge=0)
    ok_inlier_ratio: float = Field(default=0.5, ge=0, le=1)
    ok_residual: float = Field(default=0.015, gt=0)
    ok_spread: float = Field(default=0.55, ge=0, le=1)
    ok_visible: float = Field(default=0.9, ge=0, le=1)
    min_page_pixels: int = Field(default=500, ge=1)

    @model_validator(mode="after")
    def _bands(self) -> AlignmentThresholds:
        if self.ok_residual > self.max_residual:
            raise ValueError("ok_residual cannot exceed max_residual")
        if self.ok_inlier_ratio < self.min_inlier_ratio:
            raise ValueError("ok_inlier_ratio cannot be below min_inlier_ratio")
        if self.ok_spread < self.min_spread:
            raise ValueError("ok_spread cannot be below min_spread")
        if self.ok_visible < self.min_visible:
            raise ValueError("ok_visible cannot be below min_visible")
        return self


class DiagramThresholds(StrictModel):
    """Zone decisions for one diagram, relative to that diagram and its pen width.

    `stroke_width` is the pen width as a fraction of page width. Area floors are
    multiples of that width squared. Shares are fractions of the zone or of a stroke.
    """

    min_coverage: float = Field(default=0.85, gt=0, le=1)
    uncertainty_low: float = Field(default=0.35, ge=0, le=1)
    uncertainty_high: float = Field(default=0.65, ge=0, le=1)
    decision_threshold: float = Field(default=0.5, ge=0, le=1)
    mark_rule: MarkRule = "stroke_share"
    min_zone_ink_share: float = Field(default=0.02, ge=0, le=1)
    min_stroke_ink_share: float = Field(default=0.35, ge=0, le=1)
    max_ink_share: float = Field(default=0.35, ge=0, le=1)
    max_registration_residual: float = Field(default=0.01, ge=0)
    min_stroke_area: float = Field(default=0.5, ge=0)
    stroke_width: float = Field(default=0.004, gt=0, lt=1)
    min_sharpness: float = Field(default=20.0, ge=0)
    max_glare: float = Field(default=0.15, ge=0, le=1)
    min_contrast: float = Field(default=12.0, ge=0)

    @model_validator(mode="after")
    def _band(self) -> DiagramThresholds:
        if self.uncertainty_low > self.uncertainty_high:
            raise ValueError("uncertainty_low cannot exceed uncertainty_high")
        return self


class Zone(StrictModel):
    id: ID
    polygon: list[Point] = Field(min_length=3)


class RegionBase(StrictModel):
    id: ID
    label: str = Field(min_length=1)
    geometry: Rect
    refine: bool = False


class CheckboxRegion(RegionBase):
    kind: Literal["checkbox"] = "checkbox"


class TextRegion(RegionBase):
    kind: Literal["text"] = "text"


class DiagramRegion(RegionBase):
    kind: Literal["diagram"] = "diagram"
    view: BodyView | None = None
    zones: list[Zone] = Field(min_length=1)
    thresholds: DiagramThresholds = Field(default_factory=DiagramThresholds)
    template: bytes | None = None


Region = Annotated[CheckboxRegion | TextRegion | DiagramRegion, Field(discriminator="kind")]


class Group(StrictModel):
    id: ID
    members: list[ID] = Field(min_length=1)
    exclusive: bool


class Reference(StrictModel):
    """Blank raster for one side. `aspect_ratio` is the page's true width / height."""

    aspect_ratio: float = Field(gt=0)
    image: bytes = Field(min_length=1)


class Side(StrictModel):
    reference: Reference
    working_resolution: Size
    alignment: AlignmentThresholds = Field(default_factory=AlignmentThresholds)
    regions: list[Region]
    groups: list[Group] = Field(default_factory=list)


class FormDefinition(StrictModel):
    form_id: ID
    version: VERSION
    content_hash: str = ""
    sides: dict[ID, Side] = Field(min_length=1)

    model_config = ConfigDict(extra="forbid", frozen=True)
