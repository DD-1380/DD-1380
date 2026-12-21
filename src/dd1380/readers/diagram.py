"""Diagram readers.

The stage samples the rectified raster at Align's offset and crops the blank.
A reader accepts those crops and returns the ink it found. It does not see the
page or the original photo. The foreign-ink reader is the mark measurement
that used to live in the diagram stage: ink on the photo that is not on the
blank.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from pydantic import Field

from dd1380.contract.definition import DiagramThresholds
from dd1380.contract.geometry import Rect, StrictModel
from dd1380.contract.params import DiagramMethodParams
from dd1380.contract.version import DIAGRAM_VERSION
from dd1380.image.raster import measure_crop


class DiagramManifest(StrictModel):
    id: str = Field(min_length=1)
    version: str = Field(min_length=1)


@dataclass(frozen=True)
class DiagramZone:
    id: str
    polygon: Sequence[Sequence[float]]


@dataclass(frozen=True)
class DiagramSample:
    """One diagram the stage has already placed on the rectified raster."""

    id: str
    photo: np.ndarray
    mask: np.ndarray
    blank: np.ndarray
    geometry: Rect
    zones: Sequence[DiagramZone]
    thresholds: DiagramThresholds


@dataclass(frozen=True)
class ZoneInk:
    id: str
    zone_ink_share: float
    stroke_ink_share: float
    stroke_ids: tuple[str, ...]


@dataclass(frozen=True)
class InkStroke:
    id: str
    polygon: list[list[float]]


@dataclass(frozen=True)
class DiagramGuess:
    strokes: tuple[InkStroke, ...]
    residual: float
    poor_image: bool
    noisy: bool
    zones: tuple[ZoneInk, ...]


class DiagramReader(Protocol):
    manifest: DiagramManifest

    def read_diagrams(self, samples: Sequence[DiagramSample], method: DiagramMethodParams) -> list[DiagramGuess]:
        """Read each diagram. The result has one guess per sample, in the same order."""


class ForeignInk:
    """Ink that is on the photo and not on the blank."""

    def __init__(self) -> None:
        self.manifest = DiagramManifest(id="foreign-ink", version=DIAGRAM_VERSION)

    def read_diagrams(self, samples: Sequence[DiagramSample], method: DiagramMethodParams) -> list[DiagramGuess]:
        return [_read_one(sample, method) for sample in samples]


def foreign_ink() -> ForeignInk:
    return ForeignInk()


def _read_one(sample: DiagramSample, method: DiagramMethodParams) -> DiagramGuess:
    ink, photo_ink, blank_ink = _foreign_ink(sample.photo, sample.mask, sample.blank, sample.geometry, sample.thresholds, method)
    strokes = _strokes(ink, sample.geometry, sample.thresholds, method)
    return DiagramGuess(
        strokes=tuple(InkStroke(id=stroke["id"], polygon=stroke["polygon"]) for stroke in strokes),
        residual=_residual(blank_ink, photo_ink, sample.geometry),
        poor_image=_poor_image(sample.photo, sample.mask, sample.thresholds, method),
        noisy=_ink_share(ink) > sample.thresholds.max_ink_share,
        zones=tuple(_zones(sample, ink, strokes)),
    )


def _foreign_ink(photo, photo_mask, blank, rect: Rect, thresholds: DiagramThresholds, method):
    import cv2

    photo_gray = cv2.cvtColor(np.ascontiguousarray(photo), cv2.COLOR_RGB2GRAY)
    blank_gray = cv2.cvtColor(np.ascontiguousarray(blank), cv2.COLOR_RGB2GRAY)
    _level, blank_ink = cv2.threshold(blank_gray, method.blank_threshold, 255, cv2.THRESH_BINARY_INV)
    pen = _pen(thresholds.stroke_width, rect.width, photo_gray.shape[1])
    if method.outline_widths > 0:
        blank_ink = cv2.dilate(blank_ink, _kernel(method.outline_widths, pen))
    blurred = cv2.GaussianBlur(photo_gray, (method.blur_size, method.blur_size), 0)
    _otsu, photo_ink = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    invalid = photo_mask == 0
    photo_ink[invalid] = 0
    blank_ink[invalid] = 0
    ink = cv2.bitwise_and(photo_ink, cv2.bitwise_not(blank_ink))
    if method.close_widths > 0:
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, _kernel(method.close_widths, pen))
    if method.open_widths > 0:
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, _kernel(method.open_widths, pen))
    ink[invalid] = 0
    return ink, photo_ink, blank_ink


def _strokes(ink: np.ndarray, rect: Rect, thresholds: DiagramThresholds, method) -> list[dict]:
    import cv2

    pen = _pen(thresholds.stroke_width, rect.width, ink.shape[1])
    merged = cv2.dilate(ink, _kernel(method.merge_widths, pen)) if method.merge_widths > 0 else ink
    count, labels = cv2.connectedComponents((merged > 0).astype(np.uint8), connectivity=8)
    labels_ink = np.where(ink > 0, labels, 0)
    areas = np.bincount(labels_ink.ravel(), minlength=count)
    minimum = thresholds.min_stroke_area * pen * pen
    found = []
    for label in range(1, count):
        if areas[label] < minimum:
            continue
        component = np.where(labels_ink == label, 255, 0).astype(np.uint8)
        contours = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        polygon = _to_form_from(contour.reshape(-1, 2), rect, ink.shape[1], ink.shape[0])
        moments = cv2.moments(contour)
        if moments["m00"]:
            centroid = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
        else:
            centroid = (0.0, 0.0)
        found.append(
            {
                "mask": component,
                "area": int(areas[label]),
                "polygon": polygon,
                "centroid": centroid,
            }
        )
    found.sort(key=lambda item: (item["centroid"][1], item["centroid"][0]))
    for index, item in enumerate(found):
        item["id"] = f"s{index}"
    return found


def _zones(sample: DiagramSample, ink, strokes) -> list[ZoneInk]:
    import cv2

    height, width = ink.shape[:2]
    found = []
    for zone in sample.zones:
        zone_mask = np.zeros((height, width), np.uint8)
        points = _to_pixels(zone.polygon, sample.geometry, width, height)
        if len(points) >= 3:
            cv2.fillPoly(zone_mask, [points.reshape(-1, 1, 2)], 255)
        inside = zone_mask > 0
        zone_area = int(inside.sum())
        zone_ink = int(np.count_nonzero((ink > 0) & inside)) if zone_area else 0
        zone_share = zone_ink / zone_area if zone_area else 0.0
        best = 0.0
        touching: list[str] = []
        for stroke in strokes:
            overlap = int(np.count_nonzero((stroke["mask"] > 0) & inside))
            if overlap <= 0 or stroke["area"] <= 0:
                continue
            touching.append(stroke["id"])
            best = max(best, overlap / stroke["area"])
        found.append(
            ZoneInk(
                id=zone.id,
                zone_ink_share=float(zone_share),
                stroke_ink_share=float(best),
                stroke_ids=tuple(touching),
            )
        )
    return found


def _residual(blank_ink: np.ndarray, photo_ink: np.ndarray, rect: Rect) -> float:
    import cv2

    if int(np.count_nonzero(blank_ink)) == 0:
        return 0.0
    distance = cv2.distanceTransform(cv2.bitwise_not(photo_ink), cv2.DIST_L2, 3)
    mean = float(distance[blank_ink > 0].mean())
    return mean / max(1, blank_ink.shape[1]) * rect.width


def _poor_image(photo, mask, thresholds: DiagramThresholds, method) -> bool:
    measured = measure_crop(photo, mask > 0, method.glare_saturation, method.glare_value)
    if measured is None:
        return True
    sharpness, contrast, glare = measured
    return sharpness < thresholds.min_sharpness or glare > thresholds.max_glare or contrast < thresholds.min_contrast


def _ink_share(ink: np.ndarray) -> float:
    total = ink.shape[0] * ink.shape[1]
    if total == 0:
        return 0.0
    return float(np.count_nonzero(ink)) / total


def _pen(stroke_width: float, form_width: float, crop_width: int) -> float:
    if form_width <= 0:
        return 1.0
    return max(1.0, stroke_width / form_width * crop_width)


def _kernel(widths: float, pen: float):
    import cv2

    radius = max(1, int(round(pen * widths)))
    if radius % 2 == 0:
        radius += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius))


def _to_form_from(contour: np.ndarray, rect: Rect, crop_width: int, crop_height: int) -> list[list[float]]:
    points = []
    for x, y in contour:
        points.append(
            [
                float(rect.x + (float(x) + 0.5) / max(1, crop_width) * rect.width),
                float(rect.y + (float(y) + 0.5) / max(1, crop_height) * rect.height),
            ]
        )
    return points


def _to_pixels(polygon, rect: Rect, crop_width: int, crop_height: int) -> np.ndarray:
    points = []
    for x, y in polygon:
        points.append(
            [
                (float(x) - rect.x) / rect.width * crop_width if rect.width else 0.0,
                (float(y) - rect.y) / rect.height * crop_height if rect.height else 0.0,
            ]
        )
    return np.round(np.asarray(points, dtype=np.float64)).astype(np.int32)
