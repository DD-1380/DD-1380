"""Draw the definition and the readings on a raster or on the original capture.

Overlays are renderings. They are not stage outputs. The registration transform
is what places form-space geometry back on the capture.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from dd1380.contract.address import region_address, zone_address
from dd1380.contract.definition import DiagramRegion, Side
from dd1380.contract.geometry import apply_projective
from dd1380.contract.reasons import Status
from dd1380.contract.results import DiagramOutput, Reading, Registration


def render_overlay(
    pixels: np.ndarray,
    *,
    space: Literal["form", "capture"],
    side_name: str,
    side: Side,
    readings: dict[str, Reading],
    diagrams: dict[str, DiagramOutput],
    registration: Registration | None = None,
) -> np.ndarray:
    import cv2

    if space == "capture" and registration is None:
        raise ValueError("A capture overlay needs the registration.")
    canvas = np.array(pixels, copy=True)
    if canvas.ndim != 3 or canvas.shape[2] != 3:
        raise ValueError("Overlay pixels are RGB.")
    for region in side.regions:
        if isinstance(region, DiagramRegion):
            for zone in region.zones:
                address = zone_address(side_name, region.id, zone.id)
                _draw(canvas, zone.polygon, _color(readings.get(address)), space, registration, cv2)
        corners = region.geometry.corners()
        address = region_address(side_name, region.id)
        _draw(canvas, corners, _color(readings.get(address)), space, registration, cv2)
    for output in diagrams.values():
        for stroke in output.marks:
            _draw(canvas, stroke.polygon, (220, 30, 30), space, registration, cv2)
    canvas.setflags(write=False)
    return canvas


def _draw(canvas, points, color, space, registration, cv2) -> None:
    mapped = _pixels(points, space, canvas.shape, registration)
    if mapped is None or len(mapped) < 2:
        return
    cv2.polylines(canvas, [mapped.reshape(-1, 1, 2)], True, color, 2, lineType=cv2.LINE_AA)


def _pixels(points, space, shape, registration: Registration | None) -> np.ndarray | None:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(pts).all():
        return None
    if space == "form":
        located = np.column_stack([pts[:, 0] * shape[1], pts[:, 1] * shape[0]])
    else:
        assert registration is not None
        norm = apply_projective(registration.transform.backward(), pts)
        if not np.isfinite(norm).all():
            return None
        located = np.column_stack([norm[:, 0] * shape[1], norm[:, 1] * shape[0]])
    return np.round(located).astype(np.int32)


def _color(reading: Reading | None) -> tuple[int, int, int]:
    if reading is None:
        return (140, 140, 140)
    if reading.status == Status.FAILED:
        return (210, 40, 40)
    if reading.status == Status.DEGRADED:
        return (220, 150, 30)
    if reading.value is True:
        return (30, 160, 70)
    return (40, 90, 200)
