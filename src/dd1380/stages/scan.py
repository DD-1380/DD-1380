"""Scan. Locate the card and report capture quality. Do not crop, warp, or remove a background."""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from dd1380.contract.budget import Budget, StageTimeout
from dd1380.contract.geometry import convex_quad, order_corners
from dd1380.contract.hashing import sha256_bytes
from dd1380.contract.params import ScanParams, echo, scan_params
from dd1380.image.raster import Undecodable, decode_rgb, long_side
from dd1380.contract.reasons import ScanReason, Status, code
from dd1380.contract.results import Capture, CaptureQuality, CardLocation, ScanResult, StageReport
from dd1380.contract.version import CONTRACT_VERSION, SCAN_VERSION


def scan(
    data: bytes,
    expected_aspects: Sequence[float] | None = None,
    overrides: dict | None = None,
) -> ScanResult:
    overrides = overrides or {}
    params, applied = scan_params(overrides)
    started = time.perf_counter()
    budget = Budget(params.time_budget_s)
    versions = _versions()

    def failed(reason: ScanReason, detail: str) -> ScanResult:
        elapsed = time.perf_counter() - started
        return _result(Status.FAILED, [code(reason)], None, None, None, params, applied, versions, elapsed, detail)

    try:
        budget.check()
        pixels, source_format, orientation, detail = decode_rgb(data)
        budget.check()
        location, quality = _locate(pixels, params, list(expected_aspects or []), budget)
        budget.check()
    except StageTimeout:
        return failed(ScanReason.TIMEOUT, "Time budget elapsed.")
    except Undecodable as exc:
        return failed(ScanReason.UNDECODABLE, str(exc))
    capture = Capture(
        pixels=pixels,
        width=int(pixels.shape[1]),
        height=int(pixels.shape[0]),
        content_hash=sha256_bytes(data),
        source_format=source_format,
        orientation=orientation,
    )
    if not location.found:
        status, reasons = Status.DEGRADED, [code(ScanReason.CARD_NOT_FOUND)]
    elif location.other_candidates:
        status, reasons = Status.DEGRADED, [code(ScanReason.MULTIPLE_CANDIDATES)]
    else:
        status, reasons = Status.OK, [code(ScanReason.OK)]
    elapsed = time.perf_counter() - started
    return _result(status, reasons, capture, location, quality, params, applied, versions, elapsed, detail)


def _locate(
    pixels: np.ndarray,
    params: ScanParams,
    aspects: list[float],
    budget: Budget,
) -> tuple[CardLocation, CaptureQuality]:
    import cv2

    height, width = pixels.shape[:2]
    budget.check()
    candidates = _page_candidates(pixels, width, height)
    if not candidates:
        gray = cv2.cvtColor(np.ascontiguousarray(pixels), cv2.COLOR_RGB2GRAY)
        small, scale = long_side(gray, params.outline_long_side)
        candidates = _candidates(small, params, scale, width, height)
    budget.check()
    if not candidates:
        return _frame(), _quality(pixels, None, params)
    best = candidates[0]
    others = len(candidates) - 1
    corners = best["corners"]
    aspect, error = _aspect(corners, aspects)
    location = CardLocation(
        found=True,
        corners=corners.tolist(),
        area_fraction=float(best["area"]),
        quadrilateral_fit=float(best["fit"]),
        aspect=aspect,
        aspect_error=error,
        other_candidates=others,
    )
    polygon = np.round(corners * np.array([width, height])).astype(np.int32)
    return location, _quality(pixels, polygon, params)


def _page_candidates(pixels: np.ndarray, width: int, height: int) -> list[dict]:
    """The page is the region less saturated than the surrounding border.

    Printed text is darker than the page, so the mask is closed before the
    outline is taken. A mask that still covers the border is the surroundings,
    not a page, and is ignored.
    """

    import cv2

    small, scale = long_side(np.ascontiguousarray(pixels), 900)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    small_height, small_width = saturation.shape
    band = max(6, min(small_height, small_width) // 20)
    border_saturation = np.concatenate(
        [
            saturation[:band].ravel(),
            saturation[-band:].ravel(),
            saturation[:, :band].ravel(),
            saturation[:, -band:].ravel(),
        ]
    )
    border_value = np.concatenate(
        [value[:band].ravel(), value[-band:].ravel(), value[:, :band].ravel(), value[:, -band:].ravel()]
    )
    mask = ((saturation < float(np.median(border_saturation)) * 0.5) & (value > float(np.percentile(border_value, 20)))).astype(
        np.uint8
    ) * 255
    kernel_size = max(3, int(round(max(small_height, small_width) * 0.023))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    border_mask = np.concatenate([mask[:band].ravel(), mask[-band:].ravel(), mask[:, :band].ravel(), mask[:, -band:].ravel()])
    if float(np.mean(border_mask > 0)) > 0.25:
        return []
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.08 * small_height * small_width:
        return []
    points = contour.reshape(-1, 2).astype(np.float64)
    total = points.sum(axis=1)
    difference = np.diff(points, axis=1).ravel()
    quad = np.array(
        [
            points[np.argmin(total)],
            points[np.argmin(difference)],
            points[np.argmax(total)],
            points[np.argmax(difference)],
        ]
    )
    quad /= scale
    quad[:, 0] /= width
    quad[:, 1] /= height
    ordered = order_corners(quad)
    if not convex_quad(ordered) or _near_frame(ordered):
        return []
    area = abs(float(cv2.contourArea(ordered.astype(np.float32))))
    quad_area = abs(float(cv2.contourArea(quad.astype(np.float32))))
    contour_area = abs(float(cv2.contourArea(contour))) / (scale * scale) / (width * height)
    fit = 0.0 if max(quad_area, contour_area) == 0 else min(quad_area, contour_area) / max(quad_area, contour_area)
    return [{"corners": ordered, "area": area, "fit": fit, "rank": area * fit}]


def _candidates(small: np.ndarray, params: ScanParams, scale: float, width: int, height: int) -> list[dict]:
    import cv2

    blur = cv2.GaussianBlur(small, (5, 5), 0)
    masks = [cv2.Canny(blur, params.canny_low, params.canny_high)]
    masks[0] = cv2.dilate(masks[0], np.ones((3, 3), np.uint8))
    _threshold, bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    masks.append(cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel))
    masks.append(cv2.morphologyEx(cv2.bitwise_not(bright), cv2.MORPH_CLOSE, kernel))
    found: list[dict] = []
    for mask in masks:
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 1:
                continue
            polygon = cv2.approxPolyDP(contour, params.approx_ratio * perimeter, True)
            if len(polygon) != 4:
                continue
            quad = polygon.reshape(4, 2).astype(np.float64) / scale
            quad[:, 0] /= width
            quad[:, 1] /= height
            ordered = order_corners(quad)
            if not convex_quad(ordered) or _near_frame(ordered):
                continue
            area = abs(float(cv2.contourArea(ordered.astype(np.float32))))
            if area < params.min_area_fraction:
                continue
            poly_area = abs(float(cv2.contourArea(polygon.astype(np.float32))))
            contour_area = abs(float(cv2.contourArea(contour)))
            fit = 0.0 if max(poly_area, contour_area) == 0 else min(poly_area, contour_area) / max(poly_area, contour_area)
            if fit < params.min_fit:
                continue
            found.append({"corners": ordered, "area": area, "fit": fit, "rank": area * fit})
    found.sort(key=lambda item: (-item["rank"], item["area"]))
    unique: list[dict] = []
    for item in found:
        if any(_close(item["corners"], kept["corners"]) for kept in unique):
            continue
        unique.append(item)
    return unique


def _near_frame(corners: np.ndarray, margin: float = 0.01) -> bool:
    return bool(
        np.all(corners[:, 0] < margin)
        or np.all(corners[:, 0] > 1 - margin)
        or (
            corners[:, 0].min() < margin
            and corners[:, 1].min() < margin
            and corners[:, 0].max() > 1 - margin
            and corners[:, 1].max() > 1 - margin
        )
    )


def _close(left: np.ndarray, right: np.ndarray, tolerance: float = 0.02) -> bool:
    return float(np.max(np.abs(left - right))) <= tolerance


def _frame() -> CardLocation:
    return CardLocation(
        found=False,
        corners=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        area_fraction=1.0,
        quadrilateral_fit=1.0,
        aspect=None,
        aspect_error=None,
        other_candidates=0,
    )


def _aspect(corners: np.ndarray, hints: list[float]) -> tuple[float | None, float | None]:
    estimated = _rectangle_aspect(corners)
    if estimated is None:
        return None, None
    usable = [hint for hint in hints if hint > 0]
    if not usable:
        return estimated, None
    chosen = estimated
    best: float | None = None
    for hint in usable:
        for option in (estimated, 1.0 / estimated):
            error = abs(option - hint) / hint
            if best is None or error < best:
                best = error
                chosen = option
    return chosen, best


def _rectangle_aspect(corners: np.ndarray) -> float | None:
    """Estimate width/height. Rotation is unresolved, so the reciprocal is also plausible."""

    import cv2

    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], np.float32)
    mapped = cv2.getPerspectiveTransform(square, corners.astype(np.float32)).astype(np.float64)
    width_norm = float(np.linalg.norm(mapped[:, 0]))
    height_norm = float(np.linalg.norm(mapped[:, 1]))
    if height_norm <= 1e-9 or not np.isfinite(width_norm):
        return None
    return width_norm / height_norm


def _quality(pixels: np.ndarray, polygon: np.ndarray | None, params: ScanParams) -> CaptureQuality:
    import cv2

    gray = cv2.cvtColor(np.ascontiguousarray(pixels), cv2.COLOR_RGB2GRAY)
    if polygon is not None:
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(mask, [polygon.reshape(-1, 1, 2)], 255)
        values = gray[mask > 0]
        card_pixels: int | None = int(values.size)
    else:
        mask = None
        values = gray.reshape(-1)
        card_pixels = None
    if values.size == 0:
        return CaptureQuality(sharpness=0.0, under_exposure=0.0, over_exposure=0.0, glare=0.0, card_pixels=card_pixels)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(lap[mask > 0].var()) if mask is not None else float(lap.var())
    hsv = cv2.cvtColor(np.ascontiguousarray(pixels), cv2.COLOR_RGB2HSV)
    glare_pixels = (hsv[..., 1] < params.glare_saturation) & (hsv[..., 2] > params.glare_value)
    if mask is not None:
        glare = float(np.count_nonzero(glare_pixels & (mask > 0)) / values.size)
    else:
        glare = float(np.mean(glare_pixels))
    return CaptureQuality(
        sharpness=sharpness,
        under_exposure=float(np.mean(values < params.under_level)),
        over_exposure=float(np.mean(values > params.over_level)),
        glare=glare,
        card_pixels=card_pixels,
    )


def _versions() -> dict[str, str]:
    import cv2

    return {"contract": CONTRACT_VERSION, "scan": SCAN_VERSION, "scan.method": "contour", "opencv": cv2.__version__}


def _result(status, reasons, capture, location, quality, params, applied, versions, duration, detail) -> ScanResult:
    stage = StageReport(
        stage="scan",
        status=status,
        reasons=reasons,
        quality={}
        if quality is None
        else {
            "sharpness": quality.sharpness,
            "under_exposure": quality.under_exposure,
            "over_exposure": quality.over_exposure,
            "glare": quality.glare,
            "card_pixels": quality.card_pixels,
        },
        method="contour",
        component_versions=versions,
        effective_params=echo(params, applied),
        duration_s=duration,
        detail=detail,
    )
    return ScanResult(status=status, reasons=reasons, capture=capture, location=location, quality=quality, stage=stage)
