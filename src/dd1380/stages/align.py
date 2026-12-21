"""Align a capture to one of the pinned sides.

The method (feature matching) is internal. What leaves this stage is a
projective transform and, when the registration is usable, one rectified
raster. Both the blank and the photograph are placed on the form grid by
`normalize_to_form`. Later stages use those rasters, not the raw images.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

import numpy as np

from dd1380.contract.budget import Budget, StageTimeout
from dd1380.contract.definition import Side
from dd1380.contract.geometry import (
    LocalOffset,
    apply_projective,
    convex_quad,
    page_width_distance,
    projective_from_matrix,
    quad_edge_lengths,
    visible_fraction,
)
from dd1380.contract.judge import judge_alignment
from dd1380.contract.params import echo, effective_alignment, orb_params
from dd1380.image.raster import long_side, normalize_to_form, take_crop
from dd1380.contract.reasons import AlignReason, Status, code
from dd1380.image.reference import PreparedReference, ReferenceCache
from dd1380.contract.results import (
    AlignResult,
    Capture,
    CardLocation,
    RectifiedPage,
    Registration,
    RegistrationQuality,
    SideScore,
    StageReport,
)
from dd1380.contract.version import ALIGN_VERSION, CONTRACT_VERSION

_HOMOGRAPHY = threading.Lock()
_CACHE = ReferenceCache()


@dataclass(frozen=True)
class PinnedSide:
    form_id: str
    version: str
    content_hash: str
    side_name: str
    side: Side


@dataclass
class _Attempt:
    pin: PinnedSide
    score_value: float
    status: Status
    reasons: list[str]
    quality: RegistrationQuality | None
    transform: object | None
    thresholds_dump: dict
    prior_used: bool
    override_names: list[str]


class OrbMethod:
    """ORB correspondence. Replaceable; the rest of alignment does not know it."""

    name = "orb"

    def correspondences(
        self,
        capture: np.ndarray,
        prepared: PreparedReference,
        prior: np.ndarray | None,
        nfeatures: int,
        ratio: float,
        work_long_side: int,
        min_matches: int,
    ) -> tuple[np.ndarray, np.ndarray, bool] | None:
        import cv2

        gray = cv2.cvtColor(np.ascontiguousarray(capture), cv2.COLOR_RGB2GRAY)
        small, scale = long_side(gray, work_long_side)
        mask = None
        if prior is not None:
            mask = cv2.resize(prior, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        points, used_prior = _detect(small, mask, prepared, nfeatures, ratio, min_matches)
        if points is None:
            return None
        capture_small, reference_points = points
        capture_full = capture_small / scale
        capture_norm = np.column_stack(
            [capture_full[:, 0] / capture.shape[1], capture_full[:, 1] / capture.shape[0]]
        )
        form = np.column_stack(
            [reference_points[:, 0] / prepared.width, reference_points[:, 1] / prepared.height]
        )
        return capture_norm, form, used_prior


def align(
    capture: Capture,
    sides: list[PinnedSide],
    location: CardLocation | None = None,
    overrides: dict | None = None,
    cache: ReferenceCache | None = None,
    method: OrbMethod | None = None,
) -> AlignResult:
    overrides = overrides or {}
    params, applied = orb_params(overrides)
    method = method or OrbMethod()
    cache = cache or _CACHE
    started = time.perf_counter()
    budget = Budget(params.time_budget_s)
    versions = _versions(method.name)
    attempts: list[_Attempt] = []
    try:
        sides = _unique_sides(sides)
        if not sides:
            return _finish(Status.FAILED, [code(AlignReason.NO_MATCH)], None, None, [], params, applied, versions, started, {}, "No candidate sides.")
        prior = _prior_mask(capture.pixels.shape, location)
        for pin in sides:
            budget.check()
            thresholds, threshold_names = effective_alignment(pin.side_name, pin.side, overrides)
            prepared = cache.get(
                pin.side.reference.image,
                params.nfeatures,
                params.work_long_side,
                (pin.side.working_resolution.width, pin.side.working_resolution.height),
            )
            budget.check()
            attempts.append(_match_side(capture, pin, prepared, prior, params, thresholds, threshold_names, method))
        budget.check()
        return _choose(capture, attempts, params, applied, versions, started, budget, method.name, cache)
    except StageTimeout:
        return _finish(
            Status.FAILED,
            [code(AlignReason.TIMEOUT)],
            None,
            None,
            [_side_score(item) for item in attempts],
            params,
            applied,
            versions,
            started,
            _param_echo(params, applied, attempts),
            "Time budget elapsed.",
        )


def _unique_sides(sides: list[PinnedSide]) -> list[PinnedSide]:
    seen: set[tuple[str, str]] = set()
    unique: list[PinnedSide] = []
    for pin in sides:
        key = (pin.content_hash, pin.side_name)
        if key in seen:
            continue
        seen.add(key)
        unique.append(pin)
    return unique


def _match_side(capture, pin, prepared, prior, params, thresholds, threshold_names, method: OrbMethod) -> _Attempt:
    dump = thresholds.model_dump(mode="json")
    found = None
    if prepared.descriptors is not None and len(prepared.points) >= 4:
        found = method.correspondences(
            capture.pixels,
            prepared,
            prior,
            params.nfeatures,
            params.ratio,
            params.work_long_side,
            params.min_matches,
        )
    if found is None:
        return _Attempt(pin, 0.0, Status.FAILED, [code(AlignReason.NO_MATCH)], None, None, dump, False, threshold_names)
    capture_points, form_points, prior_used = found
    matrix, inliers = _homography(capture_points, form_points, params.ransac)
    if matrix is None or inliers is None:
        return _Attempt(pin, 0.0, Status.FAILED, [code(AlignReason.NO_MATCH)], None, None, dump, prior_used, threshold_names)
    det = float(np.linalg.det(matrix))
    transform = projective_from_matrix(matrix) if det > 0 else None
    quality, finite_outline, convex = _quality(
        matrix if transform is None else transform.forward(),
        transform.backward() if transform is not None else None,
        capture_points,
        form_points,
        inliers,
        pin.side.reference.aspect_ratio,
        capture.pixels.shape,
    )
    if transform is None:
        reasons = [code(AlignReason.IMPLAUSIBLE_GEOMETRY if det < 0 else AlignReason.NO_MATCH)]
        return _Attempt(pin, 0.0, Status.FAILED, reasons, quality, None, dump, prior_used, threshold_names)
    status, reasons = judge_alignment(
        inliers=quality.inliers,
        inlier_ratio=quality.inlier_ratio,
        residual=quality.residual,
        spread=quality.spread,
        visible=quality.visible,
        page_short_side_px=quality.page_short_side_px,
        convex=convex,
        finite_outline=finite_outline,
        thresholds=thresholds,
    )
    score = 0.0 if status == Status.FAILED else quality.inlier_ratio * quality.spread
    return _Attempt(pin, score, status, reasons, quality, transform, dump, prior_used, threshold_names)


def _quality(matrix, inverse, capture_points, form_points, inliers, aspect, shape):
    from shapely.geometry import MultiPoint

    chosen = inliers.astype(bool)
    count = int(chosen.sum())
    ratio = count / len(capture_points) if len(capture_points) else 0.0
    if count:
        projected = apply_projective(matrix, capture_points[chosen])
        error = projected - form_points[chosen]
        distances = [
            page_width_distance(float(dx), float(dy), aspect)
            for dx, dy in error
            if np.isfinite(dx) and np.isfinite(dy)
        ]
        residual = math.sqrt(sum(item * item for item in distances) / len(distances)) if distances else math.inf
        cloud = form_points[chosen]
        hull = MultiPoint(cloud).convex_hull if len(cloud) else None
        spread = float(hull.area) if hull is not None and hull.geom_type == "Polygon" else 0.0
    else:
        residual = math.inf
        spread = 0.0
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    if inverse is None:
        finite_outline, convex, visible, short = False, False, 0.0, 0.0
    else:
        projected = apply_projective(inverse, corners)
        finite_outline = bool(np.isfinite(projected).all())
        convex = finite_outline and convex_quad(projected)
        visible = visible_fraction(inverse) if finite_outline else 0.0
        pixels = projected * np.array([shape[1], shape[0]], dtype=np.float64)
        pair_a, pair_b = quad_edge_lengths(pixels)
        short = float(min(pair_a, pair_b)) if finite_outline else 0.0
    quality = RegistrationQuality(
        inliers=count,
        inlier_ratio=float(ratio),
        residual=float(residual if math.isfinite(residual) else 1e9),
        spread=float(min(1.0, max(0.0, spread))),
        visible=float(visible),
        page_short_side_px=short,
    )
    return quality, finite_outline, convex


def _choose(capture, attempts, params, applied, versions, started, budget: Budget, method_name: str, cache: ReferenceCache) -> AlignResult:
    ranked = sorted(attempts, key=lambda item: (-item.score_value, item.pin.side_name, item.pin.form_id))
    scores = [_side_score(item) for item in ranked]
    echo_params = _param_echo(params, applied, attempts)
    usable = [item for item in ranked if item.transform is not None and item.status != Status.FAILED]
    if not usable:
        winner = ranked[0]
        echo_params["margin"] = None
        return _finish(winner.status, winner.reasons, None, None, scores, params, applied, versions, started, echo_params, None)
    winner = usable[0]
    margin = 1.0 if len(usable) == 1 else float(winner.score_value - usable[1].score_value)
    echo_params["margin"] = margin
    min_margin = float(winner.thresholds_dump["min_margin"])
    if len(usable) > 1 and margin < min_margin:
        return _finish(
            Status.FAILED,
            [code(AlignReason.AMBIGUOUS_TARGET)],
            None,
            None,
            scores,
            params,
            applied,
            versions,
            started,
            echo_params,
            None,
        )
    budget.check()
    width = winner.pin.side.working_resolution.width
    height = winner.pin.side.working_resolution.height
    pixels, mask = normalize_to_form(capture.pixels, width, height, winner.transform)
    budget.check()
    prepared = cache.get(winner.pin.side.reference.image, params.nfeatures, params.work_long_side, (width, height))
    refinements = _refine(pixels, mask, prepared.rgb, winner.pin.side)
    registration = Registration(
        form_id=winner.pin.form_id,
        version=winner.pin.version,
        content_hash=winner.pin.content_hash,
        side=winner.pin.side_name,
        status=winner.status,
        reasons=winner.reasons,
        scores=scores,
        margin=margin,
        transform=winner.transform,
        quality=winner.quality,
        method=method_name,
    )
    page = RectifiedPage(
        pixels=pixels,
        mask=mask,
        registration=registration,
        refinements=refinements,
        width=width,
        height=height,
    )
    return _finish(winner.status, winner.reasons, registration, page, scores, params, applied, versions, started, echo_params, None)


def _refine(pixels, mask, reference_rgb, side: Side) -> dict[str, LocalOffset]:
    import cv2

    found: dict[str, LocalOffset] = {}
    for region in side.regions:
        if not region.refine:
            continue
        crop, crop_mask, _coverage = take_crop(pixels, mask, region.geometry)
        blank = take_crop(reference_rgb, np.full(reference_rgb.shape[:2], 255, np.uint8), region.geometry)[0]
        if crop.size == 0 or blank.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
            found[region.id] = LocalOffset(dx=0.0, dy=0.0, confidence=0.0)
            continue
        blank = cv2.resize(np.ascontiguousarray(blank), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_AREA)
        photo = np.array(crop, copy=True)
        invalid = crop_mask == 0
        if np.any(invalid):
            photo[invalid] = blank[invalid]
        blank_gray = cv2.cvtColor(blank, cv2.COLOR_RGB2GRAY).astype(np.float32)
        photo_gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).astype(np.float32)
        shift, response = cv2.phaseCorrelate(blank_gray, photo_gray)
        dx = float(np.clip(shift[0] / crop.shape[1] * region.geometry.width, -region.geometry.width, region.geometry.width))
        dy = float(np.clip(shift[1] / crop.shape[0] * region.geometry.height, -region.geometry.height, region.geometry.height))
        confidence = float(np.clip(response, 0.0, 1.0)) if np.isfinite(response) else 0.0
        if not np.isfinite(dx) or not np.isfinite(dy):
            dx, dy, confidence = 0.0, 0.0, 0.0
        found[region.id] = LocalOffset(dx=dx, dy=dy, confidence=confidence)
    return found


def _homography(capture_points, form_points, ransac):
    import cv2

    if len(capture_points) < 4:
        return None, None
    with _HOMOGRAPHY:
        cv2.setRNGSeed(0)
        matrix, mask = cv2.findHomography(
            capture_points.astype(np.float32),
            form_points.astype(np.float32),
            cv2.RANSAC,
            float(ransac),
        )
    if matrix is None or mask is None:
        return None, None
    return matrix, mask.reshape(-1).astype(bool)


def _detect(small, mask, prepared: PreparedReference, nfeatures: int, ratio: float, min_matches: int):
    import cv2

    def match(use_mask):
        orb = cv2.ORB_create(nfeatures)
        keys, desc = orb.detectAndCompute(small, use_mask)
        if desc is None or keys is None or prepared.descriptors is None:
            return None
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        try:
            pairs = matcher.knnMatch(desc, prepared.descriptors, k=2)
        except cv2.error:
            return None
        good = []
        for pair in pairs:
            if len(pair) < 2:
                continue
            first, second = pair
            if first.distance < ratio * second.distance:
                good.append(first)
        good.sort(key=lambda item: (item.queryIdx, item.trainIdx, item.distance))
        if len(good) < min_matches:
            return None
        capture_pts = np.array([keys[item.queryIdx].pt for item in good], dtype=np.float64)
        reference_pts = prepared.points[[item.trainIdx for item in good]]
        return capture_pts, reference_pts

    if mask is not None:
        matched = match(mask)
        if matched is not None:
            return matched, True
    matched = match(None)
    if matched is not None:
        return matched, False
    return None


def _prior_mask(shape, location: CardLocation | None) -> np.ndarray | None:
    import cv2

    if location is None or not location.found:
        return None
    height, width = shape[:2]
    mask = np.zeros((height, width), np.uint8)
    points = np.asarray(location.corners, dtype=np.float64)
    if points.shape != (4, 2):
        return None
    points[:, 0] *= width
    points[:, 1] *= height
    cv2.fillPoly(mask, [np.round(points).astype(np.int32).reshape(-1, 1, 2)], 255)
    return mask


def _side_score(item: _Attempt) -> SideScore:
    return SideScore(
        form_id=item.pin.form_id,
        version=item.pin.version,
        content_hash=item.pin.content_hash,
        side=item.pin.side_name,
        score=float(item.score_value),
        status=item.status,
        reasons=list(item.reasons),
        quality=item.quality,
    )


def _param_echo(params, applied, attempts: list[_Attempt]) -> dict:
    names = list(applied)
    for item in attempts:
        names.extend(item.override_names)
    payload = echo(params, names)
    payload["alignment"] = {f"{item.pin.form_id}/{item.pin.side_name}": item.thresholds_dump for item in attempts}
    return payload


def _versions(method_name: str) -> dict[str, str]:
    import cv2

    return {
        "contract": CONTRACT_VERSION,
        "align": ALIGN_VERSION,
        "align.method": method_name,
        "opencv": cv2.__version__,
    }


def _finish(status, reasons, registration, page, scores, params, applied, versions, started, effective, detail) -> AlignResult:
    if status == Status.FAILED:
        page = None
    if effective is None or "override_names" not in effective:
        effective = _param_echo(params, applied, [])
    stage = StageReport(
        stage="align",
        status=status,
        reasons=reasons,
        quality={
            "margin": effective.get("margin"),
            "inliers": None if registration is None else registration.quality.inliers,
            "inlier_ratio": None if registration is None else registration.quality.inlier_ratio,
            "residual": None if registration is None else registration.quality.residual,
            "spread": None if registration is None else registration.quality.spread,
            "visible": None if registration is None else registration.quality.visible,
            "scores": [
                {"form_id": item.form_id, "side": item.side, "score": item.score, "status": item.status.value, "reasons": item.reasons}
                for item in scores
            ],
        },
        method=versions.get("align.method"),
        component_versions=versions,
        effective_params=effective,
        duration_s=time.perf_counter() - started,
        detail=detail,
    )
    return AlignResult(
        status=status,
        reasons=list(reasons),
        registration=None if page is None else registration,
        page=page,
        scores=scores,
        stage=stage,
    )
