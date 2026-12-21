"""Checkbox interpreter.

Each box is scored from its own crop. The model package supplies the input
spec, the context margin, the calibration to P(marked), and the uncertainty
band. This stage does not look at the original photo and does not write the raster.
"""

from __future__ import annotations

import time

import numpy as np

from dd1380.contract.address import group_address, region_address
from dd1380.contract.budget import Budget, StageTimeout
from dd1380.contract.definition import CheckboxRegion, Group
from dd1380.contract.geometry import Rect
from dd1380.contract.judge import failed_reading, judge_checkbox, judge_interpreter
from dd1380.readers.checkbox import Classifier, ModelManifest, calibrate, with_overrides
from dd1380.contract.params import checkbox_manifest_picks, checkbox_params, echo
from dd1380.image.raster import check_rectified, measure_crop, rect_bounds, take_crop
from dd1380.contract.reasons import Status
from dd1380.contract.results import CheckboxStageResult, GroupSummary, Reading, RectifiedPage, StageReport
from dd1380.contract.version import CHECKBOX_VERSION, CONTRACT_VERSION


def interpret_checkboxes(
    page: RectifiedPage,
    regions: list[CheckboxRegion],
    groups: list[Group],
    classifier: Classifier | None,
    overrides: dict | None = None,
    side: str | None = None,
) -> CheckboxStageResult:
    overrides = overrides or {}
    side_name = side or page.registration.side
    params, param_names = checkbox_params(overrides)
    started = time.perf_counter()
    ordered = sorted(regions, key=lambda region: region.id)
    manifest, manifest_names = _manifest(classifier, overrides)
    try:
        check_rectified(page)
        if ordered and classifier is None:
            raise RuntimeError("No classifier package was provided.")
        readings = _read(page, ordered, side_name, classifier, manifest, params, Budget(params.time_budget_s))
        status, reasons = judge_interpreter(True, False, list(readings.values()))
        detail = None
    except StageTimeout as exc:
        readings = {region_address(side_name, region.id): failed_reading(region_address(side_name, region.id), "checkbox", "timeout") for region in ordered}
        status, reasons = judge_interpreter(False, True, list(readings.values()))
        detail = str(exc)
    except Exception as exc:
        readings = {region_address(side_name, region.id): failed_reading(region_address(side_name, region.id), "checkbox", str(exc)) for region in ordered}
        status, reasons = judge_interpreter(False, False, list(readings.values()))
        detail = str(exc)
    by_id = {region.id: readings[region_address(side_name, region.id)] for region in ordered}
    summaries = _groups(side_name, groups, by_id)
    versions = {
        "contract": CONTRACT_VERSION,
        "checkbox": CHECKBOX_VERSION,
        "checkbox.model": "none" if manifest is None else f"{manifest.id}@{manifest.version}",
    }
    effective = echo(params, param_names)
    if manifest is not None:
        effective["model"] = manifest.model_dump(mode="json")
    effective["override_names"] = param_names + manifest_names
    stage = StageReport(
        stage="checkbox",
        status=status,
        reasons=reasons,
        quality={"readings": len(readings), "failed": sum(item.status == Status.FAILED for item in readings.values())},
        method=None if manifest is None else manifest.id,
        component_versions=versions,
        effective_params=effective,
        duration_s=time.perf_counter() - started,
        detail=detail,
    )
    return CheckboxStageResult(status=status, reasons=reasons, readings=readings, groups=summaries, stage=stage)


def _read(page, regions, side_name, classifier: Classifier | None, manifest: ModelManifest | None, params, budget: Budget) -> dict[str, Reading]:
    budget.check()
    if not regions:
        return {}
    assert classifier is not None and manifest is not None
    prepared: list[tuple[CheckboxRegion, np.ndarray | None, dict]] = []
    batch = []
    indexes = []
    for region in regions:
        budget.check()
        evidence, crop = _prepare_crop(page, region.geometry, manifest, params)
        prepared.append((region, crop, evidence))
        if crop is not None:
            indexes.append(len(prepared) - 1)
            batch.append(_model_input(crop, manifest))
    scores = np.zeros((0,), np.float64)
    if batch:
        budget.check()
        stacked = np.stack(batch)
        raw = np.asarray(classifier.score_batch(stacked), dtype=np.float64).reshape(-1)
        if raw.shape[0] != len(batch):
            raise RuntimeError("Classifier returned a different number of scores than crops.")
        scores = raw
    budget.check()
    raw_by_index = {index: float(scores[position]) for position, index in enumerate(indexes)}
    readings: dict[str, Reading] = {}
    for position, (region, _crop, evidence) in enumerate(prepared):
        address = region_address(side_name, region.id)
        raw = raw_by_index.get(position)
        calibrated = None if raw is None else calibrate(raw, manifest)
        poor = bool(evidence.pop("poor_image"))
        status, reason, value = judge_checkbox(
            score=calibrated,
            coverage=float(evidence["coverage"]),
            min_coverage=manifest.min_coverage,
            uncertainty_low=manifest.uncertainty_low,
            uncertainty_high=manifest.uncertainty_high,
            decision_threshold=manifest.decision_threshold,
            poor_image=poor,
        )
        evidence["raw_score"] = raw
        readings[address] = Reading(
            address=address,
            kind="checkbox",
            status=status,
            reason=reason,
            value=value,
            score=calibrated,
            evidence=evidence,
        )
    return readings


def _prepare_crop(page: RectifiedPage, rect: Rect, manifest: ModelManifest, params) -> tuple[dict, np.ndarray | None]:
    crop, crop_mask, coverage = take_crop(page.pixels, page.mask, rect)
    evidence: dict = {"coverage": float(coverage), "sharpness": 0.0, "glare": 0.0, "contrast": 0.0}
    if crop.size == 0:
        evidence["poor_image"] = False
        return evidence, None
    measured = measure_crop(crop, crop_mask > 0, params.glare_saturation, params.glare_value)
    if measured is not None:
        evidence["sharpness"], evidence["contrast"], evidence["glare"] = measured
    poor = (
        evidence["sharpness"] < manifest.min_sharpness
        or evidence["glare"] > manifest.max_glare
        or evidence["contrast"] < manifest.min_contrast
    )
    evidence["poor_image"] = bool(poor and coverage >= manifest.min_coverage)
    expanded = _expanded(page.pixels, page.mask, rect, manifest.context_margin)
    return evidence, expanded


def _expanded(pixels: np.ndarray, mask: np.ndarray, rect: Rect, margin: float) -> np.ndarray | None:
    height, width = pixels.shape[:2]
    x0, y0, x1, y1 = rect_bounds(rect, width, height)
    if x1 <= x0 or y1 <= y0:
        return None
    pad_x = int(round(margin * (x1 - x0)))
    pad_y = int(round(margin * (y1 - y0)))
    ex0, ey0, ex1, ey1 = x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y
    canvas = np.zeros((ey1 - ey0, ex1 - ex0, 3), np.uint8)
    canvas_mask = np.zeros((ey1 - ey0, ex1 - ex0), np.uint8)
    sx0, sy0 = max(0, ex0), max(0, ey0)
    sx1, sy1 = min(width, ex1), min(height, ey1)
    if sx1 <= sx0 or sy1 <= sy0:
        return None
    canvas[sy0 - ey0 : sy1 - ey0, sx0 - ex0 : sx1 - ex0] = pixels[sy0:sy1, sx0:sx1]
    canvas_mask[sy0 - ey0 : sy1 - ey0, sx0 - ex0 : sx1 - ex0] = mask[sy0:sy1, sx0:sx1]
    valid = canvas_mask > 0
    if not np.any(valid):
        return None
    median = np.median(canvas[valid], axis=0).astype(np.uint8)
    canvas[~valid] = median
    return canvas


def _model_input(crop: np.ndarray, manifest: ModelManifest) -> np.ndarray:
    import cv2

    spec = manifest.input
    shrinking = crop.shape[0] >= spec.height and crop.shape[1] >= spec.width
    resized = cv2.resize(crop, (spec.width, spec.height), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
    if spec.channels == 1:
        array = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if spec.scaling == "unit":
            array /= np.float32(255.0)
        return array.reshape(spec.height, spec.width, 1)
    array = resized.astype(np.float32)
    if spec.scaling == "unit":
        array /= np.float32(255.0)
    return array


def _groups(side_name: str, groups: list[Group], readings: dict[str, Reading]) -> dict[str, GroupSummary]:
    summaries: dict[str, GroupSummary] = {}
    for group in groups:
        marked: list[str] = []
        complete = True
        for member in group.members:
            reading = readings.get(member)
            if reading is None or reading.value is None:
                complete = False
                continue
            if reading.value:
                marked.append(member)
        summaries[group_address(side_name, group.id)] = GroupSummary(
            address=group_address(side_name, group.id),
            marked=sorted(marked),
            complete=complete,
            conflict=bool(group.exclusive and len(marked) > 1),
        )
    return summaries


def _manifest(classifier: Classifier | None, overrides: dict) -> tuple[ModelManifest | None, list[str]]:
    if classifier is None:
        return None, []
    picked = checkbox_manifest_picks(overrides)
    return with_overrides(classifier.manifest, picked), sorted(f"checkbox.{key}" for key in picked)
