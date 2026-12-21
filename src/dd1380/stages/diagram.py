"""Diagram interpreter.

The stage samples the rectified raster at the local offset Align already
measured and crops the blank. A reader measures the ink. This stage does not
register the diagram. The form-specific parts live on the region. Diagrams
with no reader are not read here.
"""

from __future__ import annotations

import time

import numpy as np

from dd1380.contract.address import region_address, zone_address
from dd1380.contract.budget import Budget, StageTimeout
from dd1380.contract.definition import DiagramRegion
from dd1380.contract.geometry import LocalOffset
from dd1380.contract.judge import diagram_score, diagram_summary, failed_reading, judge_interpreter, judge_zone
from dd1380.contract.params import diagram_method_params, echo, effective_diagram
from dd1380.image.raster import Undecodable, check_rectified, decode_rgb, rect_bounds, take_crop
from dd1380.contract.reasons import DiagramReason, Status, code
from dd1380.contract.results import DiagramOutput, DiagramStageResult, DiagramSummary, Reading, RectifiedPage, StageReport, Stroke
from dd1380.contract.version import CONTRACT_VERSION, DIAGRAM_VERSION
from dd1380.readers.diagram import DiagramReader, DiagramSample, DiagramZone


def interpret_diagrams(
    page: RectifiedPage,
    regions: list[DiagramRegion],
    reference_rgb: np.ndarray | None,
    reader: DiagramReader | None = None,
    overrides: dict | None = None,
    side: str | None = None,
) -> DiagramStageResult:
    overrides = overrides or {}
    side_name = side or page.registration.side
    method, method_names = diagram_method_params(overrides)
    started = time.perf_counter()
    ordered = sorted(regions, key=lambda region: region.id)
    try:
        check_rectified(page)
        if ordered and reader is None:
            raise RuntimeError("No diagram reader was provided.")
        budget = Budget(method.time_budget_s)
        readings, diagrams, applied = _read(page, ordered, reference_rgb, side_name, reader, method, overrides, budget)
        status, reasons = judge_interpreter(True, False, list(readings.values()))
        detail = None
    except StageTimeout as exc:
        readings = _failed(ordered, side_name, "timeout")
        diagrams = _empty_diagrams(ordered, side_name)
        applied = []
        status, reasons = judge_interpreter(False, True, list(readings.values()))
        detail = str(exc)
    except Exception as exc:
        readings = _failed(ordered, side_name, str(exc))
        diagrams = _empty_diagrams(ordered, side_name)
        applied = []
        status, reasons = judge_interpreter(False, False, list(readings.values()))
        detail = str(exc)
    effective = echo(method, method_names)
    effective["diagrams"] = applied
    effective["override_names"] = list(method_names) + [name for item in applied for name in item.get("override_names", [])]
    stage = StageReport(
        stage="diagram",
        status=status,
        reasons=reasons,
        quality={
            "diagrams": len(ordered),
            "marks": sum(len(item.marks) for item in diagrams.values()),
            "failed": sum(item.status == Status.FAILED for item in readings.values()),
        },
        method=None if reader is None else reader.manifest.id,
        component_versions={
            "contract": CONTRACT_VERSION,
            "diagram": DIAGRAM_VERSION,
            "diagram.method": "none" if reader is None else f"{reader.manifest.id}@{reader.manifest.version}",
        },
        effective_params=effective,
        duration_s=time.perf_counter() - started,
        detail=detail,
    )
    return DiagramStageResult(status=status, reasons=reasons, readings=readings, diagrams=diagrams, stage=stage)


def _read(page, regions, reference_rgb, side_name, reader: DiagramReader | None, method, overrides, budget: Budget):
    readings: dict[str, Reading] = {}
    diagrams: dict[str, DiagramOutput] = {}
    applied: list[dict] = []
    pending = []
    for region in regions:
        budget.check()
        thresholds, names = effective_diagram(side_name, region.id, region.thresholds, overrides)
        applied.append({"id": region.id, "thresholds": thresholds.model_dump(mode="json"), "override_names": names})
        address = region_address(side_name, region.id)
        _crop, _region_mask, coverage = take_crop(page.pixels, page.mask, region.geometry)
        if coverage < thresholds.min_coverage:
            for zone in region.zones:
                zone_id = zone_address(side_name, region.id, zone.id)
                readings[zone_id] = Reading(
                    address=zone_id,
                    kind="diagram",
                    status=Status.FAILED,
                    reason=code(DiagramReason.OUT_OF_FRAME),
                    value=None,
                    score=None,
                    evidence={"coverage": float(coverage), "zone_ink_share": None, "stroke_ink_share": None, "stroke_ids": []},
                )
            diagrams[address] = DiagramOutput(
                address=address,
                marks=[],
                summary=DiagramSummary(marked_zones=[], complete=False, any_marked=None),
                registration_residual=None,
            )
            continue
        photo, photo_mask = _sample(page, region)
        blank = _blank(region, reference_rgb, photo.shape[:2])
        pending.append((region, thresholds, coverage, photo, photo_mask, blank))
    if pending:
        assert reader is not None
        budget.check()
        guesses = reader.read_diagrams(
            [
                DiagramSample(
                    id=region.id,
                    photo=photo,
                    mask=photo_mask,
                    blank=blank,
                    geometry=region.geometry,
                    zones=tuple(DiagramZone(id=zone.id, polygon=zone.polygon) for zone in region.zones),
                    thresholds=thresholds,
                )
                for region, thresholds, coverage, photo, photo_mask, blank in pending
            ],
            method,
        )
        if len(guesses) != len(pending):
            raise RuntimeError("Diagram reader returned a different number of diagrams than crops.")
        budget.check()
        for (region, thresholds, coverage, _photo, _mask, _blank_image), guess in zip(pending, guesses, strict=True):
            readings.update(_judge(region, side_name, guess, coverage, thresholds, method.score_gain))
            zone_readings = {
                zone.id: readings[zone_address(side_name, region.id, zone.id)] for zone in region.zones
            }
            marked, complete, any_marked = diagram_summary([zone.id for zone in region.zones], zone_readings)
            diagrams[region_address(side_name, region.id)] = DiagramOutput(
                address=region_address(side_name, region.id),
                marks=[Stroke(id=stroke.id, polygon=stroke.polygon) for stroke in guess.strokes],
                summary=DiagramSummary(marked_zones=marked, complete=complete, any_marked=any_marked),
                registration_residual=guess.residual,
            )
    return readings, diagrams, applied


def _judge(region, side_name, guess, coverage, thresholds, gain) -> dict[str, Reading]:
    measured = {zone.id: zone for zone in guess.zones}
    flags = []
    if guess.poor_image:
        flags.append(code(DiagramReason.POOR_IMAGE))
    if guess.noisy:
        flags.append(code(DiagramReason.NOISY))
    poor_registration = guess.residual > thresholds.max_registration_residual
    if poor_registration:
        flags.append(code(DiagramReason.POOR_REGISTRATION))
    readings = {}
    for zone in region.zones:
        address = zone_address(side_name, region.id, zone.id)
        item = measured.get(zone.id)
        if item is None:
            readings[address] = failed_reading(address, "diagram", "missing zone")
            continue
        score = diagram_score(item.zone_ink_share, item.stroke_ink_share, thresholds, gain)
        status, reason, value = judge_zone(
            score=score,
            coverage=coverage,
            thresholds=thresholds,
            poor_image=guess.poor_image,
            noisy=guess.noisy,
            poor_registration=poor_registration,
        )
        readings[address] = Reading(
            address=address,
            kind="diagram",
            status=status,
            reason=reason,
            value=value,
            score=score,
            evidence={
                "coverage": float(coverage),
                "zone_ink_share": float(item.zone_ink_share),
                "stroke_ink_share": float(item.stroke_ink_share),
                "stroke_ids": list(item.stroke_ids),
                "flags": flags,
            },
        )
    return readings


def _sample(page: RectifiedPage, region: DiagramRegion) -> tuple[np.ndarray, np.ndarray]:
    """Read the diagram at Align's offset by an integer shift. No second interpolation."""

    image_h, image_w = page.pixels.shape[:2]
    x0, y0, x1, y1 = rect_bounds(region.geometry, image_w, image_h)
    out_h, out_w = max(0, y1 - y0), max(0, x1 - x0)
    canvas = np.zeros((out_h, out_w, 3), np.uint8)
    canvas_mask = np.zeros((out_h, out_w), np.uint8)
    if out_h == 0 or out_w == 0:
        return canvas, canvas_mask
    offset: LocalOffset | None = page.refinements.get(region.id)
    dx = 0
    dy = 0
    if offset is not None and region.geometry.width and region.geometry.height:
        dx = int(round(offset.dx / region.geometry.width * out_w))
        dy = int(round(offset.dy / region.geometry.height * out_h))
    src_x0, src_y0 = x0 + dx, y0 + dy
    copy_x0, copy_y0 = max(src_x0, 0), max(src_y0, 0)
    copy_x1, copy_y1 = min(src_x0 + out_w, image_w), min(src_y0 + out_h, image_h)
    if copy_x1 <= copy_x0 or copy_y1 <= copy_y0:
        return canvas, canvas_mask
    dest_x0, dest_y0 = copy_x0 - src_x0, copy_y0 - src_y0
    dest_x1 = dest_x0 + (copy_x1 - copy_x0)
    dest_y1 = dest_y0 + (copy_y1 - copy_y0)
    canvas[dest_y0:dest_y1, dest_x0:dest_x1] = page.pixels[copy_y0:copy_y1, copy_x0:copy_x1]
    canvas_mask[dest_y0:dest_y1, dest_x0:dest_x1] = page.mask[copy_y0:copy_y1, copy_x0:copy_x1]
    return canvas, canvas_mask


def _blank(region: DiagramRegion, reference_rgb: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    import cv2

    if region.template is not None:
        try:
            image, _fmt, _orientation, _detail = decode_rgb(region.template)
        except Undecodable as exc:
            raise RuntimeError(f"Diagram template does not decode: {exc}") from exc
    else:
        if reference_rgb is None:
            raise RuntimeError(f"Diagram {region.id} has no blank.")
        image = take_crop(reference_rgb, np.full(reference_rgb.shape[:2], 255, np.uint8), region.geometry)[0]
        if image.size == 0:
            raise RuntimeError(f"Diagram {region.id} blank is empty.")
    height, width = shape
    if image.shape[:2] != (height, width):
        image = cv2.resize(np.ascontiguousarray(image), (width, height), interpolation=cv2.INTER_AREA)
    return image


def _failed(regions: list[DiagramRegion], side_name: str, cause: str) -> dict[str, Reading]:
    readings: dict[str, Reading] = {}
    for region in regions:
        for zone in region.zones:
            address = zone_address(side_name, region.id, zone.id)
            readings[address] = failed_reading(address, "diagram", cause)
    return readings


def _empty_diagrams(regions: list[DiagramRegion], side_name: str) -> dict[str, DiagramOutput]:
    found = {}
    for region in regions:
        address = region_address(side_name, region.id)
        found[address] = DiagramOutput(
            address=address,
            marks=[],
            summary=DiagramSummary(marked_zones=[], complete=False, any_marked=None),
            registration_residual=None,
        )
    return found
