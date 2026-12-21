"""One page: scan, align, then the interpreters together.

A failed registration produces no readings. A page that has a rectified raster
has one reading for every checkbox, and, when a reader was supplied, every
diagram zone and every text region. Regions with no reader stay unhandled.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from dd1380.contract.address import region_address, zone_address
from dd1380.stages.align import PinnedSide, align
from dd1380.pipeline.artifacts import ArtifactStore
from dd1380.stages.checkbox import interpret_checkboxes
from dd1380.pipeline.assemble import review
from dd1380.contract.definition import DiagramRegion, TextRegion
from dd1380.form.seat import seat_shift
from dd1380.stages.diagram import interpret_diagrams
from dd1380.contract.hashing import sha256_bytes
from dd1380.contract.judge import failed_reading, judge_page
from dd1380.readers.checkbox import Classifier
from dd1380.readers.diagram import DiagramReader
from dd1380.contract.params import orb_params
from dd1380.contract.reasons import InterpreterStageReason, Status, code
from dd1380.image.reference import ReferenceCache
from dd1380.contract.results import (
    CheckboxStageResult,
    DiagramStageResult,
    PageIdentity,
    PageResult,
    Pin,
    Reading,
    RectifiedPage,
    StageReport,
    TextStageResult,
    Unhandled,
)
from dd1380.scripting.hooks import Hooks
from dd1380.stages.scan import scan
from dd1380.stages.text import interpret_text
from dd1380.readers.text import TextReader

StageCallback = Callable[[StageReport], None]


def run_page(
    data: bytes,
    pins: list[PinnedSide],
    *,
    artifacts: ArtifactStore,
    classifier: Classifier | None = None,
    text_reader: TextReader | None = None,
    diagram_reader: DiagramReader | None = None,
    overrides: dict | None = None,
    job_id: str | None = None,
    on_stage: StageCallback | None = None,
    cache: ReferenceCache | None = None,
    hooks: Hooks | None = None,
) -> PageResult:
    """Scan, align, and interpret one page, with script hooks around the page and each stage."""

    hooks = hooks or Hooks()
    job_id = job_id or str(uuid.uuid4())
    overrides = dict(overrides or {})
    hooks.before_page(job_id, capture_hash=sha256_bytes(data), pins=pins, overrides=overrides)
    page = _run_page(
        data,
        pins,
        artifacts=artifacts,
        classifier=classifier,
        text_reader=text_reader,
        diagram_reader=diagram_reader,
        overrides=overrides,
        job_id=job_id,
        on_stage=on_stage,
        cache=cache,
        hooks=hooks,
    )
    return hooks.after_page(page)


def _run_page(
    data: bytes,
    pins: list[PinnedSide],
    *,
    artifacts: ArtifactStore,
    classifier: Classifier | None,
    text_reader: TextReader | None,
    diagram_reader: DiagramReader | None,
    overrides: dict,
    job_id: str,
    on_stage: StageCallback | None,
    cache: ReferenceCache | None,
    hooks: Hooks,
) -> PageResult:
    cache = cache or ReferenceCache()
    stages: dict[str, StageReport] = {}
    identity = PageIdentity(
        job_id=job_id,
        capture_hash=sha256_bytes(data),
        pins=[
            Pin(form_id=pin.form_id, version=pin.version, content_hash=pin.content_hash, side=pin.side_name)
            for pin in pins
        ],
    )

    def report(stage: StageReport) -> None:
        stages[stage.stage] = stage
        if on_stage is not None:
            on_stage(stage)

    aspects = [pin.side.reference.aspect_ratio for pin in pins]
    scanned = hooks.run_stage(
        "scan", lambda ov: scan(data, aspects, ov), overrides, job_id=job_id, info={"size": len(data)}
    )
    report(scanned.stage)
    if scanned.capture is None or scanned.status == Status.FAILED:
        return _assemble(identity, stages)

    aligned = hooks.run_stage(
        "align",
        lambda ov: align(scanned.capture, pins, scanned.location, ov, cache),
        overrides,
        job_id=job_id,
        info={"sides": [pin.side_name for pin in pins]},
    )
    report(aligned.stage)
    if aligned.page is None or aligned.registration is None:
        return _assemble(identity, stages)

    identity = identity.model_copy(
        update={
            "form_id": aligned.registration.form_id,
            "version": aligned.registration.version,
            "content_hash": aligned.registration.content_hash,
            "side": aligned.registration.side,
        }
    )
    chosen = next(
        pin
        for pin in pins
        if pin.form_id == aligned.registration.form_id
        and pin.side_name == aligned.registration.side
        and pin.content_hash == aligned.registration.content_hash
    )
    reference = _reference(cache, chosen, overrides)
    chosen = _seat(chosen, reference)
    checkbox_result, diagram_result, text_result = _interpret(
        aligned.page, chosen, reference, classifier, text_reader, diagram_reader, overrides, hooks, job_id
    )
    readings = dict(checkbox_result.readings)
    reported = {"checkbox": checkbox_result.stage}
    if diagram_result is not None:
        readings.update(diagram_result.readings)
        reported["diagram"] = diagram_result.stage
    if text_result is not None:
        readings.update(text_result.readings)
        reported["text"] = text_result.stage
    text_claimed = text_reader is not None
    _fill_missing(chosen, readings, reported, include_text=text_claimed, diagram_reader=diagram_reader)
    report(checkbox_result.stage)
    if diagram_result is not None:
        report(diagram_result.stage)
    if text_result is not None:
        report(text_result.stage)
    raster_ref = artifacts.put(aligned.page.pixels)
    mask_ref = artifacts.put(aligned.page.mask)
    return _assemble(
        identity,
        stages,
        registration=aligned.registration,
        page=aligned.page,
        readings=readings,
        groups=checkbox_result.groups,
        diagrams={} if diagram_result is None else diagram_result.diagrams,
        unhandled=_unhandled(chosen, include_text=text_claimed, diagram_reader=diagram_reader),
        raster_ref=raster_ref,
        mask_ref=mask_ref,
    )


def _interpret(page, pin, reference, classifier, text_reader, diagram_reader, overrides, hooks, job_id):
    side = pin.side_name
    checkboxes = [region for region in pin.side.regions if region.kind == "checkbox"]
    diagrams = [region for region in pin.side.regions if isinstance(region, DiagramRegion)]
    texts = [region for region in pin.side.regions if isinstance(region, TextRegion)]

    def hooked(name, run, regions, skipped):
        # The stages run side by side, so each edits its own copy of the overrides.
        result = hooks.run_stage(name, run, dict(overrides), job_id=job_id, side=side, info={"regions": len(regions)})
        return skipped() if result is None else result

    with ThreadPoolExecutor(max_workers=3) as pool:
        checkbox_future = pool.submit(
            hooked,
            "checkbox",
            lambda ov: interpret_checkboxes(page, checkboxes, list(pin.side.groups), classifier, ov, side),
            checkboxes,
            lambda: CheckboxStageResult(**_skipped("checkbox"), groups={}),
        )
        diagram_future = (
            pool.submit(
                hooked,
                "diagram",
                lambda ov: interpret_diagrams(page, diagrams, reference, diagram_reader, ov, side),
                diagrams,
                lambda: DiagramStageResult(**_skipped("diagram"), diagrams={}),
            )
            if diagram_reader is not None and diagrams
            else None
        )
        text_future = (
            pool.submit(
                hooked,
                "text",
                lambda ov: interpret_text(page, texts, text_reader, ov, side),
                texts,
                lambda: TextStageResult(**_skipped("text")),
            )
            if text_reader is not None and texts
            else None
        )
        return (
            checkbox_future.result(),
            None if diagram_future is None else diagram_future.result(),
            None if text_future is None else text_future.result(),
        )


def _skipped(name: str) -> dict:
    """What a stage a script skipped reports: failed, with no readings."""

    reasons = [code(InterpreterStageReason.STAGE_FAILED)]
    stage = StageReport(
        stage=name, status=Status.FAILED, reasons=reasons, duration_s=0.0, detail="skipped by script"
    )
    return {"status": Status.FAILED, "reasons": reasons, "readings": {}, "stage": stage}


def _seat(pin: PinnedSide, reference: np.ndarray) -> PinnedSide:
    """Move this side's boxes onto the blank. Only regions in the form are read."""

    height, width = reference.shape[:2]
    gray = reference.mean(axis=2) if reference.ndim == 3 else reference
    centers = [
        ((region.geometry.x + region.geometry.width / 2) * width, (region.geometry.y + region.geometry.height / 2) * height)
        for region in pin.side.regions
        if region.kind == "checkbox"
    ]
    blank = np.asarray(gray)
    shift = seat_shift(blank, centers)
    regions = []
    for region in pin.side.regions:
        geometry = region.geometry
        if shift is not None:
            top = shift.scale * geometry.y * height + shift.offset
            box_height = shift.scale * geometry.height * height
            y = min(max(top / height, 0.0), 1.0)
            height_unit = min(max(box_height / height, 1e-4), 1.0 - y)
            geometry = geometry.model_copy(update={"y": y, "height": height_unit})
        regions.append(region.model_copy(update={"geometry": geometry}))
    return PinnedSide(
        form_id=pin.form_id,
        version=pin.version,
        content_hash=pin.content_hash,
        side_name=pin.side_name,
        side=pin.side.model_copy(update={"regions": regions}),
    )


def _reference(cache: ReferenceCache, pin: PinnedSide, overrides: dict):
    params, _applied = orb_params(overrides)
    working = pin.side.working_resolution
    prepared = cache.get(pin.side.reference.image, params.nfeatures, params.work_long_side, (working.width, working.height))
    return prepared.rgb


def _unhandled(pin: PinnedSide, include_text: bool, diagram_reader=None) -> list[Unhandled]:
    claimed = {"checkbox"}
    if include_text:
        claimed.add("text")
    found: list[Unhandled] = []
    for region in pin.side.regions:
        if isinstance(region, DiagramRegion):
            if diagram_reader is None:
                for zone in region.zones:
                    found.append(Unhandled(address=zone_address(pin.side_name, region.id, zone.id), kind="diagram"))
            continue
        address = region_address(pin.side_name, region.id)
        if region.kind not in claimed:
            found.append(Unhandled(address=address, kind=region.kind))
    return found


def _fill_missing(
    pin: PinnedSide,
    readings: dict[str, Reading],
    stages: dict[str, StageReport],
    include_text: bool,
    diagram_reader=None,
) -> None:
    """Absence is not a blank reading. A region with no reading is failed."""

    missing_checkbox = False
    missing_diagram = False
    missing_text = False
    for region in pin.side.regions:
        if region.kind == "checkbox":
            address = region_address(pin.side_name, region.id)
            if address not in readings:
                readings[address] = failed_reading(address, "checkbox", "missing reading")
                missing_checkbox = True
        elif isinstance(region, DiagramRegion):
            if diagram_reader is None:
                continue
            for zone in region.zones:
                address = zone_address(pin.side_name, region.id, zone.id)
                if address not in readings:
                    readings[address] = failed_reading(address, "diagram", "missing reading")
                    missing_diagram = True
        elif include_text and region.kind == "text":
            address = region_address(pin.side_name, region.id)
            if address not in readings:
                readings[address] = failed_reading(address, "text", "missing reading")
                missing_text = True
    if missing_checkbox:
        _degrade(stages.get("checkbox"))
    if missing_diagram:
        _degrade(stages.get("diagram"))
    if missing_text:
        _degrade(stages.get("text"))


def _degrade(stage: StageReport | None) -> None:
    if stage is None or stage.status == Status.FAILED:
        return
    stage.status = Status.DEGRADED
    stage.reasons = [code(InterpreterStageReason.READING_FAILED)]


def _assemble(
    identity: PageIdentity,
    stages: dict[str, StageReport],
    *,
    registration=None,
    page: RectifiedPage | None = None,
    readings: dict | None = None,
    groups: dict | None = None,
    diagrams: dict | None = None,
    unhandled: list | None = None,
    raster_ref: str | None = None,
    mask_ref: str | None = None,
) -> PageResult:
    """A page without a rectified raster has no readings, whatever the caller passed."""

    status, reasons = judge_page(stages.get("scan"), stages.get("align"), page is not None, _interpreter_stages(stages))
    if page is None:
        readings, groups, diagrams, unhandled = {}, {}, {}, []
        registration = raster_ref = mask_ref = None
    readings, groups = readings or {}, groups or {}
    return PageResult(
        identity=identity,
        status=status,
        reasons=reasons,
        stages=dict(stages),
        readings=readings,
        groups=groups,
        diagrams=diagrams or {},
        unhandled=unhandled or [],
        review=review(stages, readings, groups),
        registration=registration,
        raster_ref=raster_ref,
        mask_ref=mask_ref,
    )


def _interpreter_stages(stages: dict[str, StageReport]) -> list[StageReport]:
    return [stage for name, stage in stages.items() if name in {"checkbox", "diagram", "text"}]
