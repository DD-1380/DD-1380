"""Status decisions. These functions are the contract: measurements come from elsewhere."""

from __future__ import annotations

import math

from dd1380.contract.definition import AlignmentThresholds, DiagramThresholds, MarkRule
from dd1380.contract.reasons import (
    AlignReason,
    CheckboxReason,
    DiagramReason,
    TextReason,
    InterpreterStageReason,
    PageReason,
    Status,
    code,
)
from dd1380.contract.results import Reading, StageReport
from dd1380.contract.version import CONTRACT_VERSION


def judge_alignment(
    *,
    inliers: int,
    inlier_ratio: float,
    residual: float,
    spread: float,
    visible: float,
    page_short_side_px: float,
    convex: bool,
    finite_outline: bool,
    thresholds: AlignmentThresholds,
) -> tuple[Status, list[str]]:
    """Hard failures end the registration. A usable but flagged fit is degraded."""

    failed: list[str] = []
    if (
        inliers < thresholds.min_inliers
        or inlier_ratio < thresholds.min_inlier_ratio
        or spread < thresholds.min_spread
        or residual > thresholds.max_residual
    ):
        failed.append(code(AlignReason.NO_MATCH))
    if not convex or not finite_outline or visible < thresholds.min_visible:
        failed.append(code(AlignReason.IMPLAUSIBLE_GEOMETRY))
    if failed:
        return Status.FAILED, failed

    degraded: list[str] = []
    if (
        inlier_ratio < thresholds.ok_inlier_ratio
        or residual > thresholds.ok_residual
        or spread < thresholds.ok_spread
    ):
        degraded.append(code(AlignReason.MARGINAL_FIT))
    if visible < thresholds.ok_visible:
        degraded.append(code(AlignReason.PARTIAL_CARD))
    if page_short_side_px < thresholds.min_page_pixels:
        degraded.append(code(AlignReason.LOW_RESOLUTION))
    if degraded:
        return Status.DEGRADED, degraded
    return Status.OK, [code(AlignReason.OK)]


def judge_checkbox(
    *,
    score: float | None,
    coverage: float,
    min_coverage: float,
    uncertainty_low: float,
    uncertainty_high: float,
    decision_threshold: float,
    poor_image: bool,
) -> tuple[Status, str, bool | None]:
    """Value is absent when the reading failed. A degraded reading keeps its best guess."""

    if coverage < min_coverage:
        return Status.FAILED, code(CheckboxReason.OUT_OF_FRAME), None
    if score is None:
        return Status.FAILED, code(CheckboxReason.STAGE_FAILED), None
    value = bool(score >= decision_threshold)
    if poor_image:
        return Status.DEGRADED, code(CheckboxReason.POOR_IMAGE), value
    if uncertainty_low <= score <= uncertainty_high:
        return Status.DEGRADED, code(CheckboxReason.LOW_CONFIDENCE), value
    return Status.OK, code(CheckboxReason.OK), value


def _limb(share: float, minimum: float, gain: float) -> float:
    if minimum <= 0:
        return 1.0 if share > 0 else 0.0
    raw = 1.0 / (1.0 + math.exp(-gain * (share / minimum - 1.0)))
    if share >= minimum:
        return max(0.5, raw)
    return min(math.nextafter(0.5, 0.0), raw)


def diagram_score(
    zone_share: float,
    stroke_share: float,
    thresholds: DiagramThresholds,
    gain: float,
) -> float:
    """Probability the zone is marked. 0.5 sits on the declared share boundary."""

    zone_p = _limb(zone_share, thresholds.min_zone_ink_share, gain)
    stroke_p = _limb(stroke_share, thresholds.min_stroke_ink_share, gain)
    rule: MarkRule = thresholds.mark_rule
    if rule == "zone_share":
        return zone_p
    if rule == "stroke_share":
        return stroke_p
    if rule == "either":
        return max(zone_p, stroke_p)
    return min(zone_p, stroke_p)


def judge_zone(
    *,
    score: float | None,
    coverage: float,
    thresholds: DiagramThresholds,
    poor_image: bool,
    noisy: bool,
    poor_registration: bool,
) -> tuple[Status, str, bool | None]:
    if coverage < thresholds.min_coverage:
        return Status.FAILED, code(DiagramReason.OUT_OF_FRAME), None
    if score is None:
        return Status.FAILED, code(DiagramReason.STAGE_FAILED), None
    value = bool(score >= thresholds.decision_threshold)
    if poor_image:
        return Status.DEGRADED, code(DiagramReason.POOR_IMAGE), value
    if noisy:
        return Status.DEGRADED, code(DiagramReason.NOISY), value
    if poor_registration:
        return Status.DEGRADED, code(DiagramReason.POOR_REGISTRATION), value
    if thresholds.uncertainty_low <= score <= thresholds.uncertainty_high:
        return Status.DEGRADED, code(DiagramReason.LOW_CONFIDENCE), value
    return Status.OK, code(DiagramReason.OK), value


def judge_text(
    *,
    coverage: float,
    min_coverage: float,
    score: float | None,
    reports_confidence: bool,
    poor_image: bool,
    text: str,
    uncertainty_low: float,
    uncertainty_high: float,
) -> tuple[Status, str, str | None]:
    """A text reading's value is the string that was read. A failed reading has no value.

    An empty string is a real reading: the field was read and it is blank.
    A model that does not report confidence is not marked low-confidence for that.
    A reported score at or below the top of the uncertainty band is not confident:
    the low scores are the ones that come back as unrelated text.
    """

    if coverage < min_coverage:
        return Status.FAILED, code(TextReason.OUT_OF_FRAME), None
    if poor_image:
        return Status.DEGRADED, code(TextReason.POOR_IMAGE), text
    confident_above = uncertainty_high if uncertainty_low <= uncertainty_high else uncertainty_low
    if reports_confidence and score is not None and score <= confident_above:
        return Status.DEGRADED, code(TextReason.LOW_CONFIDENCE), text
    return Status.OK, code(TextReason.OK), text


def failed_reading(address: str, kind: str, cause: str) -> Reading:
    """A stage that did not finish still owes one reading per region, and the reading says why."""

    reasons = {
        "checkbox": CheckboxReason.STAGE_FAILED,
        "diagram": DiagramReason.STAGE_FAILED,
        "text": TextReason.STAGE_FAILED,
    }
    return Reading(
        address=address,
        kind=kind,  # type: ignore[arg-type]
        status=Status.FAILED,
        reason=code(reasons.get(kind, CheckboxReason.STAGE_FAILED)),
        value=None,
        score=None,
        evidence={"cause": cause},
        contract_version=CONTRACT_VERSION,
    )


def judge_interpreter(ran: bool, timed_out: bool, readings: list[Reading]) -> tuple[Status, list[str]]:
    """A stage that could not run is failed. Degraded readings are findings, not a stage failure.

    A stage that ran and produced a failed reading is degraded.
    """

    if timed_out:
        return Status.FAILED, [code(InterpreterStageReason.TIMEOUT)]
    if not ran:
        return Status.FAILED, [code(InterpreterStageReason.STAGE_FAILED)]
    if any(reading.status == Status.FAILED for reading in readings):
        return Status.DEGRADED, [code(InterpreterStageReason.READING_FAILED)]
    return Status.OK, [code(InterpreterStageReason.OK)]


def judge_page(
    scan_stage: StageReport | None,
    align_stage: StageReport | None,
    have_page: bool,
    interpreters: list[StageReport],
) -> tuple[Status, list[str]]:
    """Scan, other than an undecodable or timed-out capture, does not change page status.

    Low resolution is an align finding. It does not, by itself, degrade the page.
    """

    if not have_page:
        if scan_stage is not None and scan_stage.status == Status.FAILED:
            reasons = [reason for reason in scan_stage.reasons if reason in {PageReason.UNDECODABLE, PageReason.TIMEOUT}]
            return Status.FAILED, reasons or [code(PageReason.UNDECODABLE)]
        if align_stage is None:
            return Status.FAILED, [code(PageReason.NO_MATCH)]
        reasons = [
            reason
            for reason in align_stage.reasons
            if reason
            in {
                PageReason.NO_MATCH,
                PageReason.AMBIGUOUS_TARGET,
                PageReason.IMPLAUSIBLE_GEOMETRY,
                PageReason.TIMEOUT,
            }
        ]
        return Status.FAILED, reasons or [code(PageReason.NO_MATCH)]

    reasons: list[str] = []
    if align_stage is not None:
        if PageReason.MARGINAL_FIT in align_stage.reasons:
            reasons.append(code(PageReason.MARGINAL_FIT))
        if PageReason.PARTIAL_CARD in align_stage.reasons:
            reasons.append(code(PageReason.PARTIAL_CARD))
    for stage in interpreters:
        if stage.status == Status.FAILED:
            reasons.append(code(PageReason.INTERPRETER_FAILED))
        elif stage.status == Status.DEGRADED:
            reasons.append(code(PageReason.INTERPRETER_DEGRADED))
    if reasons:
        return Status.DEGRADED, list(dict.fromkeys(reasons))
    return Status.OK, [code(PageReason.OK)]


def diagram_summary(zone_ids: list[str], readings: dict[str, Reading]) -> tuple[list[str], bool, bool | None]:
    """`any_marked` is false only when every zone has a value and none is marked."""

    values = [readings[zone].value for zone in zone_ids]
    marked = [zone for zone in zone_ids if readings[zone].value is True]
    complete = all(value is not None for value in values)
    if any(value is True for value in values):
        return marked, complete, True
    if complete:
        return marked, True, False
    return marked, False, None
