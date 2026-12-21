"""Contract decisions that do not need a photograph."""

from __future__ import annotations

import pytest

from dd1380.contract.address import region_address, zone_address
from dd1380.pipeline.assemble import combine_pages, review
from dd1380.contract.definition import DiagramThresholds, FormDefinition
from dd1380.form.diff import diff_definitions
from dd1380.form.locations import field_locations
from dd1380.contract.geometry import convex_quad, order_corners
from dd1380.contract.hashing import seal
from dd1380.contract.judge import (
    diagram_score,
    diagram_summary,
    judge_alignment,
    judge_checkbox,
    judge_interpreter,
    judge_page,
    judge_text,
    judge_zone,
)
from dd1380.contract.params import known_override
from dd1380.contract.reasons import Status
from dd1380.form.registry import Registry, RegistryError
from dd1380.contract.results import (
    GroupSummary,
    PageIdentity,
    PageResult,
    Reading,
    StageReport,
)
from dd1380.form.validate import validate


def _stage(name: str, status: Status, reasons: list[str]) -> StageReport:
    return StageReport(stage=name, status=status, reasons=reasons, duration_s=0.0)


def _reading(address: str, status: Status = Status.OK, reason: str = "ok", value: bool | None = False, score: float | None = 0.1) -> Reading:
    return Reading(address=address, kind="checkbox", status=status, reason=reason, value=value, score=score)


def _form(version: str = "1", regions: list | None = None, groups: list | None = None) -> dict:
    return {
        "form_id": "dd1380",
        "version": version,
        "sides": {
            "front": {
                "reference": {"aspect_ratio": 1.5, "image": b"blank"},
                "working_resolution": {"width": 150, "height": 100},
                "regions": regions
                if regions is not None
                else [
                    {
                        "id": "evac_urgent",
                        "kind": "checkbox",
                        "label": "Urgent",
                        "geometry": {"x": 0.1, "y": 0.1, "width": 0.05, "height": 0.04},
                    },
                    {
                        "id": "name",
                        "kind": "text",
                        "label": "Name",
                        "geometry": {"x": 0.1, "y": 0.2, "width": 0.4, "height": 0.05},
                    },
                ],
                "groups": groups
                if groups is not None
                else [{"id": "evac", "members": ["evac_urgent"], "exclusive": True}],
            }
        },
    }


def _prepare(_image, _aspect, _working):
    return []


def test_corners_start_nearest_the_origin_and_walk_clockwise():
    ordered = order_corners([(1, 1), (0, 0), (1, 0), (0, 1)])
    assert ordered.tolist() == [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    assert convex_quad(ordered)
    assert not convex_quad([[0, 0], [1, 1], [1, 0], [0, 1]])


def test_addresses_are_side_scoped():
    assert region_address("front", "evac_urgent") == "front/evac_urgent"
    assert zone_address("back", "wound", "head") == "back/wound/head"


def test_publish_returns_every_violation():
    raw = _form(
        regions=[
            {
                "id": "evac_urgent",
                "kind": "checkbox",
                "label": "Urgent",
                "geometry": {"x": 0.1, "y": 0.1, "width": 0.05, "height": 0.04},
            },
            {
                "id": "evac_urgent",
                "kind": "checkbox",
                "label": "Again",
                "geometry": {"x": 1.2, "y": 0.1, "width": 0.05, "height": 0.04},
            },
        ],
        groups=[{"id": "evac", "members": ["not_a_box"], "exclusive": True}],
    )
    _model, violations = validate(raw, _prepare)
    codes = {item.code for item in violations}
    assert {"duplicate_id", "geometry", "group_member"} <= codes


def test_body_view_is_not_a_side_name():
    raw = _form(
        regions=[
            {
                "id": "wound",
                "kind": "diagram",
                "label": "Wound",
                "view": "front",
                "geometry": {"x": 0.2, "y": 0.2, "width": 0.3, "height": 0.4},
                "zones": [{"id": "head", "polygon": [[0.25, 0.25], [0.4, 0.25], [0.4, 0.5]]}],
            }
        ],
        groups=[],
    )
    _model, violations = validate(raw, _prepare)
    assert violations
    assert all(item.code == "schema" for item in violations)


def test_zone_must_lie_inside_its_diagram():
    raw = _form(
        regions=[
            {
                "id": "wound",
                "kind": "diagram",
                "label": "Wound",
                "view": "anterior",
                "geometry": {"x": 0.5, "y": 0.5, "width": 0.2, "height": 0.2},
                "zones": [{"id": "head", "polygon": [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]]}],
            }
        ],
        groups=[],
    )
    _model, violations = validate(raw, _prepare)
    assert any(item.code == "geometry" and item.path.endswith("head") for item in violations)


def test_hash_is_derived_and_stable():
    model = FormDefinition.model_validate(_form())
    sealed = seal(model)
    again = seal(sealed)
    assert sealed.content_hash
    assert sealed.content_hash == again.content_hash
    moved = sealed.model_copy(
        update={
            "sides": {
                "front": sealed.sides["front"].model_copy(
                    update={
                        "regions": [
                            sealed.sides["front"].regions[0].model_copy(
                                update={"geometry": sealed.sides["front"].regions[0].geometry.model_copy(update={"x": 0.2})}
                            )
                        ]
                    }
                )
            }
        },
        deep=True,
    )
    assert seal(moved).content_hash != sealed.content_hash


def test_publish_is_immutable_and_activation_is_a_pointer():
    registry = Registry(prepare=_prepare)
    first = registry.publish(_form())
    assert first.accepted
    assert first.diff is not None and first.diff.previous_version is None
    again = registry.publish(_form())
    assert not again.accepted
    assert any(item.code == "immutable" for item in again.violations)
    with pytest.raises(RegistryError):
        registry.get("dd1380")
    registry.activate("dd1380", "1")
    pinned = registry.get("dd1380")
    assert pinned.version == "1"
    removed = _form(version="2", regions=[_form()["sides"]["front"]["regions"][1]], groups=[])
    refused = registry.publish(removed)
    assert not refused.accepted
    assert refused.breaking and refused.breaking[0].token == "region_removed:front:evac_urgent"
    assert any(item.code == "breaking" for item in refused.violations)
    accepted = registry.publish(removed, acknowledge=[item.token for item in refused.breaking])
    assert accepted.accepted
    registry.activate("dd1380", "2")
    assert pinned.version == "1"
    assert registry.get("dd1380").version == "2"
    registry.rollback("dd1380", "1")
    assert registry.get("dd1380").version == "1"


def test_kind_change_is_breaking():
    previous = FormDefinition.model_validate(_form())
    changed = FormDefinition.model_validate(
        _form(
            version="2",
            regions=[
                {
                    "id": "evac_urgent",
                    "kind": "text",
                    "label": "Urgent",
                    "geometry": {"x": 0.1, "y": 0.1, "width": 0.05, "height": 0.04},
                },
                {
                    "id": "name",
                    "kind": "text",
                    "label": "Name",
                    "geometry": {"x": 0.1, "y": 0.2, "width": 0.4, "height": 0.05},
                },
            ],
            groups=[],
        )
    )
    _diff, breaking = diff_definitions(previous, changed)
    assert [item.code for item in breaking] == ["kind_changed"]


def test_scan_advisory_does_not_decide_the_page():
    scan_stage = _stage("scan", Status.DEGRADED, ["card_not_found"])
    align_stage = _stage("align", Status.OK, ["ok"])
    status, reasons = judge_page(scan_stage, align_stage, True, [])
    assert status == Status.OK
    assert reasons == ["ok"]


def test_low_resolution_is_not_a_page_failure():
    align_stage = _stage("align", Status.DEGRADED, ["low_resolution"])
    status, reasons = judge_page(_stage("scan", Status.OK, ["ok"]), align_stage, True, [])
    assert status == Status.OK


def test_marginal_or_partial_or_interpreter_degrades_the_page():
    scan_stage = _stage("scan", Status.OK, ["ok"])
    marginal = _stage("align", Status.DEGRADED, ["marginal_fit", "low_resolution"])
    status, reasons = judge_page(scan_stage, marginal, True, [])
    assert status == Status.DEGRADED
    assert reasons == ["marginal_fit"]
    partial = _stage("align", Status.DEGRADED, ["partial_card"])
    status, reasons = judge_page(scan_stage, partial, True, [])
    assert reasons == ["partial_card"]
    interpreter = _stage("checkbox", Status.DEGRADED, ["reading_failed"])
    status, reasons = judge_page(scan_stage, _stage("align", Status.OK, ["ok"]), True, [interpreter])
    assert reasons == ["interpreter_degraded"]
    failed = _stage("diagram", Status.FAILED, ["stage_failed"])
    status, reasons = judge_page(scan_stage, _stage("align", Status.OK, ["ok"]), True, [failed])
    assert status == Status.DEGRADED
    assert reasons == ["interpreter_failed"]


def test_no_rectified_page_fails_and_keeps_the_align_reason():
    status, reasons = judge_page(
        _stage("scan", Status.OK, ["ok"]),
        _stage("align", Status.FAILED, ["ambiguous_target"]),
        False,
        [],
    )
    assert status == Status.FAILED
    assert reasons == ["ambiguous_target"]
    status, reasons = judge_page(_stage("scan", Status.FAILED, ["undecodable"]), None, False, [])
    assert status == Status.FAILED
    assert reasons == ["undecodable"]


def test_checkbox_failure_has_no_value_and_the_band_keeps_a_guess():
    status, reason, value = judge_checkbox(
        score=0.9,
        coverage=0.1,
        min_coverage=0.85,
        uncertainty_low=0.4,
        uncertainty_high=0.6,
        decision_threshold=0.5,
        poor_image=False,
    )
    assert (status, reason, value) == (Status.FAILED, "out_of_frame", None)
    status, reason, value = judge_checkbox(
        score=0.5,
        coverage=1.0,
        min_coverage=0.85,
        uncertainty_low=0.4,
        uncertainty_high=0.6,
        decision_threshold=0.5,
        poor_image=False,
    )
    assert status == Status.DEGRADED
    assert reason == "low_confidence"
    assert value is True


def test_degraded_readings_do_not_degrade_the_stage():
    degraded = _reading("front/evac_urgent", Status.DEGRADED, "low_confidence", True, 0.5)
    status, reasons = judge_interpreter(True, False, [degraded])
    assert status == Status.OK
    failed = _reading("front/evac_urgent", Status.FAILED, "out_of_frame", None, None)
    status, reasons = judge_interpreter(True, False, [failed])
    assert status == Status.DEGRADED
    assert reasons == ["reading_failed"]
    status, _reasons = judge_interpreter(False, True, [])
    assert status == Status.FAILED


def test_a_stroke_can_mark_a_zone_on_its_own_share():
    thresholds = DiagramThresholds(mark_rule="either")
    at_boundary = diagram_score(0.0, thresholds.min_stroke_ink_share, thresholds, 4.0)
    below = diagram_score(0.0, 0.0, thresholds, 4.0)
    assert at_boundary >= 0.5
    assert below < 0.5
    both = DiagramThresholds(mark_rule="both")
    assert diagram_score(both.min_zone_ink_share, 0.0, both, 4.0) < 0.5


def test_any_marked_is_false_only_when_complete():
    present = _reading("front/wound/head", value=False)
    missing = _reading("front/wound/chest", value=None, status=Status.FAILED, reason="out_of_frame", score=None)
    marked, complete, any_marked = diagram_summary(["head", "chest"], {"head": present, "chest": missing})
    assert (marked, complete, any_marked) == ([], False, None)
    clear = _reading("front/wound/chest", value=False)
    marked, complete, any_marked = diagram_summary(["head", "chest"], {"head": present, "chest": clear})
    assert (marked, complete, any_marked) == ([], True, False)
    hit = _reading("front/wound/head", value=True)
    marked, complete, any_marked = diagram_summary(["head", "chest"], {"head": hit, "chest": missing})
    assert any_marked is True
    assert complete is False


def test_zone_judgement_uses_the_diagram_thresholds():
    thresholds = DiagramThresholds()
    status, reason, value = judge_zone(
        score=0.8,
        coverage=1.0,
        thresholds=thresholds,
        poor_image=False,
        noisy=True,
        poor_registration=True,
    )
    assert (status, reason, value) == (Status.DEGRADED, "noisy", True)


def test_alignment_hard_failure_beats_a_marginal_flag():
    from dd1380.contract.definition import AlignmentThresholds

    status, reasons = judge_alignment(
        inliers=3,
        inlier_ratio=0.01,
        residual=0.2,
        spread=0.01,
        visible=0.0,
        page_short_side_px=10,
        convex=False,
        finite_outline=False,
        thresholds=AlignmentThresholds(),
    )
    assert status == Status.FAILED
    assert "no_match" in reasons
    assert "implausible_geometry" in reasons
    assert "low_resolution" not in reasons


def test_static_json_becomes_field_locations():
    document = {
        "blocks": [
            {
                "lines": [
                    {
                        "words": [
                            {"value": "TACTICAL", "geometry": [[0.0, 0.0], [0.2, 0.02]]},
                            {"value": "field_name", "geometry": [[0.1, 0.2], [0.5, 0.26]]},
                            {"value": "field_other", "geometry": [[0.1, 0.4], [0.3, 0.46]]},
                            {"value": "field_image_other", "geometry": [[0.4, 0.4], [0.46, 0.46]]},
                            {"value": "field_image_evac", "geometry": [[0.1, 0.1], [0.14, 0.14]]},
                        ]
                    }
                ]
            }
        ]
    }
    located = field_locations(document)
    by_id = {item["id"]: item for item in located}
    assert set(by_id) == {"name", "other", "image_other", "evac"}
    assert by_id["name"]["kind"] == "text"
    assert by_id["evac"]["kind"] == "checkbox"
    assert by_id["image_other"]["kind"] == "checkbox"
    assert by_id["name"]["geometry"] == {"x": 0.1, "y": 0.2, "width": 0.4, "height": 0.06}
    assert [item["id"] for item in located] == ["evac", "name", "other", "image_other"]


def test_text_reading_keeps_an_empty_field_and_drops_a_missed_one():
    status, reason, value = judge_text(
        coverage=1.0,
        min_coverage=0.85,
        score=0.9,
        reports_confidence=True,
        poor_image=False,
        text="",
        uncertainty_low=0.35,
        uncertainty_high=0.65,
    )
    assert (status, reason, value) == (Status.OK, "ok", "")
    status, reason, value = judge_text(
        coverage=1.0,
        min_coverage=0.85,
        score=0.2,
        reports_confidence=True,
        poor_image=False,
        text="Archived from the original",
        uncertainty_low=0.35,
        uncertainty_high=0.65,
    )
    assert status == Status.DEGRADED and reason == "low_confidence" and value == "Archived from the original"
    status, reason, value = judge_text(
        coverage=1.0,
        min_coverage=0.85,
        score=0.5,
        reports_confidence=True,
        poor_image=False,
        text="AB+",
        uncertainty_low=0.35,
        uncertainty_high=0.65,
    )
    assert status == Status.DEGRADED and reason == "low_confidence" and value == "AB+"
    status, reason, value = judge_text(
        coverage=0.2,
        min_coverage=0.85,
        score=0.99,
        reports_confidence=True,
        poor_image=False,
        text="AB+",
        uncertainty_low=0.35,
        uncertainty_high=0.65,
    )
    assert status == Status.FAILED and value is None
    status, _reason, value = judge_text(
        coverage=1.0,
        min_coverage=0.85,
        score=None,
        reports_confidence=False,
        poor_image=False,
        text="Smith",
        uncertainty_low=0.35,
        uncertainty_high=0.65,
    )
    assert status == Status.OK and value == "Smith"
    assert known_override("text.time_budget_s", set(), set())
    assert known_override("text.inset", set(), set())
    assert not known_override("text.family", set(), set())


def test_a_repeated_word_is_cut_and_a_single_token_is_kept():
    from dd1380.stages.text import _cut_word_run

    text, cut = _cut_word_run("SMSPLINT D AIRLLE, MAZOR BILL BILL BILL BILL BULL")
    assert cut and text == "SMSPLINT D AIRLLE, MAZOR"
    text, cut = _cut_word_run("BILL BILL BILL")
    assert cut and text == ""
    text, cut = _cut_word_run("TO2233")
    assert not cut and text == "TO2233"
    text, cut = _cut_word_run("T02233")
    assert not cut and text == "T02233"
    text, cut = _cut_word_run("1200 1200")
    assert not cut and text == "1200 1200"


def test_a_multiline_crop_splits_and_one_line_does_not():
    import numpy as np

    from dd1380.stages.text import _text_lines

    image = np.full((220, 400, 3), 255, np.uint8)
    image[20:55, 10:280:3] = 0
    image[90:125, 10:320:3] = 0
    image[160:195, 10:300:3] = 0
    lines = _text_lines(image)
    assert len(lines) == 3
    assert all(line.shape[0] < 50 for line in lines)

    faint = image.copy()
    faint[56:89, 20:80:4] = 80
    faint[126:159, 20:80:4] = 80
    assert len(_text_lines(faint)) == 3

    short = np.full((80, 200, 3), 255, np.uint8)
    short[8:28, 10:140:3] = 0
    short[48:68, 10:140:3] = 0
    assert len(_text_lines(short)) == 2

    scrap = np.full((82, 180, 3), 255, np.uint8)
    scrap[18:48, 15:140:2] = 0
    scrap[62:70, 20:90:3] = 0
    assert len(_text_lines(scrap)) == 1
    assert np.array_equal(_text_lines(scrap)[0], scrap)

    one = np.full((40, 200, 3), 255, np.uint8)
    one[12:28, 10:140:3] = 0
    assert len(_text_lines(one)) == 1
    assert np.array_equal(_text_lines(one)[0], one)


def test_review_lists_findings_and_cards_concatenate():
    stages = {"scan": _stage("scan", Status.DEGRADED, ["multiple_candidates"])}
    readings = {"front/evac_urgent": _reading("front/evac_urgent", Status.DEGRADED, "low_confidence", True, 0.5)}
    groups = {"front/evac": GroupSummary(address="front/evac", marked=["evac_urgent", "evac_routine"], complete=True, conflict=True)}
    items = review(stages, readings, groups)
    assert {item.code for item in items} >= {"multiple_candidates", "low_confidence", "conflict"}
    front = PageResult(
        identity=PageIdentity(job_id="a", capture_hash="h", pins=[], side="front"),
        status=Status.OK,
        reasons=["ok"],
        stages={},
        readings=readings,
        groups=groups,
    )
    back = PageResult(
        identity=PageIdentity(job_id="b", capture_hash="h2", pins=[], side="back"),
        status=Status.OK,
        reasons=["ok"],
        stages={},
        readings={"back/tq": _reading("back/tq")},
    )
    card = combine_pages([front, back])
    assert set(card.readings) == {"front/evac_urgent", "back/tq"}
    with pytest.raises(ValueError):
        combine_pages([front, front])
