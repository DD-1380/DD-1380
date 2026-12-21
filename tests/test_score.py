"""Truth comparison. No photograph and no field list."""

from __future__ import annotations

from dd1380.contract.reasons import Status
from dd1380.contract.results import Reading
from dd1380.pipeline.score import score_readings, summarize_scores


def _reading(address: str, kind: str, value) -> Reading:
    return Reading(address=address, kind=kind, status=Status.OK, reason="ok", value=value)


def test_text_folds_case_and_spacing_and_counts_character_errors():
    readings = {
        "front/name": _reading("front/name", "text", "  overwatch,   tahir"),
        "front/service": _reading("front/service", "text", "US A"),
        "front/unit": _reading("front/unit", "text", "COT"),
        "front/made": _reading("front/made", "text", "ink"),
    }
    report = score_readings(
        readings,
        {
            "front/name": "Overwatch, Tahir",
            "front/service": "USA",
            "front/unit": "CAT",
            "front/blank": "",
            "front/missed": "LEFT",
            "front/made": {"value": ""},
        },
    )
    by_address = {item.address: item for item in report.fields}
    assert by_address["front/name"].match
    assert by_address["front/service"].match
    assert by_address["front/blank"].match
    assert by_address["front/blank"].present is False
    assert by_address["front/missed"].match is False
    assert report.text.exact == 3
    assert report.text.missed == 1
    assert report.text.made_up == 1
    assert report.text.unread == 2
    assert report.text.character_errors == 1 + 4 + 3
    assert report.text.characters == len("OVERWATCH,TAHIR") + len("USA") + len("CAT") + len("LEFT")


def test_marks_use_a_boolean_truth_including_the_review_record():
    readings = {
        "front/body_front/head": _reading("front/body_front/head", "diagram", True),
        "front/body_front/groin": _reading("front/body_front/groin", "diagram", True),
        "front/male": _reading("front/male", "checkbox", False),
    }
    report = score_readings(
        readings,
        {
            "front/body_front/head": {"true": True, "correct": True},
            "front/body_front/groin": {"true": False},
            "front/male": False,
            "front/female": True,
            "front/notes": "kept out of the mark totals",
        },
    )
    assert report.marks.compared == 4
    assert report.marks.matched == 2
    assert report.marks.false_marks == 1
    assert report.marks.missed_marks == 1
    assert report.compared == 5
    assert "front/ignored" not in {item.address for item in report.fields}


def test_a_list_matches_in_any_order():
    readings = {"front/mechanism": {"kind": "text", "value": ["landmine", "IED"]}}
    report = score_readings(readings, {"front/mechanism": ["IED", "Landmine"], "front/empty": []})
    assert report.fields[0].match
    assert report.fields[1].match
    assert report.text.exact == 2


def test_summarize_adds_reports():
    one = score_readings({"a": _reading("a", "text", "A")}, {"a": "A"})
    two = score_readings({}, {"b": True})
    total = summarize_scores([one, two])
    assert total.compared == 2
    assert total.matched == 1
    assert total.text.exact == 1
    assert total.marks.missed_marks == 1


def test_a_truth_entry_must_carry_a_value():
    try:
        score_readings({}, {"a": {"correct": True}})
    except ValueError:
        return
    raise AssertionError("expected a truth entry without a value to be rejected")
