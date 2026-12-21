"""The demo shows the original 30-item checklist score."""

from __future__ import annotations

from types import SimpleNamespace

from dd1380.checklist import checklist_text, score_card


def test_a_roster_a_name_and_an_evac_box_each_score_a_point():
    report = score_card(
        {"field_battle_roster": "T02233", "field_name": "Overwatch, Tahir"},
        {"field_image_evac": {"label": "checked"}},
    )
    assert report["score_components"]["battle_roster_num"] == "1"
    assert report["score_components"]["name"] == "1"
    assert report["score_components"]["evac_category"] == "1"
    assert int(report["total_score"]) >= 3


def test_the_demo_line_counts_only_items_the_scan_read():
    readings = {
        "front/battle_roster": SimpleNamespace(kind="text", value="T02233"),
        "front/name": SimpleNamespace(kind="text", value="Overwatch, Tahir"),
        "front/evac": SimpleNamespace(kind="checkbox", value=True),
        "front/body_front/head": SimpleNamespace(kind="diagram", value=False),
    }
    text = checklist_text(readings)
    assert text.splitlines()[0] == "30-item score: **3**/3"
    assert "Not on this scan" in text


def test_a_blank_that_truth_leaves_blank_is_not_a_zero():
    readings = {
        "front/allergies": SimpleNamespace(kind="text", value=""),
        "front/blood_1": SimpleNamespace(kind="text", value=""),
        "front/blood_2": SimpleNamespace(kind="text", value=""),
        "front/blood_3": SimpleNamespace(kind="text", value=""),
        "front/blood_4": SimpleNamespace(kind="text", value=""),
        "front/name": SimpleNamespace(kind="text", value="OVERLOOK, TAYLOR"),
    }
    text = checklist_text(readings, {"front/allergies": "", "front/blood_1": "", "front/name": "OVERLOOK, TAYLOR"})
    assert text.splitlines()[0] == "Checklist: **3**/3"
    assert "Scored 0" not in text


def test_blank_fluid_and_med_rows_match_a_blank_truth():
    readings = {}
    truth = {}
    for kind, rows in (("fluid", 2), ("bloodproduct", 2)):
        for number in range(1, rows + 1):
            for column in ("name", "volume", "route", "time"):
                address = f"back/{kind}_{column}_{number}"
                readings[address] = SimpleNamespace(kind="text", value="")
                truth[address] = ""
    for kind, rows in (("analgesic", 3), ("antibiotic", 2), ("othermed", 2)):
        for number in range(1, rows + 1):
            for column in ("name", "dose", "route", "time"):
                address = f"back/{kind}_{column}_{number}"
                readings[address] = SimpleNamespace(kind="text", value="")
                truth[address] = ""
    for region in (
        "tq_extremity", "tq_junctional", "tq_truncal",
        "dressing_hemostatic", "dressing_pressure", "dressing_other",
    ):
        readings[f"back/{region}"] = SimpleNamespace(kind="checkbox", value=False)
        truth[f"back/{region}"] = False
    for region in ("tq_type", "dressing_type"):
        readings[f"back/{region}"] = SimpleNamespace(kind="text", value="")
        truth[f"back/{region}"] = ""
    text = checklist_text(readings, truth)
    assert text.splitlines()[0] == f"Checklist: **{len(truth)}**/{len(truth)}"
    assert "Scored 0" not in text


def test_an_omitted_blank_vital_is_not_a_zero():
    readings = {"front/name": SimpleNamespace(kind="text", value="OVERLOOK, TAYLOR")}
    for number in range(1, 5):
        readings[f"front/pulse_ox_{number}"] = SimpleNamespace(kind="text", value="")
    text = checklist_text(readings, {"front/name": "OVERLOOK, TAYLOR"})
    assert text.splitlines()[0] == "Checklist: **1**/1"
    assert "ss_pulse_ox" not in text


def test_a_tourniquet_type_with_no_time_agrees_when_the_truth_matches():
    readings = {}
    truth = {}
    for limb in ("r_arm", "l_arm", "r_leg", "l_leg"):
        readings[f"front/{limb}_type"] = SimpleNamespace(kind="text", value="")
        readings[f"front/{limb}_time"] = SimpleNamespace(kind="text", value="")
        truth[f"front/{limb}_type"] = ""
        truth[f"front/{limb}_time"] = ""
    readings["front/r_leg_type"] = SimpleNamespace(kind="text", value="Ext")
    truth["front/r_leg_type"] = "Ext"
    text = checklist_text(readings, truth)
    assert text.splitlines()[0] == f"Checklist: **{len(truth)}**/{len(truth)}"
    assert "Scored 0" not in text


def test_a_wrong_responder_name_scores_zero():
    readings = {
        "back/first_responder_name": SimpleNamespace(kind="text", value="BOLOCY NSKI, ELYRE"),
    }
    text = checklist_text(readings, {"back/first_responder_name": "Bobczynski, Elyse"})
    assert text.splitlines()[0] == "Checklist: **0**/1"
    assert "Scored 0: back/first_responder_name" in text


def test_the_same_name_scores_one():
    readings = {
        "back/first_responder_name": SimpleNamespace(kind="text", value="Bobczynski, Elyse"),
    }
    text = checklist_text(readings, {"back/first_responder_name": "Bobczynski, Elyse"})
    assert text.splitlines()[0] == "Checklist: **1**/1"


def test_each_stored_field_is_its_own_point():
    readings = {
        "front/body_back/lower_right_arm": SimpleNamespace(kind="diagram", value=False),
        "front/last_4": SimpleNamespace(kind="text", value="2232"),
        "front/l_arm_type": SimpleNamespace(kind="text", value="1/"),
        "front/r_leg_type": SimpleNamespace(kind="text", value="/"),
        "front/l_leg_type": SimpleNamespace(kind="text", value="/"),
        "front/name": SimpleNamespace(kind="text", value="Overwatch, Tahir"),
    }
    truth = {
        "front/body_back/lower_right_arm": True,
        "front/last_4": "2233",
        "front/l_arm_type": "✓",
        "front/r_leg_type": "✓",
        "front/l_leg_type": "✓",
        "front/name": "Overwatch, Tahir",
    }
    text = checklist_text(readings, truth)
    assert text.splitlines()[0] == "Checklist: **1**/6"
    for address in list(truth)[:-1]:
        assert address in text.split("Scored 0: ", 1)[1]
