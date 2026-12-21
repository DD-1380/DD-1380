"""Shape page readings into the flat card JSON BATDOK reads.

Every mapped reading is included. A clear box is false and a blank line is an
empty string. Numbers, times, the injury date, and blood pressure are rewritten
when the written value has one unambiguous reading of the format BATDOK asks
for. Anything else is sent as written.
"""

from __future__ import annotations

import re
from collections import defaultdict

_CHECKBOX = {
    "front/male": "CB_GENDER_MALE",
    "front/female": "CB_GENDER_FEMALE",
    "front/evac": "CB_EVAC_URGENT_PG1",
    "front/priority": "CB_EVAC_PRIORITY_PG1",
    "front/routine": "CB_EVAC_ROUTINE_PG1",
    "front/artillery": "CB_MECHANISM_ARTILLERY",
    "front/blunt": "CB_MECHANISM_BLUNT",
    "front/burn": "CB_MECHANISM_BURN",
    "front/fall": "CB_MECHANISM_FALL",
    "front/grenade": "CB_MECHANISM_GRENADE",
    "front/gsw": "CB_MECHANISM_GSW",
    "front/ied": "CB_MECHANISM_IED",
    "front/landmine": "CB_MECHANISM_LANDMINE",
    "front/mvc": "CB_MECHANISM_MVC",
    "front/rpg": "CB_MECHANISM_RPG",
    "front/image_other": "CB_MECHANISM_OTHER",
    "back/evac_back": "CB_EVAC_URGENT_PG2",
    "back/priority_back": "CB_EVAC_PRIORITY_PG2",
    "back/routine_back": "CB_EVAC_ROUTINE_PG2",
    "back/tq_extremity": "CB_TQ_EXTREMITY",
    "back/tq_junctional": "CB_TQ_JUNCTIONAL",
    "back/tq_truncal": "CB_TQ_TRUNCAL",
    "back/dressing_hemostatic": "CB_DRESSING_HEMOSTATIC",
    "back/dressing_pressure": "CB_DRESSING_PRESSURE",
    "back/dressing_other": "CB_DRESSING_OTHER",
    "back/airway_intact": "CB_AIRWAY_INTACT",
    "back/airway_npa": "CB_AIRWAY_NPA",
    "back/airway_cric": "CB_AIRWAY_CRIC",
    "back/airway_et_tube": "CB_AIRWAY_ET_TUBE",
    "back/airway_sga": "CB_AIRWAY_SGA",
    "back/breathing_o2": "CB_BREATHING_O2",
    "back/breathing_needle_d": "CB_BREATHING_NEEDLE_D",
    "back/breathing_chest_tube": "CB_BREATHING_CHEST_TUBE",
    "back/breathing_chest_seal": "CB_BREATHING_CHEST_SEAL",
    "back/combat_pill_pack": "CB_COMBAT_PILL_PACK",
    "back/eye_shield": "CB_EYE_SHIELD",
    "back/eye_shield_left": "CB_EYE_SHIELD_LEFT",
    "back/eye_shield_right": "CB_EYE_SHIELD_RIGHT",
    "back/splint": "CB_SPLINT",
    "back/hypothermia": "CB_HYPOTHERMIA_PREVENTION",
}

_PARTS = (
    "head",
    "body",
    "groin",
    "upper_right_arm",
    "upper_left_arm",
    "lower_right_arm",
    "lower_left_arm",
    "upper_right_leg",
    "upper_left_leg",
    "lower_right_leg",
    "lower_left_leg",
)
for _part in _PARTS:
    _name = _part.upper()
    _CHECKBOX[f"front/body_front/{_part}"] = f"INJURY_{_name}"
    _CHECKBOX[f"front/body_back/{_part}"] = f"INJURY_{_name}_BACK"

_TEXT = {
    "front/battle_roster": "BATTLE_ROSTER_NUMBER_PG1",
    "front/name": "NAME",
    "front/last_4": "SSN_LAST4",
    "front/service": "SERVICE",
    "front/unit": "UNIT",
    "front/allergies": "ALLERGIES",
    "front/other": "MECHANISM_OTHER",
    "front/r_arm_type": "TQ_RIGHT_ARM_TYPE",
    "front/l_arm_type": "TQ_LEFT_ARM_TYPE",
    "front/r_leg_type": "TQ_RIGHT_LEG_TYPE",
    "front/l_leg_type": "TQ_LEFT_LEG_TYPE",
    "front/r_arm_time": "TQ_RIGHT_ARM_TIME",
    "front/l_arm_time": "TQ_LEFT_ARM_TIME",
    "front/r_leg_time": "TQ_RIGHT_LEG_TIME",
    "front/l_leg_time": "TQ_LEFT_LEG_TIME",
    "back/battle_roster_back": "BATTLE_ROSTER_NUMBER_PG2",
    "back/tq_type": "TQ_TYPE",
    "back/dressing_type": "DRESSING_TYPE",
    "back/airway_type": "AIRWAY_TYPE",
    "back/breathing_type": "BREATHING_TYPE",
    "back/hypothermia_type": "HYPOTHERMIA_PREVENTION_TYPE",
    "back/notes": "NOTES",
    "back/first_responder_name": "FIRST_RESPONDER_NAME",
    "back/first_responder_last_4": "FIRST_RESPONDER_LAST4",
}

for _index in range(1, 5):
    _TEXT[f"front/time_{_index}"] = f"SS_TIME_{_index}"
    _TEXT[f"front/pulse_rate_{_index}"] = f"SS_PULSE_{_index}"
    _TEXT[f"front/blood_{_index}"] = f"SS_BP_{_index}"
    _TEXT[f"front/respiratory_{_index}"] = f"SS_RESP_{_index}"
    _TEXT[f"front/pulse_ox_{_index}"] = f"SS_PULSEOX_{_index}"
    _TEXT[f"front/avpu_{_index}"] = f"SS_AVPU_{_index}"
    _TEXT[f"front/pain_{_index}"] = f"SS_PAIN_{_index}"

for _index in range(1, 3):
    for _prefix, _batdok in (
        ("fluid", "FLUID"),
        ("bloodproduct", "BLOODPRODUCT"),
        ("antibiotic", "ANTIBIOTIC"),
        ("othermed", "OTHERMED"),
    ):
        _TEXT[f"back/{_prefix}_name_{_index}"] = f"{_batdok}_NAME_{_index}"
        _TEXT[f"back/{_prefix}_route_{_index}"] = f"{_batdok}_ROUTE_{_index}"
        _TEXT[f"back/{_prefix}_time_{_index}"] = f"{_batdok}_TIME_{_index}"
    _TEXT[f"back/fluid_volume_{_index}"] = f"FLUID_VOLUME_{_index}"
    _TEXT[f"back/bloodproduct_volume_{_index}"] = f"BLOODPRODUCT_VOLUME_{_index}"
    _TEXT[f"back/antibiotic_dose_{_index}"] = f"ANTIBIOTIC_DOSE_{_index}"
    _TEXT[f"back/othermed_dose_{_index}"] = f"OTHERMED_DOSE_{_index}"

for _index in range(1, 4):
    _TEXT[f"back/analgesic_name_{_index}"] = f"ANALGESIC_NAME_{_index}"
    _TEXT[f"back/analgesic_dose_{_index}"] = f"ANALGESIC_DOSE_{_index}"
    _TEXT[f"back/analgesic_route_{_index}"] = f"ANALGESIC_ROUTE_{_index}"
    _TEXT[f"back/analgesic_time_{_index}"] = f"ANALGESIC_TIME_{_index}"

_SERVICE = {
    "a": "A",
    "army": "A",
    "usa": "A",
    "b": "B",
    "noaa": "B",
    "c": "C",
    "uscg": "C",
    "coast guard": "C",
    "f": "F",
    "usaf": "F",
    "air force": "F",
    "k": "K",
    "civilian": "K",
    "m": "M",
    "usmc": "M",
    "marine corps": "M",
    "marines": "M",
    "n": "N",
    "usn": "N",
    "navy": "N",
    "p": "P",
    "usphs": "P",
    "public health service": "P",
    "r": "R",
    "foreign national": "R",
    "s": "S",
    "ussf": "S",
    "space force": "S",
    "v": "V",
    "va": "V",
}
_AVPU = {
    "a": "Alert",
    "alert": "Alert",
    "v": "Verbal",
    "verbal": "Verbal",
    "p": "Pain",
    "pain": "Pain",
    "u": "Unresponsive",
    "unresponsive": "Unresponsive",
}
_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_EMPTY = {"", "n/a", "na", "none", "illegible", "-", "/"}
_TIME_KEYS = {
    "TIME",
    "TQ_RIGHT_ARM_TIME",
    "TQ_LEFT_ARM_TIME",
    "TQ_RIGHT_LEG_TIME",
    "TQ_LEFT_LEG_TIME",
}
_DIGIT_KEYS = set()


def _classify() -> None:
    for key in list(_TEXT.values()):
        if key.startswith("SS_TIME_") or key.endswith("_TIME") or key.endswith("_TIME_1") or "_TIME_" in key:
            _TIME_KEYS.add(key)
        if key.startswith(("SS_PULSE_", "SS_RESP_", "SS_PULSEOX_", "SS_PAIN_")) or key.endswith(
            ("_VOLUME_1", "_VOLUME_2", "_DOSE_1", "_DOSE_2", "_DOSE_3")
        ):
            _DIGIT_KEYS.add(key)


_classify()


def values_from_readings(readings: list[dict]) -> tuple[dict[str, str | bool], str | None, dict[str, str]]:
    """Return BATDOK values, an overall score, and section scores."""

    values: dict[str, str | bool] = {}
    scores: dict[str, list[float]] = defaultdict(list)
    for reading in readings:
        address = str(reading.get("address") or "")
        value = reading.get("value")
        score = reading.get("score")
        key = _CHECKBOX.get(address)
        if key is not None:
            values[key] = bool(value)
            _keep_score(scores, key, score)
            continue
        key = _TEXT.get(address)
        if key is None:
            continue
        values[key] = "" if value is None else _format(key, str(value))
        _keep_score(scores, key, score)
    if any(values.get(name) for name in ("CB_EYE_SHIELD_LEFT", "CB_EYE_SHIELD_RIGHT")):
        values["CB_EYE_SHIELD"] = True
    overall = _mean([item for group in scores.values() for item in group])
    components = {name: f"{_mean(items):.2f}" for name, items in _sections(scores).items() if items}
    return values, None if overall is None else f"{overall:.2f}", components

def _format(key: str, raw: str) -> str:
    text = " ".join(raw.split())
    if key == "SERVICE":
        return _SERVICE.get(text.casefold(), text)
    if key.startswith("SS_AVPU_"):
        return _AVPU.get(text.casefold(), text)
    if key == "DATE":
        return _date(text) or text
    if key in _TIME_KEYS:
        return _clock(text) or text
    if key.startswith("SS_BP_"):
        return _pressure(text) or text
    if key in _DIGIT_KEYS:
        found = re.search(r"\d+", text)
        return text if found is None else found.group(0)
        return None if found is None else found.group(0)
    return text


def _clock(text: str) -> str | None:
    cleaned = re.sub(r"[^0-9:]", "", text)
    matched = re.fullmatch(r"(\d{1,2}):(\d{2})", cleaned)
    digits = re.sub(r"\D", "", text)
    if matched:
        hour, minute = int(matched.group(1)), int(matched.group(2))
    elif len(digits) == 4:
        hour, minute = int(digits[:2]), int(digits[2:])
    elif len(digits) == 3:
        hour, minute = int(digits[0]), int(digits[1:])
    else:
        return None
    if hour > 23 or minute > 59:
        return None
    return f"{hour:02d}:{minute:02d}"


def _pressure(text: str) -> str | None:
    matched = re.search(r"(\d{2,3})\s*/\s*(\d{2,3})", text)
    if matched is None:
        return None
    return f"{matched.group(1)}/{matched.group(2)}"


def _date(text: str) -> str | None:
    iso = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text)
    if iso:
        return text
    written = re.search(r"(\d{1,2})\s*([A-Za-z]{3,9})\s*(\d{2,4})", text)
    if written is None:
        return None
    month = _MONTHS.get(written.group(2).casefold()[:3])
    if month is None:
        return None
    day = int(written.group(1))
    year = int(written.group(3))
    if year < 100:
        year += 2000
    if not 1 <= day <= 31 or not 2000 <= year <= 2100:
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def _keep_score(scores: dict[str, list[float]], key: str, score: object) -> None:
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        scores[key].append(float(score))


def _mean(items: list[float]) -> float | None:
    if not items:
        return None
    return sum(items) / len(items)


def _sections(scores: dict[str, list[float]]) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for key, items in scores.items():
        grouped[_section(key)].extend(items)
    return grouped


def _section(key: str) -> str:
    if key in {"BATTLE_ROSTER_NUMBER_PG1"}:
        return "battle_roster_num"
    if key in {"BATTLE_ROSTER_NUMBER_PG2"}:
        return "battle_roster_num_back"
    if key.startswith("CB_EVAC_") and key.endswith("PG1"):
        return "evac_category"
    if key.startswith("CB_EVAC_") and key.endswith("PG2"):
        return "evac_category_back"
    if key in {"NAME"}:
        return "name"
    if key in {"SSN_LAST4"}:
        return "last_4"
    if key.startswith("CB_GENDER_"):
        return "gender"
    if key in {"DATE"}:
        return "date"
    if key in {"TIME"}:
        return "time"
    if key in {"SERVICE"}:
        return "service"
    if key in {"UNIT"}:
        return "unit"
    if key in {"ALLERGIES"}:
        return "allergies"
    if key.startswith("CB_MECHANISM_") or key == "MECHANISM_OTHER":
        return "mechanism_of_injury"
    if key.startswith("INJURY_"):
        return "injuries"
    if key.startswith("SS_"):
        return "signs_and_symptoms"
    if key.startswith(("TQ_TYPE", "CB_TQ_", "DRESSING_", "CB_DRESSING_")):
        return "circulation"
    if key.startswith(("CB_AIRWAY_", "AIRWAY_")):
        return "airway_treatment"
    if key.startswith(("CB_BREATHING_", "BREATHING_")):
        return "breathing"
    if key.startswith("FLUID_"):
        return "circulation_fluid"
    if key.startswith(("BLOODPRODUCT_", "ANALGESIC_", "ANTIBIOTIC_", "OTHERMED_")):
        return "meds"
    if key.startswith(("CB_COMBAT_", "CB_EYE_", "CB_SPLINT", "CB_HYPOTHERMIA_", "HYPOTHERMIA_")):
        return "other"
    if key == "NOTES":
        return "notes"
    if key.startswith("FIRST_RESPONDER_"):
        return "first_responder_identity"
    return "casualty_identification"
