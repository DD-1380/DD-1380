"""Compare readings to a source of truth.

A page run does not score. Scoring happens only when a truth mapping is
supplied. Text is compared with the case folded and the spaces left out. A list
is the same kind of text, and the order of its entries does not matter. A
mark is a checkbox or a diagram zone. A truth address with no reading counts
as clear for a mark and blank for text.
"""

from __future__ import annotations

from collections.abc import Mapping

from dd1380.contract.results import FieldComparison, MarkTotals, Reading, ScoreReport, TextTotals


def score_readings(readings: Mapping[str, Reading], truth: Mapping[str, object]) -> ScoreReport:
    """Score the readings that the truth names. Other readings are left out."""

    text = TextTotals()
    marks = MarkTotals()
    fields: list[FieldComparison] = []
    for address, item in truth.items():
        expected = _expected(item)
        reading = readings.get(address)
        present = reading is not None
        actual, kind = _actual(reading)
        if isinstance(expected, bool):
            got = actual is True
            match = got == expected
            fields.append(FieldComparison(address=address, kind=kind, expected=expected, actual=got, match=match, present=present))
            marks.compared += 1
            marks.matched += match
            marks.false_marks += got and not expected
            marks.missed_marks += expected and not got
            continue
        read = _canonical(actual)
        wanted = _canonical(expected)
        match = read == wanted
        fields.append(
            FieldComparison(
                address=address,
                kind="text" if kind not in ("checkbox", "diagram", "text") else kind,
                expected=expected if isinstance(expected, (str, list)) else None,
                actual=actual if isinstance(actual, (str, list)) else None,
                match=match,
                present=present,
            )
        )
        text.compared += 1
        text.exact += match
        text.presence += bool(wanted) == bool(read)
        text.made_up += not wanted and bool(read)
        text.missed += bool(wanted) and not read
        text.unread += not present
        text.character_errors += _edit_distance(wanted, read)
        text.characters += len(wanted)
    matched = text.exact + marks.matched
    return ScoreReport(compared=text.compared + marks.compared, matched=matched, text=text, marks=marks, fields=fields)


def summarize_scores(reports: list[ScoreReport]) -> ScoreReport:
    """Add several truth comparisons into one report."""

    text = TextTotals()
    marks = MarkTotals()
    fields: list[FieldComparison] = []
    for report in reports:
        text.compared += report.text.compared
        text.exact += report.text.exact
        text.presence += report.text.presence
        text.made_up += report.text.made_up
        text.missed += report.text.missed
        text.unread += report.text.unread
        text.character_errors += report.text.character_errors
        text.characters += report.text.characters
        marks.compared += report.marks.compared
        marks.matched += report.marks.matched
        marks.false_marks += report.marks.false_marks
        marks.missed_marks += report.marks.missed_marks
        fields.extend(report.fields)
    return ScoreReport(
        compared=text.compared + marks.compared,
        matched=text.exact + marks.matched,
        text=text,
        marks=marks,
        fields=fields,
    )


def _actual(reading: object) -> tuple[object, str | None]:
    if reading is None:
        return None, None
    if isinstance(reading, dict):
        if "value" in reading:
            return reading.get("value"), reading.get("kind")
        if "true" in reading:
            return reading.get("true"), reading.get("kind")
        return None, reading.get("kind")
    return getattr(reading, "value", None), getattr(reading, "kind", None)


def _expected(item: object) -> bool | str | list[str] | None:
    if isinstance(item, dict):
        if "true" in item:
            item = item["true"]
        elif "value" in item:
            item = item["value"]
        else:
            raise ValueError("A truth entry is a value, or an object with true or value.")
    if isinstance(item, list):
        if not all(isinstance(piece, str) for piece in item):
            raise TypeError("A list truth is a list of strings.")
        return list(item)
    if item is None or isinstance(item, (bool, str)):
        return item
    raise TypeError("Truth values are booleans, strings, lists of strings, or blank.")


def normalize_text(value: object) -> str:
    text = "".join(str(value or "").split()).upper()
    # An abbreviation period is not a different word. A decimal point stays.
    return "".join(char for index, char in enumerate(text) if char != "." or _decimal(text, index))


def _decimal(text: str, index: int) -> bool:
    before = text[index - 1] if index else ""
    after = text[index + 1] if index + 1 < len(text) else ""
    return before.isdigit() and after.isdigit()


def _canonical(value: object) -> str:
    if isinstance(value, list):
        tokens = sorted({normalize_text(piece) for piece in value if normalize_text(piece)})
        return ",".join(tokens)
    return normalize_text(value)


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for index, char in enumerate(left, 1):
        current = [index]
        for other_index, other in enumerate(right, 1):
            current.append(min(previous[other_index] + 1, current[other_index - 1] + 1, previous[other_index - 1] + (char != other)))
        previous = current
    return previous[-1]
