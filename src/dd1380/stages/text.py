"""Text interpreter.

The page is split into one crop per text region. The reader, TrOCR or an LLM,
sees only those crops and their labels. This stage does not look at the
original photo and does not write the raster. A region with no reader stays
unhandled; this function is called only when a reader was supplied.
"""

from __future__ import annotations

import re
import time
from typing import Sequence

import numpy as np

from dd1380.contract.address import region_address
from dd1380.contract.budget import Budget, StageTimeout
from dd1380.contract.definition import TextRegion
from dd1380.contract.judge import failed_reading, judge_interpreter, judge_text
from dd1380.contract.params import echo, text_params
from dd1380.image.raster import check_rectified, measure_crop, take_crop
from dd1380.contract.reasons import Status
from dd1380.contract.results import Reading, RectifiedPage, StageReport, TextStageResult
from dd1380.readers.text import TextField, TextGuess, TextManifest, TextReader, manifest_with_overrides
from dd1380.contract.version import CONTRACT_VERSION, TEXT_VERSION


def interpret_text(
    page: RectifiedPage,
    regions: list[TextRegion],
    reader: TextReader | None,
    overrides: dict | None = None,
    side: str | None = None,
) -> TextStageResult:
    overrides = overrides or {}
    side_name = side or page.registration.side
    params, param_names = text_params(overrides)
    manifest, manifest_names = (None, []) if reader is None else manifest_with_overrides(reader.manifest, overrides)
    started = time.perf_counter()
    ordered = sorted(regions, key=lambda region: region.id)
    try:
        check_rectified(page)
        if ordered and reader is None:
            raise RuntimeError("No text reader was provided.")
        prepare = None if reader is None else getattr(reader, "prepare", None)
        if callable(prepare):
            prepare()
        readings = _read(page, ordered, side_name, reader, manifest, params, Budget(params.time_budget_s))
        status, reasons = judge_interpreter(True, False, list(readings.values()))
        detail = None
    except StageTimeout as exc:
        readings = _failed(ordered, side_name, "timeout")
        status, reasons = judge_interpreter(False, True, list(readings.values()))
        detail = str(exc)
    except Exception as exc:
        readings = _failed(ordered, side_name, str(exc))
        status, reasons = judge_interpreter(False, False, list(readings.values()))
        detail = str(exc)
    versions = {
        "contract": CONTRACT_VERSION,
        "text": TEXT_VERSION,
        "text.model": "none" if manifest is None else f"{manifest.family}:{manifest.id}@{manifest.version}",
    }
    effective = echo(params, param_names)
    if manifest is not None:
        effective["model"] = manifest.model_dump(mode="json")
    effective["override_names"] = param_names + manifest_names
    stage = StageReport(
        stage="text",
        status=status,
        reasons=reasons,
        quality={"readings": len(readings), "failed": sum(item.status == Status.FAILED for item in readings.values())},
        method=None if manifest is None else manifest.family,
        component_versions=versions,
        effective_params=effective,
        duration_s=time.perf_counter() - started,
        detail=detail,
    )
    return TextStageResult(status=status, reasons=reasons, readings=readings, stage=stage)


def _read(
    page: RectifiedPage,
    regions: list[TextRegion],
    side_name: str,
    reader: TextReader | None,
    manifest: TextManifest | None,
    params,
    budget: Budget,
) -> dict[str, Reading]:
    budget.check()
    if not regions:
        return {}
    assert reader is not None and manifest is not None
    prepared: list[tuple[TextRegion, np.ndarray | None, dict]] = []
    fields: list[TextField] = []
    spans: dict[int, tuple[int, int]] = {}
    for region in regions:
        budget.check()
        evidence, crop = _prepare_crop(page, region, manifest, params)
        prepared.append((region, crop, evidence))
        if crop is not None and float(evidence["coverage"]) >= manifest.min_coverage and _handwriting(crop):
            lines = _text_lines(_focus(crop))
            spans[len(prepared) - 1] = (len(fields), len(lines))
            for line in lines:
                fields.append(TextField(id=region.id, label=region.label, image=line))
    guesses = _call(reader, fields, budget)
    readings: dict[str, Reading] = {}
    for index, (region, crop, evidence) in enumerate(prepared):
        address = region_address(side_name, region.id)
        span = spans.get(index)
        if span is None:
            text = ""
            score = None
            if crop is not None:
                evidence = {**evidence, "blank": True}
        else:
            start, count = span
            chosen = guesses[start : start + count]
            text = "\n".join(guess.text.strip() for guess in chosen if guess.text.strip())
            text = _drop_rule_dash(text)
            text, repeated = _cut_word_run(text)
            scores = [guess.score for guess in chosen if guess.score is not None]
            score = None if not scores else float(min(scores))
            if repeated and score is not None:
                score = min(score, manifest.uncertainty_high)
            evidence = {**evidence, "blank": text == ""}
        status, reason, value = judge_text(
            coverage=float(evidence["coverage"]),
            min_coverage=manifest.min_coverage,
            score=score,
            reports_confidence=manifest.reports_confidence,
            poor_image=bool(evidence["poor_image"]),
            text=text,
            uncertainty_low=manifest.uncertainty_low,
            uncertainty_high=manifest.uncertainty_high,
        )
        readings[address] = Reading(
            address=address,
            kind="text",
            status=status,
            reason=reason,
            value=value,
            score=score,
            evidence=evidence,
        )
    return readings


def _call(reader: TextReader, fields: Sequence[TextField], budget: Budget) -> list[TextGuess]:
    budget.check()
    if not fields:
        return []
    guesses = list(reader.read_fields(fields))
    budget.check()
    if len(guesses) != len(fields):
        raise RuntimeError(f"Text reader returned {len(guesses)} guesses for {len(fields)} fields.")
    return guesses


_WORD_RUN = re.compile(r"\b(\w+)(?:\s+\1\b){2,}", re.IGNORECASE)
_RULE_DASH = re.compile(r"^[\s\-–—_]+$")


def _drop_rule_dash(text: str) -> str:
    """A printed row line is read as a hyphen. That is an empty field."""

    if _RULE_DASH.fullmatch(text or ""):
        return ""
    return text


def _cut_word_run(text: str) -> tuple[str, bool]:
    """Drop a word once it has been written three times in a row.

    A decoder that has lost the line keeps emitting that word until the token
    budget ends. The words before the run are the reading. A token that
    merely contains a repeated character is left as read.
    """

    cut = False
    kept: list[str] = []
    for line in text.splitlines():
        match = _WORD_RUN.search(line)
        if match is None:
            kept.append(line)
            continue
        cut = True
        head = line[: match.start()].strip(" \t,;:-")
        if head:
            kept.append(head)
    return "\n".join(kept).strip(), cut


def _text_lines(image: np.ndarray) -> list[np.ndarray]:
    """Split a crop into handwriting lines. One line is returned unchanged.

    A line break is a gap that is faint beside both lines and tall beside
    the shorter one. A lighter row inside a stroke is not a break, and a
    thin scrap under a line is not another line. The test uses the crop
    itself, so it does not depend on a page size or a field name.
    """

    kept = _handwriting_ink(image)
    bands = _line_bands(kept.mean(axis=1))
    if len(bands) < 2:
        return [image]
    lines: list[np.ndarray] = []
    height, width = image.shape[:2]
    for start, end in bands:
        rows = kept[start:end]
        xs = np.nonzero(rows.any(axis=0))[0]
        if len(xs) == 0:
            continue
        pad_y = max(1, int(0.08 * (end - start)))
        pad_x = max(1, int(0.01 * max(1, int(xs[-1] - xs[0]))))
        y0, y1 = max(0, start - pad_y), min(height, end + pad_y)
        x0, x1 = max(0, int(xs[0]) - pad_x), min(width, int(xs[-1]) + pad_x + 1)
        line = np.ascontiguousarray(image[y0:y1, x0:x1])
        if min(line.shape[:2]) >= 4:
            lines.append(line)
    if len(lines) < 2:
        return [image]
    return lines


def _line_bands(row: np.ndarray) -> list[tuple[int, int]]:
    """Handwriting lines in a row-ink profile. Empty when the crop is one line."""

    if row.size == 0 or float(row.max()) < 0.004:
        return []
    window = max(3, row.size // 35)
    if window % 2 == 0:
        window += 1
    smooth = np.convolve(row, np.ones(window) / window, mode="same")
    peak = float(np.percentile(smooth, 90))
    level = 0.004 if peak < 0.008 else peak * 0.35
    bands = _ink_bands(smooth > level)
    if len(bands) < 2:
        return []
    merged: list[tuple[int, int]] = [bands[0]]
    for start, end in bands[1:]:
        prev_start, prev_end = merged[-1]
        if _line_break(smooth, prev_start, prev_end, start, end):
            merged.append((start, end))
        else:
            merged[-1] = (prev_start, end)
    tallest = max(end - start for start, end in merged)
    # A band only as thick as the smoothing window is a slice of one stroke.
    # A band much shorter than the tallest line is that same stroke cut in
    # two, or a scrap of the line above, not a second line.
    merged = [
        (start, end)
        for start, end in merged
        if end - start >= tallest * 0.60 and end - start >= window * 2
    ]
    return merged if len(merged) >= 2 else []


def _line_break(smooth: np.ndarray, prev_start: int, prev_end: int, start: int, end: int) -> bool:
    """True when the rows between two ink bands are a gap between lines."""

    left = float(smooth[prev_start:prev_end].max()) if prev_end > prev_start else 0.0
    right = float(smooth[start:end].max()) if end > start else 0.0
    weaker = min(left, right)
    if weaker <= 0 or start <= prev_end:
        return False
    shorter = min(prev_end - prev_start, end - start)
    gap_min = float(smooth[prev_end:start].min())
    return gap_min < weaker * 0.30 and (start - prev_end) >= shorter * 0.35


def _ink_bands(ink: np.ndarray) -> list[tuple[int, int]]:
    if not bool(ink.any()):
        return []
    padded = np.concatenate((np.array([False]), ink, np.array([False])))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _ink(image: np.ndarray) -> np.ndarray:
    """Pixels darker than the paper in this crop.

    White paper stays on the fixed cutoff. A gray box is not ink just because
    the paper itself is darker than that cutoff.
    """

    gray = image.mean(axis=2) if image.ndim == 3 else image
    if gray.size == 0:
        return np.zeros(gray.shape, dtype=bool)
    paper = float(np.percentile(gray, 80))
    return gray < min(150.0, paper - 40.0)


def _handwriting_ink(image: np.ndarray) -> np.ndarray:
    """The ink mask with printed rules removed: any row or column that is mostly dark."""

    dark = _ink(image)
    if dark.size == 0:
        return dark
    kept = dark.copy()
    kept[dark.mean(axis=1) > 0.5, :] = False
    kept[:, dark.mean(axis=0) > 0.5] = False
    return kept


def _handwriting(image: np.ndarray) -> bool:
    """True when the crop has ink that is not a printed rule.

    An empty field still contains the line it sits on. That line is a full
    row or column of dark pixels. What remains after those rules are removed
    is the handwriting.
    """

    kept = _handwriting_ink(image)
    return kept.size > 0 and float(kept.mean()) >= 0.004


def _focus(image: np.ndarray) -> np.ndarray:
    """Crop to the handwriting when the field box is mostly empty.

    Empty paper around a short line is read as words that are not there, so
    the reader sees the ink and a small margin around it.
    """

    ys, xs = np.nonzero(_handwriting_ink(image))
    if len(ys) == 0:
        return image
    y0, y1 = max(0, int(ys.min()) - 4), min(image.shape[0], int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(image.shape[1], int(xs.max()) + 5)
    if (y1 - y0) * (x1 - x0) > 0.7 * image.shape[0] * image.shape[1]:
        return image
    return np.ascontiguousarray(image[y0:y1, x0:x1])


def _prepare_crop(page: RectifiedPage, region: TextRegion, manifest: TextManifest, params) -> tuple[dict, np.ndarray | None]:
    import cv2

    crop, crop_mask, coverage = take_crop(page.pixels, page.mask, region.geometry)
    evidence: dict = {"coverage": float(coverage), "sharpness": 0.0, "glare": 0.0, "contrast": 0.0, "label": region.label}
    if crop.size == 0:
        evidence["poor_image"] = False
        return evidence, None
    image = np.array(crop, copy=True)
    valid = np.array(crop_mask, copy=True) > 0
    measured = measure_crop(image, valid, params.glare_saturation, params.glare_value)
    if measured is not None:
        evidence["sharpness"], evidence["contrast"], evidence["glare"] = measured
        image[~valid] = int(np.median(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[valid]))
    evidence["poor_image"] = (
        evidence["sharpness"] < manifest.min_sharpness
        or evidence["glare"] > manifest.max_glare
        or evidence["contrast"] < manifest.min_contrast
    )
    inset = _inset(image, manifest.inset)
    if inset is None:
        evidence["poor_image"] = True
        return evidence, None
    return evidence, inset


def _inset(image: np.ndarray, inset: float) -> np.ndarray | None:
    height, width = image.shape[:2]
    dy, dx = int(height * inset), int(width * inset)
    if dy * 2 >= height or dx * 2 >= width or min(height - 2 * dy, width - 2 * dx) < 4:
        return None
    return np.ascontiguousarray(image[dy : height - dy, dx : width - dx])


def _failed(regions: list[TextRegion], side_name: str, cause: str) -> dict[str, Reading]:
    readings: dict[str, Reading] = {}
    for region in regions:
        address = region_address(side_name, region.id)
        readings[address] = failed_reading(address, "text", cause)
    return readings
