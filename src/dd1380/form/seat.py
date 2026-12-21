"""Put field boxes on the blank they will be read against.

A form's coordinates and its blank can be the same drawing at a different
crop. Checkbox squares on the blank are enough to fit one vertical scale.
``seat_shift`` is that scale for the page. ``legacy_checkbox_seat`` is the
same fit for checkbox boxes alone. When the boxes already sit on the
squares, the scale is left alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Seat:
    scale: float
    offset: float


def seat_shift(image: np.ndarray, checkboxes: list[tuple[float, float]]) -> Seat | None:
    """Fit ``y' = scale * y + offset`` in pixels from checkbox centers.

    ``checkboxes`` are ``(x, y)`` centers in pixels. The square kept in a
    column is the highest scoring one. ``None`` means the boxes already agree
    with the blank, or there is not enough agreement to move them.
    """

    return _fit(image, checkboxes, _highest_scoring)


def legacy_checkbox_seat(image: np.ndarray, checkboxes: list[tuple[float, float]]) -> Seat | None:
    """The same fit as ``seat_shift``, for checkbox boxes only.

    The square kept in a column is the nearest one. A higher-scoring square
    farther down the page is a different box.
    """

    return _fit(image, checkboxes, _nearest)


def _fit(image: np.ndarray, checkboxes: list[tuple[float, float]], choose) -> Seat | None:
    if image.ndim != 2 or len(checkboxes) < 4:
        return None
    height, width = image.shape[:2]
    found = _squares(image)
    if len(found) < 4:
        return None
    near_x = 0.023 * width
    pairs: list[tuple[float, float]] = []
    for center_x, center_y in checkboxes:
        choices = [
            (square_x, square_y, score)
            for square_x, square_y, score in found
            if abs(square_x - center_x) <= near_x and abs(square_y - center_y) <= 0.09 * height
        ]
        chosen = choose(choices, center_x, center_y, height)
        if chosen is not None:
            pairs.append((center_y, chosen))
    if len(pairs) < 8:
        return None
    points = np.array(pairs, dtype=np.float64)
    fitted = _ransac(points, height)
    if fitted is None:
        return None
    scale, offset, inliers = fitted
    if int(inliers.sum()) < 8 or float(np.ptp(points[inliers, 0])) < 0.35 * height:
        return None
    residual = np.abs(scale * points[inliers, 0] + offset - points[inliers, 1])
    identity = np.abs(points[inliers, 0] - points[inliers, 1])
    if float(np.median(residual)) > 0.005 * height or float(np.median(identity)) - float(np.median(residual)) < 0.01 * height:
        return None
    return Seat(scale=float(scale), offset=float(offset))


def _highest_scoring(choices: list[tuple[float, float, float]], center_x: float, center_y: float, height: int) -> float | None:
    if not choices:
        return None
    return max(choices, key=lambda square: square[2] - abs(square[1] - center_y) / height)[1]


def _nearest(choices: list[tuple[float, float, float]], center_x: float, center_y: float, height: int) -> float | None:
    if not choices:
        return None
    return min(choices, key=lambda square: (abs(square[1] - center_y), abs(square[0] - center_x)))[1]


def _squares(gray: np.ndarray) -> list[tuple[float, float, float]]:
    dark = gray < 165
    integral = np.pad(dark.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    height, width = dark.shape
    small = max(8, round(height * 0.010))
    large = max(small, round(height * 0.018))
    step = max(1, round(height * 0.0013))
    found: list[np.ndarray] = []
    for size in range(small, large + 1, step):
        margin = max(3, size // 6)
        inner = size - 2 * margin
        rows = np.arange(0, height - size)
        cols = np.arange(0, width - size, 2)
        y0 = rows[:, None]
        x0 = cols[None, :]
        outer = integral[y0 + size, x0 + size] - integral[y0, x0 + size] - integral[y0 + size, x0] + integral[y0, x0]
        iy0 = y0 + margin
        ix0 = x0 + margin
        hole = integral[iy0 + inner, ix0 + inner] - integral[iy0, ix0 + inner] - integral[iy0 + inner, ix0] + integral[iy0, ix0]
        border = (outer - hole) / (size * size - inner * inner)
        center = hole / (inner * inner)
        keep = (border > 0.5) & (center < 0.25)
        ys, xs = np.nonzero(keep)
        if len(ys) == 0:
            continue
        score = border[ys, xs] - center[ys, xs]
        found.append(np.column_stack([cols[xs] + size / 2, rows[ys] + size / 2, score]))
    if not found:
        return []
    candidates = np.vstack(found)
    order = np.argsort(-candidates[:, 2])
    kept: list[tuple[float, float, float]] = []
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    apart = max(4, round(height * 0.008))
    for index in order:
        x, y, score = (float(candidates[index, 0]), float(candidates[index, 1]), float(candidates[index, 2]))
        cell = (int(x) // apart, int(y) // apart)
        near = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other_x, other_y in grid.get((cell[0] + dx, cell[1] + dy), ()):
                    if abs(x - other_x) < apart and abs(y - other_y) < apart:
                        near = True
        if near:
            continue
        grid.setdefault(cell, []).append((x, y))
        kept.append((x, y, score))
    return kept


def _ransac(points: np.ndarray, height: int) -> tuple[float, float, np.ndarray] | None:
    rng = np.random.default_rng(0)
    best: tuple[int, np.ndarray] | None = None
    count = len(points)
    for _ in range(300):
        first, second = rng.choice(count, 2, replace=False)
        y1, target1 = points[first]
        y2, target2 = points[second]
        if abs(y2 - y1) < 0.25 * height:
            continue
        scale = (target2 - target1) / (y2 - y1)
        offset = target1 - scale * y1
        if not 0.75 <= scale <= 1.35:
            continue
        inliers = np.abs(scale * points[:, 0] + offset - points[:, 1]) < 0.008 * height
        hits = int(inliers.sum())
        if best is None or hits > best[0]:
            best = (hits, inliers)
    if best is None:
        return None
    inliers = best[1]
    design = np.vstack([points[inliers, 0], np.ones(int(inliers.sum()))]).T
    scale, offset = np.linalg.lstsq(design, points[inliers, 1], rcond=None)[0]
    if not 0.75 <= float(scale) <= 1.35:
        return None
    return float(scale), float(offset), inliers
