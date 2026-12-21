"""Form-space geometry and projective maps.

Form space is the full extent of one side's blank reference: origin at the
top-left, x to the right, y down, both axes in [0, 1]. The side's aspect
ratio (width / height) is declared beside the geometry so a unit of x and a
unit of y can be compared in page widths. Pixel sizes are not geometry.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Rect(StrictModel):
    x: float
    y: float
    width: float
    height: float

    @property
    def area(self) -> float:
        return self.width * self.height

    def corners(self) -> np.ndarray:
        return np.array(
            [
                [self.x, self.y],
                [self.x + self.width, self.y],
                [self.x + self.width, self.y + self.height],
                [self.x, self.y + self.height],
            ],
            dtype=np.float64,
        )


class Size(StrictModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    @property
    def aspect(self) -> float:
        return self.width / self.height


Point = tuple[float, float]
Matrix3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


class Projective(StrictModel):
    """Homography from capture-normalized coordinates to form coordinates, and its inverse."""

    matrix: Matrix3
    inverse: Matrix3

    def forward(self) -> np.ndarray:
        return np.asarray(self.matrix, dtype=np.float64)

    def backward(self) -> np.ndarray:
        return np.asarray(self.inverse, dtype=np.float64)


class LocalOffset(StrictModel):
    """Residual shift of the photo relative to the form, in form units."""

    dx: float
    dy: float
    confidence: float = Field(ge=0, le=1)


def finite(value: float) -> bool:
    return math.isfinite(value)


def inside_unit_square(rect: Rect, slack: float = 1e-9) -> bool:
    if not all(finite(v) for v in (rect.x, rect.y, rect.width, rect.height)):
        return False
    return (
        rect.x >= -slack
        and rect.y >= -slack
        and rect.x + rect.width <= 1 + slack
        and rect.y + rect.height <= 1 + slack
        and rect.width > 0
        and rect.height > 0
    )


def order_corners(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Clockwise from the corner nearest the capture origin.

    The order is a property of the image quadrilateral. It does not say which
    way up the card is.
    """

    pts = np.asarray(points, dtype=np.float64).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    # y points down, so increasing atan2 walks clockwise on the image.
    ordered = pts[np.argsort(angles, kind="mergesort")]
    distance = ordered[:, 0] ** 2 + ordered[:, 1] ** 2
    # Tie-break toward the upper, then the lefter, corner.
    tie = np.lexsort((ordered[:, 0], ordered[:, 1], distance))
    start = int(tie[0])
    return np.roll(ordered, -start, axis=0)


def convex_quad(points: np.ndarray) -> bool:
    pts = np.asarray(points, dtype=np.float64).reshape(4, 2)
    if not np.isfinite(pts).all():
        return False
    signs: list[float] = []
    for index in range(4):
        a = pts[index]
        b = pts[(index + 1) % 4]
        c = pts[(index + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if cross == 0:
            return False
        signs.append(cross)
    return all(s > 0 for s in signs) or all(s < 0 for s in signs)


def apply_projective(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    hom = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    mapped = hom @ np.asarray(matrix, dtype=np.float64).T
    scale = mapped[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = mapped[:, :2] / scale[:, None]
    out[~np.isfinite(scale)] = np.nan
    return out


def projective_from_matrix(matrix: np.ndarray) -> Projective | None:
    mat = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(mat).all():
        return None
    det = float(np.linalg.det(mat))
    # A negative determinant mirrors. This version does not align mirrors.
    if not math.isfinite(det) or det <= 0:
        return None
    try:
        inverse = np.linalg.inv(mat)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(inverse).all():
        return None

    def pack(value: np.ndarray) -> Matrix3:
        rows = tuple(tuple(float(item) for item in row) for row in value)
        return rows  # type: ignore[return-value]

    return Projective(matrix=pack(mat), inverse=pack(inverse))


def page_width_distance(dx: float, dy: float, aspect: float) -> float:
    """Euclidean error in units of page width. `aspect` is page width / height."""

    if aspect <= 0:
        return math.inf
    return math.hypot(dx, dy / aspect)


def visible_fraction(form_to_capture: np.ndarray, grid: int = 64) -> float:
    """Share of the form square that lands inside the capture frame."""

    xs = np.linspace(0.0, 1.0, grid)
    ys = np.linspace(0.0, 1.0, grid)
    mesh = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    projected = apply_projective(form_to_capture, mesh)
    inside = (
        np.isfinite(projected).all(axis=1)
        & (projected[:, 0] >= 0.0)
        & (projected[:, 0] <= 1.0)
        & (projected[:, 1] >= 0.0)
        & (projected[:, 1] <= 1.0)
    )
    return float(inside.mean())


def quad_edge_lengths(pixels: np.ndarray) -> tuple[float, float]:
    """Mean lengths of the two pairs of opposite edges, in pixels."""

    pts = np.asarray(pixels, dtype=np.float64).reshape(4, 2)
    lengths = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
    pair_a = 0.5 * (lengths[0] + lengths[2])
    pair_b = 0.5 * (lengths[1] + lengths[3])
    return pair_a, pair_b
