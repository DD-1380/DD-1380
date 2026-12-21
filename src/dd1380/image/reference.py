"""Blank-form features, prepared once and cached by the reference bytes, the working grid, and the detector settings.

The cached raster is the blank after `normalize_to_form`, not the raw file. Align, refine, and the diagram interpreter all read that raster.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from dd1380.contract.hashing import sha256_bytes
from dd1380.contract.params import OrbParams
from dd1380.image.raster import Undecodable, decode_rgb, long_side, normalize_to_form
from dd1380.contract.results import Violation
from dd1380.contract.version import ASPECT_TOLERANCE


@dataclass(frozen=True)
class PreparedReference:
    content_hash: str
    width: int
    height: int
    source_width: int
    source_height: int
    rgb: np.ndarray
    points: np.ndarray
    descriptors: np.ndarray | None


class ReferenceCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[tuple[str, int, int, int, int], PreparedReference] = {}

    def get(self, image: bytes, nfeatures: int, work_long_side: int, working: tuple[int, int]) -> PreparedReference:
        key = (sha256_bytes(image), nfeatures, work_long_side, working[0], working[1])
        with self._lock:
            cached = self._items.get(key)
        if cached is not None:
            return cached
        prepared = prepare_reference(image, nfeatures, work_long_side, working)
        with self._lock:
            return self._items.setdefault(key, prepared)


def prepare_reference(image: bytes, nfeatures: int, work_long_side: int, working: tuple[int, int]) -> PreparedReference:
    import cv2

    raw, _format, _orientation, _detail = decode_rgb(image)
    source_height, source_width = raw.shape[:2]
    normalized, _mask = normalize_to_form(raw, working[0], working[1])
    gray = cv2.cvtColor(np.ascontiguousarray(normalized), cv2.COLOR_RGB2GRAY)
    small, scale = long_side(gray, work_long_side)
    orb = cv2.ORB_create(nfeatures)
    keys, descriptors = orb.detectAndCompute(small, None)
    if keys:
        points = np.array([[key.pt[0] / scale, key.pt[1] / scale] for key in keys], dtype=np.float64)
    else:
        points = np.zeros((0, 2), dtype=np.float64)
        descriptors = None
    return PreparedReference(
        content_hash=sha256_bytes(image),
        width=working[0],
        height=working[1],
        source_width=source_width,
        source_height=source_height,
        rgb=normalized,
        points=points,
        descriptors=None if descriptors is None else np.ascontiguousarray(descriptors),
    )


def check_reference(image: bytes, aspect: float, working: tuple[int, int]) -> list[Violation]:
    """Publisher check: the blank decodes, matches its aspect, and has stable structure."""

    defaults = OrbParams()
    try:
        prepared = prepare_reference(image, defaults.nfeatures, defaults.work_long_side, working)
    except Undecodable as exc:
        return [Violation(code="reference", path="image", message=f"Reference image does not decode: {exc}")]
    actual = prepared.source_width / prepared.source_height
    if abs(actual - aspect) / aspect > ASPECT_TOLERANCE:
        return [
            Violation(
                code="aspect",
                path="aspect_ratio",
                message=(
                    f"Reference pixels are {prepared.source_width}x{prepared.source_height} (aspect {actual:.4f}); "
                    f"declared aspect is {aspect:.4f}."
                ),
            )
        ]
    count = int(prepared.points.shape[0])
    if count < defaults.min_reference_keypoints:
        return [
            Violation(
                code="structure",
                path="image",
                message=f"Reference has {count} stable features; {defaults.min_reference_keypoints} are required.",
            )
        ]
    return []
