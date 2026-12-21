"""Immutable raster artifacts, retrieved by reference."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np


class MissingArtifact(KeyError):
    pass


class ArtifactStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, np.ndarray] = {}
        self._next = 0

    def put(self, array: np.ndarray) -> str:
        stored = np.array(array, copy=True)
        stored.setflags(write=False)
        with self._lock:
            self._next += 1
            ref = f"art_{self._next}"
            self._items[ref] = stored
        return ref

    def get(self, ref: str) -> np.ndarray:
        with self._lock:
            try:
                return self._items[ref]
            except KeyError as exc:
                raise MissingArtifact(ref) from exc
