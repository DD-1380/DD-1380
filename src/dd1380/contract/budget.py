"""Deadlines. A stage that passes its budget is failed(timeout) and its output is discarded."""

from __future__ import annotations

import time


class StageTimeout(Exception):
    pass


class Budget:
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.started = time.perf_counter()
        self.deadline = self.started + seconds

    def check(self) -> None:
        if time.perf_counter() > self.deadline:
            raise StageTimeout(f"Exceeded {self.seconds:.3f}s.")
