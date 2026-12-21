"""The text budget times the read. Loading a reader happens before that clock."""

from __future__ import annotations

import time

import numpy as np

from dd1380.contract.definition import TextRegion
from dd1380.contract.geometry import Rect
from dd1380.pipeline.fixture import synthetic_page
from dd1380.readers.text import TextGuess, TextManifest
from dd1380.stages.text import interpret_text


class _SlowLoader:
    def __init__(self) -> None:
        self.manifest = TextManifest(id="stub", version="1", family="trocr", reports_confidence=True)
        self.prepared = False

    def prepare(self) -> None:
        time.sleep(0.25)
        self.prepared = True

    def read_fields(self, fields):
        assert self.prepared
        return [TextGuess(text="A", score=0.99) for _ in fields]


def test_loading_the_reader_does_not_spend_the_text_budget():
    page = synthetic_page(width=200, height=100)
    ink = np.array(page.pixels, copy=True)
    ink[14:24, 40:70] = 0
    ink.setflags(write=False)
    page = page.model_copy(update={"pixels": ink})
    region = TextRegion(id="name", label="Name", geometry=Rect(x=0.1, y=0.1, width=0.4, height=0.2))
    result = interpret_text(page, [region], _SlowLoader(), overrides={"text.time_budget_s": 0.1})
    assert result.stage.detail is None
    assert result.readings["front/name"].value == "A"
