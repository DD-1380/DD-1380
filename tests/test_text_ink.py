"""Blank rules stay unread. Gray paper does not hide real strokes."""

from __future__ import annotations

import numpy as np

from dd1380.stages.text import _drop_rule_dash, _handwriting


def test_a_printed_rule_is_not_handwriting():
    image = np.full((40, 160, 3), 255, np.uint8)
    image[20, :] = 0
    assert _handwriting(image) is False


def test_a_short_stroke_is_handwriting():
    image = np.full((40, 160, 3), 255, np.uint8)
    image[10:25, 40:90] = 0
    assert _handwriting(image) is True


def test_a_stroke_on_gray_paper_is_handwriting():
    image = np.full((48, 158, 3), 140, np.uint8)
    image[20, :] = 40
    image[8:18, 30:70] = 30
    assert _handwriting(image) is True


def test_a_rule_on_gray_paper_is_blank():
    image = np.full((48, 158, 3), 140, np.uint8)
    image[20, :] = 40
    assert _handwriting(image) is False
