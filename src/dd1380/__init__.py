"""Scan, align, and checkbox, diagram, and text interpretation for one page.

Contract version 1. Scoring is optional: give a source of truth and the
pipeline compares readings to it. A run without one does not score. The
contract, form publishing, images, stages, readers, and the pipeline each
live in their own package. Text is read only when a reader is supplied:
`dd1380.readers.trocr.TrocrTextModel` or `dd1380.readers.llm.LlmTextModel`.
Diagrams are read only when a reader is supplied, such as
`dd1380.readers.diagram.foreign_ink`.
Import the stage functions to run them alone; :class:`JobService` runs the page.
"""

from dd1380.contract.address import group_address, region_address, zone_address
from dd1380.contract.results import ScoreReport
from dd1380.contract.version import CONTRACT_VERSION
from dd1380.form.registry import Registry
from dd1380.pipeline.artifacts import ArtifactStore
from dd1380.pipeline.assemble import combine_pages
from dd1380.pipeline.fixture import synthetic_page
from dd1380.pipeline.jobs import AcceptanceError, JobConflict, JobService, Target, UnknownJob
from dd1380.pipeline.overlay import render_overlay
from dd1380.pipeline.page import run_page
from dd1380.pipeline.score import score_readings, summarize_scores
from dd1380.stages.align import PinnedSide, align
from dd1380.stages.checkbox import interpret_checkboxes
from dd1380.stages.diagram import interpret_diagrams
from dd1380.stages.scan import scan
from dd1380.stages.text import interpret_text

__all__ = [
    "CONTRACT_VERSION",
    "AcceptanceError",
    "ArtifactStore",
    "JobConflict",
    "JobService",
    "PinnedSide",
    "Registry",
    "ScoreReport",
    "Target",
    "UnknownJob",
    "align",
    "combine_pages",
    "group_address",
    "interpret_checkboxes",
    "interpret_diagrams",
    "interpret_text",
    "region_address",
    "render_overlay",
    "run_page",
    "scan",
    "score_readings",
    "summarize_scores",
    "synthetic_page",
    "zone_address",
]
