"""Closed reason vocabularies. Free text never substitutes for one of these."""

from enum import StrEnum


class Status(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"
    FAILED = "failed"


class ScanReason(StrEnum):
    OK = "ok"
    UNDECODABLE = "undecodable"
    CARD_NOT_FOUND = "card_not_found"
    MULTIPLE_CANDIDATES = "multiple_candidates"
    TIMEOUT = "timeout"


class AlignReason(StrEnum):
    OK = "ok"
    NO_MATCH = "no_match"
    AMBIGUOUS_TARGET = "ambiguous_target"
    IMPLAUSIBLE_GEOMETRY = "implausible_geometry"
    MARGINAL_FIT = "marginal_fit"
    PARTIAL_CARD = "partial_card"
    LOW_RESOLUTION = "low_resolution"
    TIMEOUT = "timeout"


class CheckboxReason(StrEnum):
    OK = "ok"
    LOW_CONFIDENCE = "low_confidence"
    POOR_IMAGE = "poor_image"
    OUT_OF_FRAME = "out_of_frame"
    STAGE_FAILED = "stage_failed"


class TextReason(StrEnum):
    OK = "ok"
    LOW_CONFIDENCE = "low_confidence"
    POOR_IMAGE = "poor_image"
    OUT_OF_FRAME = "out_of_frame"
    STAGE_FAILED = "stage_failed"


class DiagramReason(StrEnum):
    OK = "ok"
    LOW_CONFIDENCE = "low_confidence"
    POOR_IMAGE = "poor_image"
    POOR_REGISTRATION = "poor_registration"
    NOISY = "noisy"
    OUT_OF_FRAME = "out_of_frame"
    STAGE_FAILED = "stage_failed"


class InterpreterStageReason(StrEnum):
    OK = "ok"
    READING_FAILED = "reading_failed"
    STAGE_FAILED = "stage_failed"
    TIMEOUT = "timeout"


class PageReason(StrEnum):
    OK = "ok"
    UNDECODABLE = "undecodable"
    TIMEOUT = "timeout"
    NO_MATCH = "no_match"
    AMBIGUOUS_TARGET = "ambiguous_target"
    IMPLAUSIBLE_GEOMETRY = "implausible_geometry"
    MARGINAL_FIT = "marginal_fit"
    PARTIAL_CARD = "partial_card"
    INTERPRETER_DEGRADED = "interpreter_degraded"
    INTERPRETER_FAILED = "interpreter_failed"


class GroupReason(StrEnum):
    CONFLICT = "conflict"
    INCOMPLETE = "incomplete"


def code(value: StrEnum) -> str:
    return str(value)
