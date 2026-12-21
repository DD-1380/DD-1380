"""Page assembly helpers that do not touch rasters."""

from __future__ import annotations

from dd1380.contract.reasons import GroupReason, Status, code
from dd1380.contract.results import Card, PageResult, Reading, ReviewItem, StageReport
from dd1380.contract.version import CONTRACT_VERSION


def review(stages: dict[str, StageReport], readings: dict[str, Reading], groups) -> list[ReviewItem]:
    items: list[ReviewItem] = []
    for name, stage in stages.items():
        if stage.status == Status.OK:
            continue
        for reason in stage.reasons:
            if reason == "ok":
                continue
            items.append(ReviewItem(severity=stage.status.value, code=reason, scope="stage", stage=name))  # type: ignore[arg-type]
    for reading in readings.values():
        if reading.status == Status.OK:
            continue
        items.append(
            ReviewItem(
                severity=reading.status.value,  # type: ignore[arg-type]
                code=reading.reason,
                scope="reading",
                address=reading.address,
            )
        )
    for summary in groups.values():
        if summary.conflict:
            items.append(ReviewItem(severity="degraded", code=code(GroupReason.CONFLICT), scope="group", address=summary.address))
        if not summary.complete:
            items.append(ReviewItem(severity="degraded", code=code(GroupReason.INCOMPLETE), scope="group", address=summary.address))
    return items


def combine_pages(pages: list[PageResult]) -> Card:
    """Concatenate page results. Side-scoped addresses are the join key."""

    readings: dict = {}
    groups: dict = {}
    diagrams: dict = {}
    unhandled = []
    items = []
    for page in pages:
        for key, value in page.readings.items():
            if key in readings:
                raise ValueError(f"Address {key} appears on more than one page.")
            readings[key] = value
        for key, value in page.groups.items():
            if key in groups:
                raise ValueError(f"Address {key} appears on more than one page.")
            groups[key] = value
        for key, value in page.diagrams.items():
            if key in diagrams:
                raise ValueError(f"Address {key} appears on more than one page.")
            diagrams[key] = value
        unhandled.extend(page.unhandled)
        items.extend(page.review)
    return Card(
        contract_version=CONTRACT_VERSION,
        pages=list(pages),
        readings=readings,
        groups=groups,
        diagrams=diagrams,
        unhandled=unhandled,
        review=items,
    )
