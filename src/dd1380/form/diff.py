"""Diff a definition against the previously published version."""

from __future__ import annotations

from dd1380.contract.definition import FormDefinition, Group, Region
from dd1380.contract.results import BreakingChange, DefinitionDiff, RegionChange


def _region_map(definition: FormDefinition) -> dict[tuple[str, str], Region]:
    found: dict[tuple[str, str], Region] = {}
    for side_name, side in definition.sides.items():
        for region in side.regions:
            found[(side_name, region.id)] = region
    return found


def _group_map(definition: FormDefinition) -> dict[tuple[str, str], Group]:
    found: dict[tuple[str, str], Group] = {}
    for side_name, side in definition.sides.items():
        for group in side.groups:
            found[(side_name, group.id)] = group
    return found


def _same_region(old: Region, new: Region) -> bool:
    return old.model_dump(mode="python") == new.model_dump(mode="python")


def _same_group(old: Group, new: Group) -> bool:
    return old.model_dump(mode="python") == new.model_dump(mode="python")


def diff_definitions(previous: FormDefinition | None, current: FormDefinition) -> tuple[DefinitionDiff, list[BreakingChange]]:
    old_regions = {} if previous is None else _region_map(previous)
    new_regions = _region_map(current)
    changes: list[RegionChange] = []
    breaking: list[BreakingChange] = []

    for key in sorted(set(old_regions) | set(new_regions)):
        side, region_id = key
        old = old_regions.get(key)
        new = new_regions.get(key)
        if old is None and new is not None:
            changes.append(RegionChange(side=side, region_id=region_id, change="added", new_kind=new.kind))
            continue
        if new is None and old is not None:
            changes.append(RegionChange(side=side, region_id=region_id, change="removed", old_kind=old.kind))
            breaking.append(BreakingChange(code="region_removed", side=side, region_id=region_id))
            continue
        assert old is not None and new is not None
        if old.kind != new.kind:
            changes.append(
                RegionChange(
                    side=side,
                    region_id=region_id,
                    change="kind_changed",
                    old_kind=old.kind,
                    new_kind=new.kind,
                )
            )
            breaking.append(BreakingChange(code="kind_changed", side=side, region_id=region_id))
        elif not _same_region(old, new):
            changes.append(
                RegionChange(
                    side=side,
                    region_id=region_id,
                    change="modified",
                    old_kind=old.kind,
                    new_kind=new.kind,
                )
            )

    old_groups = {} if previous is None else _group_map(previous)
    new_groups = _group_map(current)
    added: list[str] = []
    removed: list[str] = []
    modified: list[str] = []
    for key in sorted(set(old_groups) | set(new_groups)):
        address = f"{key[0]}/{key[1]}"
        old = old_groups.get(key)
        new = new_groups.get(key)
        if old is None:
            added.append(address)
        elif new is None:
            removed.append(address)
        elif not _same_group(old, new):
            modified.append(address)

    report = DefinitionDiff(
        previous_version=None if previous is None else previous.version,
        regions=changes,
        groups_added=added,
        groups_removed=removed,
        groups_modified=modified,
    )
    return report, breaking
