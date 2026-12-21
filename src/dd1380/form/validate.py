"""Publish-time checks. Every violation is returned; the first one does not stop the rest."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import ValidationError
from shapely.geometry import Polygon, box
from shapely.validation import explain_validity

from dd1380.contract.definition import DiagramRegion, FormDefinition, Side
from dd1380.contract.geometry import inside_unit_square
from dd1380.image.raster import Undecodable, decode_rgb
from dd1380.contract.results import Violation
from dd1380.contract.version import ASPECT_TOLERANCE, MIN_AREA

Prepare = Callable[[bytes, float, tuple[int, int]], list[Violation]]


def _schema_violations(data: object) -> tuple[FormDefinition | None, list[Violation]]:
    try:
        payload = data.model_dump(mode="python") if isinstance(data, FormDefinition) else data
        model = FormDefinition.model_validate(payload)
    except ValidationError as exc:
        violations = [
            Violation(code="schema", path=".".join(str(part) for part in error["loc"]), message=error["msg"])
            for error in exc.errors()
        ]
        return None, violations
    return model, []


def validate(data: object, prepare: Prepare | None = None) -> tuple[FormDefinition | None, list[Violation]]:
    model, violations = _schema_violations(data)
    if model is None:
        return None, violations
    for side_name, side in model.sides.items():
        violations.extend(_side_violations(side_name, side))
        if prepare is not None:
            found = prepare(side.reference.image, side.reference.aspect_ratio, (side.working_resolution.width, side.working_resolution.height))
            for item in found:
                violations.append(Violation(code=item.code, path=f"sides.{side_name}.reference.{item.path}", message=item.message))
    return model, violations


def _side_violations(side_name: str, side: Side) -> list[Violation]:
    violations: list[Violation] = []
    prefix = f"sides.{side_name}"
    seen: dict[str, str] = {}

    def claim(identifier: str, path: str) -> None:
        if identifier in seen:
            violations.append(
                Violation(
                    code="duplicate_id",
                    path=path,
                    message=f"{identifier} is already used at {seen[identifier]}.",
                )
            )
        else:
            seen[identifier] = path

    aspect = side.reference.aspect_ratio
    resolution = side.working_resolution
    if abs(resolution.aspect - aspect) / aspect > ASPECT_TOLERANCE:
        violations.append(
            Violation(
                code="aspect",
                path=f"{prefix}.working_resolution",
                message=(
                    f"Working resolution aspect {resolution.aspect:.4f} differs from declared "
                    f"{aspect:.4f} by more than {ASPECT_TOLERANCE:.0%}."
                ),
            )
        )

    for region in side.regions:
        path = f"{prefix}.regions.{region.id}"
        claim(region.id, path)
        if not inside_unit_square(region.geometry) or region.geometry.area <= MIN_AREA:
            violations.append(
                Violation(
                    code="geometry",
                    path=f"{path}.geometry",
                    message="Region geometry must lie in the unit square and have positive area.",
                )
            )
        if isinstance(region, DiagramRegion):
            violations.extend(_diagram_violations(path, region))
            if region.template is not None:
                try:
                    decode_rgb(region.template)
                except Undecodable as exc:
                    violations.append(Violation(code="template", path=f"{path}.template", message=str(exc)))

    checkbox_ids = {region.id for region in side.regions if region.kind == "checkbox"}
    for group in side.groups:
        path = f"{prefix}.groups.{group.id}"
        claim(group.id, path)
        for member in group.members:
            if member not in checkbox_ids:
                violations.append(
                    Violation(
                        code="group_member",
                        path=path,
                        message=f"{member} is not a checkbox on this side.",
                    )
                )
    return violations


def _diagram_violations(path: str, region: DiagramRegion) -> list[Violation]:
    violations: list[Violation] = []
    rect = region.geometry
    frame = box(rect.x, rect.y, rect.x + rect.width, rect.y + rect.height)
    zone_ids: set[str] = set()
    for zone in region.zones:
        zone_path = f"{path}.zones.{zone.id}"
        if zone.id in zone_ids:
            violations.append(Violation(code="duplicate_id", path=zone_path, message=f"Zone {zone.id} is repeated."))
        zone_ids.add(zone.id)
        polygon = Polygon(zone.polygon)
        if not polygon.is_valid:
            violations.append(
                Violation(code="geometry", path=zone_path, message=f"Zone polygon is invalid: {explain_validity(polygon)}.")
            )
            continue
        if polygon.area <= MIN_AREA:
            violations.append(Violation(code="geometry", path=zone_path, message="Zone polygon must have positive area."))
        if not frame.buffer(1e-8).covers(polygon):
            violations.append(Violation(code="geometry", path=zone_path, message="Zone polygon must lie inside its diagram."))
    return violations
