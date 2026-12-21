"""Field locations from a static source document.

The document is the checked form description: blocks, lines, and words, with
each field box already in form space. Printed words are not fields. A word
whose value starts with ``field_image_`` is a checkbox. Any other ``field_``
word is text. The id drops that prefix. When two fields would share an id,
the checkbox keeps the ``image_`` distinction from the source name.
"""

from __future__ import annotations

import base64
import json
import re
from collections import Counter
from pathlib import Path

_ID = re.compile(r"^[a-z][a-z0-9_]*$")


def field_locations(document: dict) -> list[dict]:
    """Return one region dict per field box, in reading order."""

    drafts: list[dict] = []
    for block in document.get("blocks") or []:
        for line in block.get("lines") or []:
            for word in line.get("words") or []:
                region = _region(word)
                if region is not None:
                    drafts.append(region)
    stems = Counter(item["id"] for item in drafts)
    located: list[dict] = []
    for item in drafts:
        region_id = item["source_id"] if stems[item["id"]] > 1 and item["kind"] == "checkbox" else item["id"]
        located.append(
            {
                "id": region_id,
                "kind": item["kind"],
                "label": region_id.replace("_", " "),
                "geometry": item["geometry"],
            }
        )
    located.sort(key=lambda item: (item["geometry"]["y"], item["geometry"]["x"], item["id"]))
    return located


def load_field_locations(path: str | Path) -> list[dict]:
    document = json.loads(Path(path).read_text())
    if not isinstance(document, dict):
        raise ValueError("The static field document must be a JSON object.")
    return field_locations(document)


def alignment_document(
    sides: dict[str, tuple[dict, bytes, tuple[int, int]]],
    *,
    form_id: str = "dd1380",
    version: str = "1",
) -> dict:
    """Turn legacy field documents into the form definition alignment reads.

    Each side is ``(document, blank_bytes, (width, height))``. Rectangles are
    the legacy field boxes in form space. The blank's pixel size is the
    working grid. Printed words are not regions.
    """

    if not _ID.fullmatch(form_id):
        raise ValueError(f"form_id {form_id!r} is not an id.")
    if not sides:
        raise ValueError("A form needs at least one side.")
    return {
        "form_id": form_id,
        "version": version,
        "sides": {name: _alignment_side(name, document, image, size) for name, (document, image, size) in sides.items()},
    }


def _alignment_side(name: str, document: dict, image: bytes, size: tuple[int, int]) -> dict:
    if not _ID.fullmatch(name):
        raise ValueError(f"Side name {name!r} is not an id.")
    if not isinstance(document, dict):
        raise ValueError(f"The {name} field document must be a JSON object.")
    width, height = size
    if width < 1 or height < 1:
        raise ValueError(f"The {name} blank has no pixels.")
    if not image:
        raise ValueError(f"The {name} blank image is empty.")
    regions = field_locations(document)
    for region in regions:
        if not _ID.fullmatch(region["id"]):
            raise ValueError(f"{name} field {region['id']!r} is not an id.")
    return {
        "reference": {
            "aspect_ratio": width / height,
            "image": base64.b64encode(image).decode("ascii"),
        },
        "working_resolution": {"width": width, "height": height},
        "regions": regions,
    }


def _region(word: dict) -> dict | None:
    value = str(word.get("value") or "").strip().lower()
    if not value.startswith("field_"):
        return None
    if value.startswith("field_image_"):
        kind = "checkbox"
        region_id = value.removeprefix("field_image_")
        source_id = value.removeprefix("field_")
    else:
        kind = "text"
        region_id = value.removeprefix("field_")
        source_id = region_id
    if not region_id:
        return None
    geometry = _box(word.get("geometry"))
    if geometry is None:
        return None
    return {"id": region_id, "source_id": source_id, "kind": kind, "geometry": geometry}


def _box(geometry: object) -> dict[str, float] | None:
    if not isinstance(geometry, (list, tuple)) or len(geometry) != 2:
        return None
    start, end = geometry
    if not isinstance(start, (list, tuple)) or not isinstance(end, (list, tuple)):
        return None
    if len(start) != 2 or len(end) != 2:
        return None
    x0, y0 = float(start[0]), float(start[1])
    x1, y1 = float(end[0]), float(end[1])
    x, y = min(x0, x1), min(y0, y1)
    width, height = abs(x1 - x0), abs(y1 - y0)
    x = min(max(x, 0.0), 1.0)
    y = min(max(y, 0.0), 1.0)
    width = min(width, 1.0 - x)
    height = min(height, 1.0 - y)
    if width <= 0 or height <= 0:
        return None
    return {"x": x, "y": y, "width": width, "height": height}
