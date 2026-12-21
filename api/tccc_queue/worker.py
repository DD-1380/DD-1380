"""Run one uploaded card through the page pipeline and return BATDOK values."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from tccc_queue.server import JobFailed, JobResult
from tccc_queue.values import values_from_readings


def library_worker(form_path: str | Path, classifier=None, text_reader=None):
    """Recognize both sides with the readers that were passed in."""

    form = json.loads(Path(form_path).read_text())
    for side in form["sides"].values():
        image = side["reference"]["image"]
        if isinstance(image, str):
            side["reference"]["image"] = base64.b64decode(image)

    def run(job_id: str, front: bytes, back: bytes) -> JobResult:
        from dd1380.contract.definition import FormDefinition
        from dd1380.pipeline.artifacts import ArtifactStore
        from dd1380.pipeline.page import run_page
        from dd1380.stages.align import PinnedSide

        readings: list[dict] = []
        recognized = False
        for side_name, data in (("front", front), ("back", back)):
            definition = FormDefinition.model_validate(
                {"form_id": form["form_id"], "version": form["version"], "sides": {side_name: form["sides"][side_name]}}
            )
            side = definition.sides[side_name]
            pin = PinnedSide(definition.form_id, definition.version, definition.content_hash, side_name, side)
            page = run_page(
                data,
                [pin],
                artifacts=ArtifactStore(),
                classifier=classifier,
                text_reader=text_reader,
                job_id=job_id,
            )
            if page.readings:
                recognized = True
            for reading in page.readings.values():
                readings.append({"address": reading.address, "value": reading.value, "score": reading.score})
        if not recognized:
            raise JobFailed("couldn't find a card in the image")
        values, _score, _components = values_from_readings(readings)
        return JobResult(values)

    return run
