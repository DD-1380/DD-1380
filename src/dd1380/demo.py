"""Visual scan of one document.

Pick a side and upload that side's photo. The page runs through scan, align,
and whichever readers were configured. This demo, and only this demo, scores
the scan against a JSON file in ``demo_store`` whose name matches the photo.
That store is not part of a normal scan.

Run it with ``python -m dd1380.demo --form forms/dd1380.json`` after installing
the ``demo`` extra. Checkbox, text, and diagram readers are the ones passed
to :func:`use_models`.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from dd1380.checklist import checklist_text
from dd1380.contract.definition import FormDefinition
from dd1380.form.registry import Registry
from dd1380.image.raster import Undecodable, decode_rgb
from dd1380.pipeline.jobs import AcceptanceError, JobService, Target
from dd1380.pipeline.overlay import render_overlay

_form: FormDefinition | None = None
_service: JobService | None = None
_STORE = Path(__file__).resolve().parent / "demo_store"
_WAIT_S = 1800.0


def use_models(
    classifier=None,
    text_reader=None,
    diagram_reader=None,
) -> None:
    """Readers used by later scans."""

    global _service
    if _form is None:
        raise RuntimeError("Load a form before choosing readers.")
    _service = JobService(
        Registry(),
        classifier=classifier,
        text_reader=text_reader,
        diagram_reader=diagram_reader,
    )


def load_form(path: str | Path) -> FormDefinition:
    """Read a form file. Reference images stored as base64 become bytes."""

    global _form
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    for side in raw.get("sides", {}).values():
        reference = side.get("reference")
        if isinstance(reference, dict) and isinstance(reference.get("image"), str):
            reference["image"] = base64.b64decode(reference["image"])
        for region in side.get("regions", []):
            if isinstance(region.get("template"), str):
                region["template"] = base64.b64decode(region["template"])
    _form = FormDefinition.model_validate(raw)
    return _form


def scan(photo: str | None, side: str):
    """Scan one uploaded photo as ``side`` and score it from the demo store."""

    if _form is None or _service is None:
        return _stopped("The demo has no form loaded.")
    if side not in _form.sides:
        return _stopped(f"{side} is not a side of this form.")
    if not photo:
        return _stopped("Upload the document photo.")
    try:
        photo_bytes = Path(photo).read_bytes()
        capture, _fmt, _orientation, _detail = decode_rgb(photo_bytes)
        truth, card = _store_truth(photo)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError, Undecodable) as exc:
        return _stopped(str(exc))

    try:
        job_id = _service.submit(
            photo_bytes,
            [Target(inline=_form, side=side)],
            overrides={"job.wait_budget_s": _WAIT_S, "text.time_budget_s": _WAIT_S},
            truth=truth,
        )
    except AcceptanceError as exc:
        lines = [f"- `{item.path}`: {item.message}" for item in exc.violations]
        return _stopped("The form was not accepted.\n\n" + "\n".join(lines))

    snapshot = _service.wait(job_id, timeout_s=_WAIT_S)
    if snapshot.page is None:
        return _stopped(snapshot.error or "The scan did not finish.")
    page = snapshot.page
    summary = f"**{side}** — **{page.status}** — {', '.join(page.reasons) or 'ok'}"
    if truth is not None:
        summary += f"\n\nDemo store `{card}.json`."
    if snapshot.error:
        summary += f"\n\n{snapshot.error}"
    readings = _reading_rows(page.readings)
    scored = checklist_text(page.readings, truth)
    if page.raster_ref is None or page.registration is None:
        return summary, scored, readings, _mismatch_rows(snapshot.score), None, None

    rectified = _show(_service.artifacts.get(page.raster_ref))
    overlay = _show(
        render_overlay(
            rectified,
            space="form",
            side_name=page.registration.side,
            side=_form.sides[side],
            readings=page.readings,
            diagrams=page.diagrams,
            registration=page.registration,
        )
    )
    return summary, scored, readings, _mismatch_rows(snapshot.score), rectified, overlay


def _store_truth(photo: str) -> tuple[dict | None, str]:
    """Truth for this demo photo. The name is the file stem, without a leading ``#``."""

    name = Path(photo).stem
    if name.startswith("#"):
        name = name[1:]
    path = _STORE / f"{name}.json"
    if not path.is_file():
        return None, name
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path.name} is not a JSON object.")
    nested = loaded.get("truth")
    if isinstance(nested, dict):
        return nested, name
    return loaded, name


def _reading_rows(readings: dict) -> list[list]:
    rows = []
    for address in sorted(readings):
        reading = readings[address]
        value = reading.value
        if isinstance(value, bool):
            shown = "marked" if value else "clear"
        else:
            shown = "" if value is None else str(value)
        rows.append([address, reading.kind, reading.status, shown])
    return rows


def _mismatch_rows(score) -> list[list]:
    if score is None:
        return []
    rows = []
    for field in score.fields:
        if field.match:
            continue
        rows.append([field.address, _shown(field.expected), _shown(field.actual)])
    return rows


def _shown(value) -> str:
    if isinstance(value, bool):
        return "marked" if value else "clear"
    if isinstance(value, list):
        return ", ".join(value)
    return "" if value is None else str(value)


def _show(image: np.ndarray) -> np.ndarray:
    array = np.array(image, copy=True)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    return array


def _stopped(message: str):
    return message, "", [], [], None, None


def build():
    import gradio as gr

    sides = [] if _form is None else sorted(_form.sides)
    with gr.Blocks(title="Document scan") as demo:
        gr.Markdown(
            "Upload one side of a filled document. "
            "**Front** and **Back** scan that photo against the matching side of the loaded form. "
            "The line above the readings is one point for each stored field. "
            f"Sides on this form: {', '.join(sides) or 'none'}."
        )
        photo = gr.Image(label="Document photo", type="filepath")
        with gr.Row():
            front = gr.Button("Front")
            back = gr.Button("Back")
        summary = gr.Markdown()
        score = gr.Markdown()
        readings = gr.Dataframe(
            headers=["address", "kind", "status", "value"],
            datatype=["str", "str", "str", "str"],
            type="array",
            interactive=False,
            label="Readings",
        )
        mismatches = gr.Dataframe(
            headers=["address", "expected", "actual"],
            datatype=["str", "str", "str"],
            type="array",
            interactive=False,
            label="Score mismatches",
        )
        with gr.Row():
            rectified = gr.Image(label="Rectified page")
            overlay = gr.Image(label="Readings on the rectified page")
        outputs = [summary, score, readings, mismatches, rectified, overlay]

        def scan_front(image):
            return scan(image, "front")

        def scan_back(image):
            return scan(image, "back")

        front.click(scan_front, inputs=photo, outputs=outputs)
        back.click(scan_back, inputs=photo, outputs=outputs)
    return demo


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--form", required=True, help="Form definition JSON")
    parser.add_argument("--checkbox", help="Path to checkbox_CNN.keras")
    parser.add_argument("--text-model", help="TrOCR model id or local directory")
    parser.add_argument("--beams", type=int, default=1)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--server-name", default="127.0.0.1")
    args = parser.parse_args()
    try:
        import gradio as gr  # noqa: F401
    except ImportError as exc:
        raise SystemExit("Install the demo extra: pip install 'dd1380[demo]'") from exc

    load_form(args.form)
    classifier = text_reader = None
    if args.checkbox:
        from dd1380.readers.keras import legacy_cnn_manifest, load_keras_classifier

        classifier = load_keras_classifier(args.checkbox, legacy_cnn_manifest())
    if args.text_model:
        from dd1380.readers.trocr import TrocrTextModel

        text_reader = TrocrTextModel(args.text_model, beams=args.beams, batch_size=8)
        text_reader.prepare()
    from dd1380.readers.diagram import foreign_ink

    use_models(
        classifier,
        text_reader,
        foreign_ink(),
    )
    build().launch(share=args.share, server_name=args.server_name, server_port=7860)


if __name__ == "__main__":
    main()
