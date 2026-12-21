"""The side of the scripting layer the pipeline talks to.

:class:`Hooks` turns pipeline objects into plain data, fires the matching
events, and applies the edits a script made back onto the objects. With no
engine, or with no script listening, every method is a cheap pass-through, so
the pipeline calls it unconditionally.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from dd1380.contract.reasons import Status
from dd1380.contract.results import JobSnapshot, PageResult, Reading, StageReport
from dd1380.pipeline.assemble import review
from dd1380.scripting.engine import HookAbort, HookOutcome, ScriptEngine, ScriptError
from dd1380.scripting.events import REQUIRED_STAGES, stage_events

log = logging.getLogger("dd1380.scripting")

R = TypeVar("R")

_STAGE_FIELDS = ("readings", "groups", "diagrams", "location", "quality", "registration")


class Hooks:
    def __init__(self, engine: ScriptEngine | None = None) -> None:
        self.engine = engine

    @property
    def enabled(self) -> bool:
        return self.engine is not None

    @property
    def fingerprint(self) -> str:
        """Part of the job cache key: results made under other scripts are not reused."""

        return "" if self.engine is None else self.engine.fingerprint

    def _wants(self, *names: str) -> bool:
        return self.engine is not None and self.engine.has_handlers(names)

    # -- jobs ------------------------------------------------------------------

    def job_submit(
        self,
        *,
        client_job_id: str | None,
        capture_hash: str,
        size: int,
        targets: list[Any],
        overrides: dict[str, Any],
    ) -> dict[str, Any]:
        """Scripts may edit the overrides or reject the job. Returns the overrides to use."""

        if not self._wants("job_submit"):
            return overrides
        outcome = self.engine.fire(  # type: ignore[union-attr]
            "job_submit",
            {
                "client_job_id": client_job_id,
                "capture_hash": capture_hash,
                "size": size,
                "targets": [_target(item) for item in targets],
            },
            overrides=overrides,
            allow=("abort",),
        )
        outcome.raise_if_aborted()
        return {**overrides, **outcome.overrides}

    def before_job(
        self, job_id: str, *, client_job_id: str | None, capture_hash: str, overrides: Mapping[str, Any]
    ) -> None:
        if not self._wants("before_job"):
            return
        outcome = self.engine.fire(  # type: ignore[union-attr]
            "before_job",
            {
                "job_id": job_id,
                "client_job_id": client_job_id,
                "capture_hash": capture_hash,
                "overrides": dict(overrides),
            },
            allow=("abort",),
        )
        outcome.raise_if_aborted()

    def after_job(self, snapshot: JobSnapshot, *, cached: bool = False) -> None:
        """Runs after the results are published, so a slow script never delays a waiting caller."""

        if not self._wants("after_job"):
            return
        data = _json(snapshot)
        data["cached"] = cached
        self.engine.fire("after_job", data, context={"job_id": snapshot.job_id})  # type: ignore[union-attr]

    # -- pages -------------------------------------------------------------------

    def before_page(
        self, job_id: str, *, capture_hash: str, pins: list[Any], overrides: dict[str, Any]
    ) -> None:
        """Scripts may edit ``overrides`` in place or abort the page."""

        if not self._wants("before_page"):
            return
        outcome = self.engine.fire(  # type: ignore[union-attr]
            "before_page",
            {"capture_hash": capture_hash, "pins": [_pin(pin) for pin in pins]},
            overrides=overrides,
            allow=("abort",),
            context={"job_id": job_id},
        )
        outcome.raise_if_aborted()
        overrides.update(outcome.overrides)

    def after_page(self, page: PageResult) -> PageResult:
        """Post-process a finished page. Scripts may rewrite readings, status, and reasons."""

        if not self._wants("after_page"):
            return page
        outcome = self.engine.fire(  # type: ignore[union-attr]
            "after_page",
            _json(page),
            mutable=("readings", "status", "reasons"),
            allow=("abort",),
            context={"job_id": page.identity.job_id},
        )
        outcome.raise_if_aborted()
        if not outcome.data:
            return page
        changes = self._validated(
            outcome.data,
            {
                "readings": _readings,
                "status": Status,
                "reasons": list,
            },
        )
        for key, value in changes.items():
            setattr(page, key, value)
        if "readings" in changes:
            page.review = review(page.stages, page.readings, page.groups)
        return page

    # -- stages ------------------------------------------------------------------

    def run_stage(
        self,
        name: str,
        run: Callable[[dict[str, Any]], R],
        overrides: dict[str, Any],
        *,
        job_id: str | None = None,
        side: str | None = None,
        info: Mapping[str, Any] | None = None,
    ) -> R | None:
        """Run one stage between its hooks.

        ``run`` receives the overrides to use. Returns ``None`` when a script
        skipped the stage; the caller decides what a skipped stage looks like.
        Edits a script makes to ``overrides`` in ``before_<stage>`` are written
        into the dict passed here, so they carry to whatever uses it next.
        """

        before = stage_events("before", name)
        after = stage_events("after", name)
        if not self._wants(*before, *after):
            return run(overrides)
        engine = self.engine
        assert engine is not None
        context = {"job_id": job_id, "stage": name, "side": side}
        skippable = name not in REQUIRED_STAGES
        attempt = 0
        while True:
            outcome = engine.fire(
                before,
                dict(info or {}),
                overrides=overrides,
                allow=("skip", "abort") if skippable else ("abort",),
                attempt=attempt,
                context=context,
            )
            outcome.raise_if_aborted()
            overrides.update(outcome.overrides)
            if outcome.action == "skip":
                return None
            result = run(overrides)
            payload = _stage_payload(result)
            outcome = engine.fire(
                after,
                payload,
                mutable=[key for key in ("stage", "readings") if key in payload],
                allow=("retry", "abort"),
                attempt=attempt,
                context=context,
            )
            outcome.raise_if_aborted()
            if outcome.action == "retry":
                if attempt < engine.max_retries:
                    attempt += 1
                    continue
                log.warning("%s: script asked for a retry after %d attempts; keeping the result", name, attempt + 1)
            self._apply_stage(result, outcome)
            return result

    def _apply_stage(self, result: Any, outcome: HookOutcome) -> None:
        if not outcome.data:
            return
        changes = self._validated(outcome.data, {"stage": StageReport.model_validate, "readings": _readings})
        if "stage" in changes:
            stage: StageReport = changes["stage"]
            result.stage = stage
            result.status = stage.status
            result.reasons = list(stage.reasons)
        if "readings" in changes:
            result.readings = changes["readings"]

    def _validated(self, data: dict[str, Any], builders: Mapping[str, Callable[[Any], Any]]) -> dict[str, Any]:
        """Turn a script's edits back into typed values. A bad edit is dropped and reported."""

        built: dict[str, Any] = {}
        for key, value in data.items():
            try:
                built[key] = builders[key](value)
            except (ValidationError, ValueError, TypeError) as exc:
                message = f"script edit to {key!r} rejected: {exc}"
                log.warning(message)
                if self.engine is not None and self.engine.strict:
                    raise ScriptError(message) from exc
        return built


def _readings(value: Mapping[str, Any]) -> dict[str, Reading]:
    return {address: Reading.model_validate(reading) for address, reading in value.items()}


def _stage_payload(result: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"stage": _json(result.stage)}
    for name in _STAGE_FIELDS:
        value = getattr(result, name, None)
        if value is not None:
            payload[name] = _json(value)
    return payload


def _json(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    return value


def _target(target: Any) -> dict[str, Any]:
    get = (lambda key: getattr(target, key, None)) if isinstance(target, BaseModel) else target.get
    return {
        "form_id": get("form_id"),
        "version": get("version"),
        "side": get("side"),
        "inline": get("inline") is not None,
    }


def _pin(pin: Any) -> dict[str, Any]:
    return {
        "form_id": pin.form_id,
        "version": pin.version,
        "content_hash": pin.content_hash,
        "side": pin.side_name,
    }


__all__ = ["HookAbort", "Hooks"]
