"""Jobs. The client id is an idempotency key; results are cached and pins do not move."""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path

from pydantic import ValidationError, model_validator

from dd1380.stages.align import PinnedSide
from dd1380.pipeline.artifacts import ArtifactStore
from dd1380.contract.definition import FormDefinition
from dd1380.contract.hashing import key_hash, sha256_bytes
from dd1380.readers.checkbox import Classifier, with_overrides
from dd1380.readers.diagram import DiagramReader
from dd1380.pipeline.page import run_page
from dd1380.contract.params import (
    checkbox_manifest_picks,
    checkbox_params,
    check_overrides,
    diagram_method_params,
    effective_alignment,
    effective_diagram,
    job_params,
    orb_params,
    scan_params,
    text_params,
)
from dd1380.image.reference import ReferenceCache
from dd1380.form.registry import Registry
from dd1380.contract.judge import judge_page
from dd1380.contract.results import JobSnapshot, PageIdentity, PageResult, ScoreReport, StageReport, Violation
from dd1380.contract.version import CONTRACT_VERSION, JOB_VERSION
from dd1380.contract.geometry import StrictModel
from dd1380.pipeline.score import score_readings
from dd1380.readers.text import TextReader, manifest_with_overrides
from dd1380.scripting.engine import HookAbort
from dd1380.scripting.hooks import Hooks


class Target(StrictModel):
    form_id: str | None = None
    version: str | None = None
    side: str | None = None
    inline: FormDefinition | None = None

    @model_validator(mode="after")
    def _one_source(self) -> Target:
        if (self.form_id is None) == (self.inline is None):
            raise ValueError("Provide a form_id or an inline definition.")
        if self.inline is not None and self.version is not None:
            raise ValueError("An inline definition carries its own version.")
        return self


class AcceptanceError(Exception):
    def __init__(self, violations: list[Violation]):
        self.violations = violations
        super().__init__("; ".join(item.message for item in violations))


class JobConflict(Exception):
    def __init__(self, client_job_id: str):
        self.client_job_id = client_job_id
        super().__init__(f"{client_job_id} was already submitted with different bytes.")


class UnknownJob(KeyError):
    pass


class _Record:
    def __init__(
        self,
        job_id: str,
        client_job_id: str | None,
        capture_hash: str,
        wait_budget_s: float,
        truth: Mapping[str, object] | None,
    ) -> None:
        self.job_id = job_id
        self.client_job_id = client_job_id
        self.capture_hash = capture_hash
        self.wait_budget_s = wait_budget_s
        self.truth = None if truth is None else dict(truth)
        self.stages: dict[str, StageReport] = {}
        self.page: PageResult | None = None
        self.score: ScoreReport | None = None
        self.error: str | None = None
        self.done = threading.Event()

    def snapshot(self) -> JobSnapshot:
        return JobSnapshot(
            job_id=self.job_id,
            client_job_id=self.client_job_id,
            execution="done" if self.done.is_set() else "running",
            contract_version=CONTRACT_VERSION,
            capture_hash=self.capture_hash,
            stages=dict(self.stages),
            page=self.page.model_copy(deep=True) if self.page is not None else None,
            score=self.score.model_copy(deep=True) if self.score is not None else None,
            error=self.error,
        )


class JobService:
    def __init__(
        self,
        registry: Registry,
        artifacts: ArtifactStore | None = None,
        classifier: Classifier | None = None,
        text_reader: TextReader | None = None,
        diagram_reader: DiagramReader | None = None,
        pipeline: Callable[..., PageResult] | None = None,
        hooks: Hooks | None = None,
    ) -> None:
        self._hooks = hooks or Hooks()
        if self._hooks.engine is not None:
            self._hooks.engine.bind(enqueue=self._enqueue_spec, job=self._job_state)
        self._registry = registry
        self._artifacts = artifacts or ArtifactStore()
        self._classifier = classifier
        self._text_reader = text_reader
        self._diagram_reader = diagram_reader
        self._pipeline = pipeline or run_page
        self._cache_store = ReferenceCache()
        self._lock = threading.Lock()
        self._jobs: dict[str, _Record] = {}
        self._client: dict[str, tuple[str, str]] = {}
        self._results: dict[str, PageResult] = {}

    @property
    def artifacts(self) -> ArtifactStore:
        return self._artifacts

    def submit(
        self,
        data: bytes,
        targets: list[Target],
        overrides: dict | None = None,
        client_job_id: str | None = None,
        truth: Mapping[str, object] | None = None,
    ) -> str:
        overrides = dict(overrides or {})
        digest = sha256_bytes(data)
        with self._lock:
            existing = self._reserved(client_job_id, digest)
            if existing is not None:
                return existing
        try:
            overrides = self._hooks.job_submit(
                client_job_id=client_job_id,
                capture_hash=digest,
                size=len(data),
                targets=list(targets),
                overrides=overrides,
            )
        except HookAbort as exc:
            raise AcceptanceError([Violation(code="hook", path="job", message=exc.reason)]) from exc
        pins = self._accept(targets, overrides)
        wait = job_params(overrides).wait_budget_s
        job_id = str(uuid.uuid4())
        record = _Record(job_id, client_job_id, digest, wait, truth)
        cache_key = _cache_key(
            digest, pins, overrides, self._classifier, self._text_reader, self._diagram_reader, self._hooks.fingerprint
        )
        with self._lock:
            existing = self._reserved(client_job_id, digest)
            if existing is not None:
                return existing
            self._jobs[job_id] = record
            if client_job_id is not None:
                self._client[client_job_id] = (digest, job_id)
            cached = self._results.get(cache_key)
        if cached is not None:
            page = cached.model_copy(deep=True)
            page.identity = page.identity.model_copy(update={"job_id": job_id})
            with self._lock:
                record.page = page
                record.stages = dict(page.stages)
                _score(record, page)
                record.done.set()
            self._after_job(record, cached=True)
            return job_id
        thread = threading.Thread(
            target=self._execute,
            args=(record, data, pins, overrides, cache_key),
            daemon=True,
            name=f"dd1380-{job_id[:8]}",
        )
        thread.start()
        return job_id

    def get(self, job_id: str) -> JobSnapshot:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise UnknownJob(job_id)
            return record.snapshot()

    def wait(self, job_id: str, timeout_s: float | None = None) -> JobSnapshot:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise UnknownJob(job_id)
            limit = record.wait_budget_s if timeout_s is None else min(timeout_s, record.wait_budget_s)
        record.done.wait(max(0.0, limit))
        return self.get(job_id)

    def _execute(self, record: _Record, data: bytes, pins: list[PinnedSide], overrides: dict, cache_key: str) -> None:
        def on_stage(stage: StageReport) -> None:
            with self._lock:
                record.stages[stage.stage] = stage

        page = None
        try:
            self._hooks.before_job(
                record.job_id,
                client_job_id=record.client_job_id,
                capture_hash=record.capture_hash,
                overrides=overrides,
            )
            # A pipeline callable given by the caller predates hooks; only pass them when scripts exist.
            extra = {"hooks": self._hooks} if self._hooks.enabled else {}
            page = self._pipeline(
                data,
                pins,
                artifacts=self._artifacts,
                classifier=self._classifier,
                text_reader=self._text_reader,
                diagram_reader=self._diagram_reader,
                overrides=overrides,
                job_id=record.job_id,
                on_stage=on_stage,
                cache=self._cache_store,
                **extra,
            )
        except Exception as exc:
            record.error = str(exc)
        with self._lock:
            if page is None:
                page = _crashed(record)
            record.page = page
            record.stages.update(page.stages)
            if record.error is None:
                _score(record, page)
                self._results[cache_key] = page.model_copy(deep=True)
            record.done.set()
        self._after_job(record, cached=False)

    def _after_job(self, record: _Record, *, cached: bool) -> None:
        """Runs after the results are published, so a slow script never holds up a waiting caller."""

        try:
            self._hooks.after_job(self.get(record.job_id), cached=cached)
        except Exception:
            logging.getLogger("dd1380.scripting").exception("after_job hook failed for %s", record.job_id)

    def _job_state(self, job_id: str) -> dict | None:
        """What ``dd.job`` shows a script."""

        try:
            return self.get(job_id).model_dump(mode="json")
        except UnknownJob:
            return None

    def _enqueue_spec(self, spec: dict) -> str:
        """What ``dd.enqueue`` does: read the file at ``path`` and submit it like any other job."""

        path = spec.get("path")
        if not isinstance(path, str):
            raise ValueError("dd.enqueue needs a 'path' to the capture.")
        return self.submit(
            Path(path).read_bytes(),
            [Target.model_validate(item) for item in spec.get("targets", [])],
            overrides=spec.get("overrides"),
            client_job_id=spec.get("client_job_id"),
        )

    def _reserved(self, client_job_id: str | None, digest: str) -> str | None:
        if client_job_id is None:
            return None
        found = self._client.get(client_job_id)
        if found is None:
            return None
        prior_digest, job_id = found
        if prior_digest != digest:
            raise JobConflict(client_job_id)
        return job_id

    def _accept(self, targets: list[Target], overrides: dict) -> list[PinnedSide]:
        if not targets:
            raise AcceptanceError([Violation(code="target", path="targets", message="A job needs at least one target.")])
        problems: list[Violation] = []
        pins: list[PinnedSide] = []
        for index, target in enumerate(targets):
            try:
                checked = Target.model_validate(target.model_dump(mode="python") if isinstance(target, Target) else target)
            except ValidationError as exc:
                problems.append(Violation(code="target", path=f"targets.{index}", message=str(exc)))
                continue
            definition, errors = self._definition(checked)
            problems.extend(Violation(code=item.code, path=f"targets.{index}.{item.path}", message=item.message) for item in errors)
            if definition is None:
                continue
            selected = definition.sides
            if checked.side is not None:
                if checked.side not in selected:
                    problems.append(
                        Violation(code="side", path=f"targets.{index}.side", message=f"{checked.side} is not a side of this definition.")
                    )
                    continue
                selected = {checked.side: selected[checked.side]}
            for side_name, side in selected.items():
                pins.append(
                    PinnedSide(
                        form_id=definition.form_id,
                        version=definition.version,
                        content_hash=definition.content_hash,
                        side_name=side_name,
                        side=side,
                    )
                )
        if problems:
            raise AcceptanceError(problems)
        diagram_keys = {
            f"{pin.side_name}/{region.id}"
            for pin in pins
            for region in pin.side.regions
            if region.kind == "diagram"
        }
        problems.extend(check_overrides(overrides, {pin.side_name for pin in pins}, diagram_keys))
        problems.extend(_dry_run(pins, overrides, self._classifier, self._text_reader))
        if problems:
            raise AcceptanceError(problems)
        return pins

    def _definition(self, target: Target) -> tuple[FormDefinition | None, list[Violation]]:
        if target.inline is not None:
            return self._registry.validate_inline(target.inline)
        assert target.form_id is not None
        try:
            return self._registry.get(target.form_id, target.version), []
        except Exception as exc:
            violations = getattr(exc, "violations", None)
            if violations:
                return None, list(violations)
            return None, [Violation(code="target", path=target.form_id, message=str(exc))]


def _dry_run(
    pins: list[PinnedSide],
    overrides: dict,
    classifier: Classifier | None,
    text_reader: TextReader | None,
) -> list[Violation]:
    problems: list[Violation] = []
    try:
        scan_params(overrides)
        orb_params(overrides)
        diagram_method_params(overrides)
        checkbox_params(overrides)
        text_params(overrides)
        job_params(overrides)
        for pin in pins:
            effective_alignment(pin.side_name, pin.side, overrides)
            for region in pin.side.regions:
                if region.kind == "diagram":
                    effective_diagram(pin.side_name, region.id, region.thresholds, overrides)
        if classifier is not None:
            picked = checkbox_manifest_picks(overrides)
            with_overrides(classifier.manifest, picked)
        if text_reader is not None:
            manifest_with_overrides(text_reader.manifest, overrides)
    except ValidationError as exc:
        problems.append(Violation(code="override", path="overrides", message=str(exc)))
    return problems


def _cache_key(
    digest: str,
    pins: list[PinnedSide],
    overrides: dict,
    classifier: Classifier | None,
    text_reader: TextReader | None,
    diagram_reader: DiagramReader | None,
    scripts: str = "",
) -> str:
    import cv2
    import numpy

    payload = {
        "capture": digest,
        "pins": [
            {"form_id": pin.form_id, "version": pin.version, "content_hash": pin.content_hash, "side": pin.side_name}
            for pin in pins
        ],
        "overrides": overrides,
        "scripts": scripts,
        "components": {
            "contract": CONTRACT_VERSION,
            "job": JOB_VERSION,
            "opencv": cv2.__version__,
            "numpy": numpy.__version__,
            "model": None if classifier is None else f"{classifier.manifest.id}@{classifier.manifest.version}",
            "text": None
            if text_reader is None
            else f"{text_reader.manifest.family}:{text_reader.manifest.id}@{text_reader.manifest.version}",
            "diagram": None if diagram_reader is None else f"{diagram_reader.manifest.id}@{diagram_reader.manifest.version}",
        },
    }
    return key_hash(payload)


def _score(record: _Record, page: PageResult) -> None:
    if record.truth is None:
        return
    record.score = score_readings(page.readings, record.truth)

def _crashed(record: _Record) -> PageResult:
    status, reasons = judge_page(record.stages.get("scan"), record.stages.get("align"), False, [])
    return PageResult(
        identity=PageIdentity(job_id=record.job_id, capture_hash=record.capture_hash, pins=[]),
        status=status,
        reasons=reasons,
        stages=dict(record.stages),
    )
