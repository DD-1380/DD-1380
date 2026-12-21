"""Form registry.

Publishing stores an immutable version. Activating moves one pointer for that
form. Rollback is activating an earlier version. Readers receive a copy, so a
later publish cannot change a definition a job already pinned.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from dd1380.contract.definition import FormDefinition
from dd1380.form.diff import diff_definitions
from dd1380.contract.hashing import seal
from dd1380.contract.results import PublishResult, Violation
from dd1380.form.validate import Prepare, validate


class RegistryError(Exception):
    def __init__(self, violations: list[Violation]):
        self.violations = violations
        super().__init__("; ".join(item.message for item in violations))


class Registry:
    def __init__(self, prepare: Prepare | None = None) -> None:
        self._prepare = prepare
        self._lock = threading.Lock()
        self._versions: dict[str, dict[str, FormDefinition]] = {}
        self._order: dict[str, list[str]] = {}
        self._active: dict[str, str] = {}

    def publish(self, definition: object, acknowledge: list[str] | None = None) -> PublishResult:
        model, violations = validate(definition, self._resolver())
        if model is None:
            return PublishResult(accepted=False, violations=violations)

        with self._lock:
            previous = self._latest_locked(model.form_id)
            report, breaking = diff_definitions(previous, model)
            violations = list(violations)
            violations.extend(self._acknowledgement(breaking, acknowledge or []))
            versions = self._versions.get(model.form_id, {})
            if model.version in versions:
                violations.append(
                    Violation(
                        code="immutable",
                        path="version",
                        message=f"{model.form_id}@{model.version} is already published.",
                    )
                )
            if violations:
                return PublishResult(
                    accepted=False,
                    violations=violations,
                    diff=report,
                    breaking=breaking,
                )
            sealed = seal(model)
            self._versions.setdefault(model.form_id, {})[model.version] = sealed
            self._order.setdefault(model.form_id, []).append(model.version)
            return PublishResult(
                accepted=True,
                violations=[],
                content_hash=sealed.content_hash,
                diff=report,
                breaking=breaking,
            )

    def activate(self, form_id: str, version: str) -> None:
        with self._lock:
            versions = self._versions.get(form_id)
            if versions is None or version not in versions:
                raise RegistryError(
                    [Violation(code="missing_version", path=form_id, message=f"{form_id}@{version} is not published.")]
                )
            self._active[form_id] = version

    def rollback(self, form_id: str, version: str) -> None:
        self.activate(form_id, version)

    def validate_inline(self, definition: object) -> tuple[FormDefinition | None, list[Violation]]:
        """Validate an inline definition without registering it. Identity is the derived hash."""

        model, violations = validate(definition, self._resolver())
        if model is None or violations:
            return None, violations
        return seal(model), []

    def get(self, form_id: str, version: str | None = None) -> FormDefinition:
        """Return a copy of a published version. `version=None` is the active pointer."""

        with self._lock:
            versions = self._versions.get(form_id)
            if not versions:
                raise RegistryError(
                    [Violation(code="unknown_form", path=form_id, message=f"{form_id} is not published.")]
                )
            chosen = version if version is not None else self._active.get(form_id)
            if chosen is None:
                raise RegistryError(
                    [Violation(code="inactive", path=form_id, message=f"{form_id} has no active version.")]
                )
            found = versions.get(chosen)
            if found is None:
                raise RegistryError(
                    [Violation(code="missing_version", path=form_id, message=f"{form_id}@{chosen} is not published.")]
                )
            return found.model_copy(deep=True)

    def _latest_locked(self, form_id: str) -> FormDefinition | None:
        order = self._order.get(form_id)
        if not order:
            return None
        return self._versions[form_id][order[-1]]

    def _resolver(self) -> Prepare:
        if self._prepare is not None:
            return self._prepare
        from dd1380.image.reference import check_reference

        return check_reference

    @staticmethod
    def _acknowledgement(breaking: list, acknowledge: list[str]) -> list[Violation]:
        required = {item.token for item in breaking}
        provided = set(acknowledge)
        if required == provided:
            return []
        missing = sorted(required - provided)
        extra = sorted(provided - required)
        message = "Breaking changes must be acknowledged exactly."
        if missing:
            message += " Missing: " + ", ".join(missing) + "."
        if extra:
            message += " Unexpected: " + ", ".join(extra) + "."
        return [Violation(code="breaking", path="acknowledge", message=message)]
