"""A sandboxed Lua runtime that hooks call into, one at a time.

Python calls :meth:`ScriptEngine.fire` at a hook point. The call runs every
registered Lua handler to completion, in registration order, and returns what
the scripts decided. Calls are serialized, so a handler never runs beside
another one and never sees the runtime change under it. That is the whole
concurrency contract: scripts can be written as plain sequential code.

Scripts reach the program only through the ``dd`` table. Anything that has to
leave the runtime (``dd.emit``, ``dd.enqueue``) is queued and carried out after
the handlers return, outside the Lua call, so a script cannot re-enter itself.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from dd1380.scripting.events import BUILTIN_EVENTS, USER_PREFIX, known_event

log = logging.getLogger("dd1380.scripting")

ACTIONS = ("abort", "skip", "retry")
_MISSING = object()


class ScriptError(Exception):
    """A script failed to load, or failed while running in strict mode."""


class HookAbort(Exception):
    """A script stopped the run."""

    def __init__(self, reason: str | None = None):
        self.reason = reason or "aborted by script"
        super().__init__(self.reason)


@dataclass
class HookOutcome:
    """What the handlers for one hook point decided."""

    action: str = "continue"
    reason: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    overrides: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def raise_if_aborted(self) -> None:
        if self.action == "abort":
            raise HookAbort(self.reason)


class _Control:
    """The action one fire is collecting. Handlers cannot raise through Lua, so misuse is recorded."""

    def __init__(self, allow: Iterable[str]) -> None:
        self.allow = frozenset(allow)
        self.action = "continue"
        self.reason: str | None = None
        self.errors: list[str] = []

    def request(self, action: str, reason: Any) -> None:
        if action not in self.allow:
            self.errors.append(f"ev.{action} is not available here")
            return
        if self.action == "continue" or ACTIONS.index(action) < ACTIONS.index(self.action):
            self.action = action
            self.reason = None if reason is None else str(reason)

    @property
    def aborted(self) -> bool:
        return self.action == "abort"


class ScriptEngine:
    """Loads Lua scripts and dispatches hook events to them."""

    def __init__(
        self,
        *,
        enqueue: Callable[[dict[str, Any]], Any] | None = None,
        job: Callable[[str], Mapping[str, Any] | None] | None = None,
        max_retries: int = 2,
        instruction_limit: int = 10_000_000,
        max_chain: int = 32,
        strict: bool = False,
    ) -> None:
        try:
            from lupa import lua54 as lupa
        except ImportError as exc:  # pragma: no cover - environment
            raise ScriptError("Lua scripting needs the 'script' extra: lupa>=2.9.") from exc
        LuaRuntime = lupa.LuaRuntime
        self._lupa = lupa  # lua_type and LuaError must come from the same module as the runtime
        self._enqueue = enqueue
        self._job = job
        self.max_retries = max_retries
        self._max_chain = max_chain
        self.strict = strict
        self._lock = threading.RLock()
        self._registered: set[str] = set()
        self._subscribers: dict[str, list[Callable[[dict[str, Any]], None]]] = {}
        self._deferred: list[tuple[str, Any, Any]] = []
        self._sources: list[tuple[str, str]] = []
        self._lua = LuaRuntime(
            register_eval=False,
            register_builtins=False,
            attribute_filter=_deny_attributes,
        )
        host = self._lua.table_from(
            {
                "log": self._host_log,
                "register": self._host_register,
                "emit": self._host_emit,
                "enqueue": self._host_enqueue,
                "job": self._host_job,
            }
        )
        source = resources.files("dd1380.scripting").joinpath("bootstrap.lua").read_text(encoding="utf-8")
        api = self._lua.execute(source)(host, instruction_limit)
        self._run = api["run"]
        self._load = api["load"]

    # -- setup ---------------------------------------------------------------

    def bind(
        self,
        *,
        enqueue: Callable[[dict[str, Any]], Any] | None = None,
        job: Callable[[str], Mapping[str, Any] | None] | None = None,
    ) -> None:
        """Connect the host services ``dd.enqueue`` and ``dd.job`` use."""

        if enqueue is not None:
            self._enqueue = enqueue
        if job is not None:
            self._job = job

    def subscribe(self, event: str, callback: Callable[[dict[str, Any]], None]) -> None:
        """Receive the data of a ``user.*`` event a script emits."""

        if not event.startswith(USER_PREFIX):
            raise ValueError(f"Only {USER_PREFIX}* events can be subscribed to.")
        self._subscribers.setdefault(event, []).append(callback)

    def load_source(self, source: str, name: str = "script") -> None:
        with self._lock:
            try:
                self._load(source, name)()
            except self._lupa.LuaError as exc:
                raise ScriptError(f"{name}: {exc}") from exc
            self._sources.append((name, source))

    def load_file(self, path: str | Path) -> None:
        path = Path(path)
        self.load_source(path.read_text(encoding="utf-8"), path.name)

    def load_directory(self, directory: str | Path) -> None:
        """Load every ``*.lua`` file in the directory, in name order."""

        for path in sorted(Path(directory).glob("*.lua")):
            self.load_file(path)

    @property
    def fingerprint(self) -> str:
        """Changes whenever the loaded scripts do. Empty when none are loaded."""

        if not self._sources:
            return ""
        digest = hashlib.sha256()
        for name, source in self._sources:
            digest.update(name.encode())
            digest.update(b"\0")
            digest.update(source.encode())
            digest.update(b"\0")
        return digest.hexdigest()

    def has_handlers(self, events: str | Iterable[str]) -> bool:
        names = [events] if isinstance(events, str) else events
        return any(name in self._registered for name in names)

    # -- dispatch ------------------------------------------------------------

    def fire(
        self,
        events: str | Sequence[str],
        data: Mapping[str, Any] | None = None,
        *,
        overrides: Mapping[str, Any] | None = None,
        mutable: Iterable[str] = (),
        allow: Iterable[str] = (),
        attempt: int = 0,
        context: Mapping[str, Any] | None = None,
    ) -> HookOutcome:
        """Run the handlers for ``events`` and report what they decided.

        ``data`` is handed to Lua as a copy. Only the top-level keys named in
        ``mutable`` come back, and only when a script changed them. ``overrides``
        works the same way: the outcome holds the keys a script set or changed.
        ``allow`` is the subset of abort/skip/retry a handler may request.
        """

        return self._fire(events, data, overrides, tuple(mutable), allow, attempt, context, 0)

    def _fire(self, events, data, overrides, mutable, allow, attempt, context, depth) -> HookOutcome:
        names = [events] if isinstance(events, str) else list(events)
        if not self.has_handlers(names):
            return HookOutcome()
        with self._lock:
            outcome = self._dispatch(names, data, overrides, mutable, allow, attempt, context)
            deferred, self._deferred = self._deferred, []
        self._run_deferred(deferred, depth)
        if outcome.errors and self.strict:
            raise ScriptError("; ".join(outcome.errors))
        return outcome

    def _dispatch(self, names, data, overrides, mutable, allow, attempt, context) -> HookOutcome:
        lua = self._lua
        control = _Control(allow)
        # Lua has no null: a key holding None and a missing key are the same thing there.
        data = _strip_none(dict(data or {}))
        base = _strip_none(dict(overrides)) if overrides is not None else None
        lua_data = lua.table_from(data, recursive=True)
        lua_overrides = lua.table_from(base or {}, recursive=True)
        fields: dict[str, Any] = {
            "name": names[0],
            "attempt": attempt,
            "data": lua_data,
            "overrides": lua_overrides,
            "skip": lambda reason=None: control.request("skip", reason),
            "retry": lambda reason=None: control.request("retry", reason),
            "abort": lambda reason=None: control.request("abort", reason),
            "aborted": lambda: control.aborted,
        }
        for key, value in (context or {}).items():
            if value is not None:
                fields[key] = value
        ev = lua.table_from(fields)
        errors: list[str] = []
        for name in names:
            if control.aborted:
                break
            errors.extend(str(item) for item in self._run(name, ev).values())
        errors.extend(control.errors)
        for message in errors:
            log.warning("hook %s: %s", names[0], message)

        outcome = HookOutcome(action=control.action, reason=control.reason, errors=errors)
        if mutable:
            returned = _coerce(_from_lua(self._lupa, lua_data), data)
            for key in mutable:
                if key in returned and returned[key] != data.get(key, _MISSING):
                    outcome.data[key] = returned[key]
        if base is not None:
            returned = _from_lua(self._lupa, lua_overrides)
            outcome.overrides = {key: value for key, value in returned.items() if base.get(key, _MISSING) != value}
        return outcome

    def _run_deferred(self, items: list[tuple[str, Any, Any]], depth: int) -> None:
        for kind, name, payload in items:
            if kind == "enqueue":
                if self._enqueue is None:
                    log.warning("dd.enqueue was called but no queue is bound")
                    continue
                try:
                    self._enqueue(payload)
                except Exception:
                    log.exception("dd.enqueue failed")
                continue
            if depth >= self._max_chain:
                log.warning("dropped %s: emit chain deeper than %d", name, self._max_chain)
                continue
            for callback in self._subscribers.get(name, []):
                try:
                    callback(payload)
                except Exception:
                    log.exception("subscriber for %s failed", name)
            self._fire(name, payload, None, (), (), 0, None, depth + 1)

    # -- host services handed to Lua ------------------------------------------

    def _host_log(self, level: str, message: str) -> None:
        method = {"debug": log.debug, "warn": log.warning, "warning": log.warning, "error": log.error}.get(
            level, log.info
        )
        method("script: %s", message)

    def _host_register(self, event: str) -> str | None:
        if not isinstance(event, str) or not known_event(event):
            return f"unknown event {event!r}; built-in events are {sorted(BUILTIN_EVENTS)} or {USER_PREFIX}<name>"
        self._registered.add(event)
        return None

    def _host_emit(self, event: str, data: Any) -> str | None:
        if not isinstance(event, str) or not event.startswith(USER_PREFIX) or not known_event(event):
            return f"dd.emit only sends {USER_PREFIX}<name> events, not {event!r}"
        payload = _from_lua(self._lupa, data)
        self._deferred.append(("emit", event, payload if isinstance(payload, dict) else {"value": payload}))
        return None

    def _host_enqueue(self, spec: Any) -> str | None:
        payload = _from_lua(self._lupa, spec)
        if not isinstance(payload, dict):
            return "dd.enqueue expects a table"
        self._deferred.append(("enqueue", None, payload))
        return None

    def _host_job(self, job_id: str) -> Any:
        if self._job is None:
            return None
        found = self._job(str(job_id))
        return None if found is None else self._lua.table_from(_strip_none(dict(found)), recursive=True)


def _deny_attributes(obj: Any, attr_name: Any, is_setting: bool) -> Any:
    raise AttributeError("scripts cannot touch Python objects")


def _from_lua(lupa: Any, value: Any) -> Any:
    """Lua tables become lists (keys 1..n) or dicts; everything else passes through."""

    if lupa.lua_type(value) != "table":
        return value
    items = [(key, _from_lua(lupa, item)) for key, item in value.items()]
    if items and all(isinstance(key, int) and not isinstance(key, bool) for key, _ in items):
        keys = sorted(key for key, _ in items)
        if keys == list(range(1, len(keys) + 1)):
            return [item for _, item in sorted(items, key=lambda pair: pair[0])]
    return {key: item for key, item in items}


def _strip_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strip_none(item) for key, item in value.items() if item is not None}
    if isinstance(value, (list, tuple)):
        return [_strip_none(item) for item in value]
    return value


def _coerce(new: Any, old: Any) -> Any:
    """Lua cannot tell an empty list from an empty dict. The value it replaced decides."""

    if isinstance(old, list):
        if new == {}:
            return []
        if isinstance(new, list):
            return [_coerce(item, old[index]) if index < len(old) else item for index, item in enumerate(new)]
    if isinstance(old, dict) and isinstance(new, dict):
        return {key: _coerce(item, old[key]) if key in old else item for key, item in new.items()}
    return new
