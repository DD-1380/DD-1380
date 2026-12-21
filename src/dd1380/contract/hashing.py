"""Canonical hashes. The definition hash is derived; callers do not choose it."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from dd1380.contract.definition import FormDefinition


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_default).encode("utf-8")


def _default(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"sha256": sha256_bytes(value)}
    raise TypeError(f"Cannot hash {type(value).__name__}")


def definition_hash(definition: FormDefinition) -> str:
    payload = definition.model_dump(mode="python", exclude={"content_hash"})
    return sha256_bytes(canonical_json(payload))


def seal(definition: FormDefinition) -> FormDefinition:
    """Return a copy whose `content_hash` is the hash of everything else."""

    digest = definition_hash(definition)
    return definition.model_copy(update={"content_hash": digest}, deep=True)


def key_hash(payload: Any) -> str:
    return sha256_bytes(canonical_json(payload))
