"""In-memory jobs. Images and results are encrypted until they are deleted."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass

from cryptography.fernet import Fernet


@dataclass
class Saved:
    """A job the caller is allowed to see. Image bytes are never on this object."""

    job_id: str
    status: str
    body: dict


class Conflict(Exception):
    """This job id was already accepted with different images."""


class _Held:
    def __init__(self, digest: bytes, front: bytes, back: bytes, cipher: Fernet) -> None:
        self.digest = digest
        self.status = "working"
        self._front = cipher.encrypt(front)
        self._back = cipher.encrypt(back)
        self._body: bytes | None = None
        self.ready = threading.Event()

    def images(self, cipher: Fernet) -> tuple[bytes, bytes]:
        return cipher.decrypt(self._front), cipher.decrypt(self._back)

    def drop_images(self) -> None:
        self._front = b""
        self._back = b""

    def finish(self, body: bytes, status: str, cipher: Fernet) -> None:
        self._body = cipher.encrypt(body)
        self.status = status
        self.drop_images()
        self.ready.set()

    def payload(self, cipher: Fernet) -> bytes:
        if self._body is None:
            raise RuntimeError("This job has no result yet.")
        return cipher.decrypt(self._body)


class JobStore:
    """Hold encrypted uploads until recognition finishes, then drop the images."""

    def __init__(self) -> None:
        self._cipher = Fernet(Fernet.generate_key())
        self._lock = threading.Lock()
        self._jobs: dict[str, _Held] = {}
        self._changed = threading.Condition(self._lock)

    def accept(self, job_id: str, front: bytes, back: bytes) -> str:
        """Remember a new upload. ``created`` starts work; ``duplicate`` does not."""

        digest = hashlib.sha256(front + b"\0" + back).digest()
        with self._lock:
            held = self._jobs.get(job_id)
            if held is None:
                self._jobs[job_id] = _Held(digest, front, back, self._cipher)
                return "created"
            if held.digest != digest:
                raise Conflict()
            return "duplicate"

    def take_images(self, job_id: str) -> tuple[bytes, bytes] | None:
        with self._lock:
            held = self._jobs.get(job_id)
            if held is None or held.status != "working":
                return None
            front, back = held.images(self._cipher)
        return front, back

    def complete(self, job_id: str, body: bytes, failed: bool) -> None:
        stamped = body
        if b'"status"' not in body:
            raise ValueError("A finished job body must carry status.")
        with self._lock:
            held = self._jobs.get(job_id)
            if held is None or held.status != "working":
                return
            held.finish(stamped, "failed" if failed else "done", self._cipher)
            self._changed.notify_all()

    def read(self, job_id: str, wait_s: float) -> Saved | None:
        """Return the job, waiting up to ``wait_s`` while it is still working.

        Images are already gone once the job has finished. The result stays so a
        dropped connection can ask again.
        """

        deadline = None
        if wait_s > 0:
            import time

            deadline = time.monotonic() + wait_s
        with self._changed:
            while True:
                held = self._jobs.get(job_id)
                if held is None:
                    return None
                if held.status != "working":
                    return Saved(job_id, held.status, _json(held.payload(self._cipher)))
                if deadline is None:
                    return Saved(job_id, "working", {"jobId": job_id, "status": "working"})
                import time

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return Saved(job_id, "working", {"jobId": job_id, "status": "working"})
                self._changed.wait(timeout=min(0.5, remaining))

    def image_material(self, job_id: str) -> bytes:
        """Ciphertext currently held for the images. Empty once the job has finished."""

        with self._lock:
            held = self._jobs.get(job_id)
            if held is None:
                return b""
            return bytes(held._front) + bytes(held._back)


def _json(body: bytes) -> dict:
    import json

    parsed = json.loads(body)
    if not isinstance(parsed, dict):
        raise ValueError("A job body must be a JSON object.")
    return parsed
