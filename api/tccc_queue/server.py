"""Upload, acknowledge, and long-poll a card job.

The path carries only the job id BATDOK generated. Bodies are JSON. Image
bytes are not written to the response, the URL, or the log line.
"""

from __future__ import annotations

import json
import re
import ssl
import threading
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import parse_qs, urlsplit

from tccc_queue.store import Conflict, JobStore

_MAX_WAIT_S = 30
_MAX_IMAGE_BYTES = 25 * 1024 * 1024
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
class JobFailed(Exception):
    """A finished job that did not produce a card. The message is safe to return."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class JobResult:
    values: dict[str, str | bool]
    score: str | None = None
    score_components: dict[str, str] | None = None


Worker = Callable[[str, bytes, bytes], JobResult]


def serve(
    worker: Worker,
    host: str = "127.0.0.1",
    port: int = 8443,
    *,
    certfile: str | None = None,
    keyfile: str | None = None,
) -> ThreadingHTTPServer:
    """Serve the queue. A certificate and key turn on TLS 1.2 or newer."""

    store = JobStore()
    server = ThreadingHTTPServer((host, port), _handler(store, worker))
    if certfile and keyfile:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(certfile, keyfile)
        server.socket = context.wrap_socket(server.socket, server_side=True)
    return server


def _handler(store: JobStore, worker: Worker) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "tccc-queue"

        def do_POST(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path
            if path != "/jobs":
                self._send(404, {"error": "not found"})
                return
            try:
                job_id, front, back = _upload(self.headers.get("Content-Type", ""), self._body())
            except _Bad as exc:
                self._send(exc.status, {"error": exc.message})
                return
            try:
                outcome = store.accept(job_id, front, back)
            except Conflict:
                self._send(409, {"error": "this job id was already used"})
                return
            if outcome == "created":
                threading.Thread(target=_run, args=(store, worker, job_id), daemon=True, name=f"job-{job_id[:8]}").start()
            self._send(202, {"jobId": job_id, "status": "working"})

        def do_GET(self) -> None:  # noqa: N802
            parts = urlsplit(self.path)
            match = re.fullmatch(r"/jobs/([^/]+)", parts.path)
            if match is None:
                self._send(404, {"error": "not found"})
                return
            job_id = match.group(1)
            if _UUID.fullmatch(job_id) is None:
                self._send(404, {"error": "not found"})
                return
            try:
                wait = _wait(parse_qs(parts.query).get("wait", ["0"])[0])
            except _Bad as exc:
                self._send(exc.status, {"error": exc.message})
                return
            saved = store.read(job_id, wait)
            if saved is None:
                self._send(404, {"error": "not found"})
                return
            self._send(200, saved.body)

        def log_message(self, fmt: str, *args: object) -> None:
            code = args[1] if len(args) > 1 else ""
            path = urlsplit(self.path).path
            print(f"{self.command} {path} {code}", flush=True)

        def _body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length < 0 or length > _MAX_IMAGE_BYTES * 2 + 4096:
                raise _Bad(413, "upload is too large")
            return self.rfile.read(length)

        def _send(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

    Handler._store = store  # type: ignore[attr-defined]
    return Handler


def _run(store: JobStore, worker: Worker, job_id: str) -> None:
    images = store.take_images(job_id)
    if images is None:
        return
    front, back = images
    try:
        result = worker(job_id, front, back)
        body = _done(job_id, result)
        failed = False
    except JobFailed as exc:
        body = {"jobId": job_id, "status": "failed", "error": _safe(exc.message)}
        failed = True
    except Exception:
        body = {"jobId": job_id, "status": "failed", "error": "the job failed"}
        failed = True
    finally:
        front = b""
        back = b""
    store.complete(job_id, json.dumps(body, separators=(",", ":")).encode(), failed)


def _done(job_id: str, result: JobResult) -> dict:
    return {"jobId": job_id, "status": "done", "values": _values(result.values)}


def _values(raw: dict) -> dict[str, str | bool]:
    cleaned: dict[str, str | bool] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key:
            continue
        if isinstance(value, bool):
            cleaned[key] = value
            continue
        if value is None:
            cleaned[key] = ""
            continue
        cleaned[key] = str(value).strip()
    return cleaned


def _upload(content_type: str, body: bytes) -> tuple[str, bytes, bytes]:
    if "multipart/form-data" not in content_type.casefold():
        raise _Bad(415, "send the images as multipart form data")
    parts = _parts(content_type, body)
    job_id = parts.get("jobId", b"").decode("utf-8", "replace").strip()
    try:
        parsed = uuid.UUID(job_id)
    except ValueError as exc:
        raise _Bad(400, "jobId must be the UUID that was generated for this card") from exc
    if _UUID.fullmatch(job_id) is None:
        raise _Bad(400, "jobId must be the UUID that was generated for this card")
    front = parts.get("front")
    back = parts.get("back")
    if not front or not back:
        raise _Bad(400, "front and back images are required")
    if len(front) > _MAX_IMAGE_BYTES or len(back) > _MAX_IMAGE_BYTES:
        raise _Bad(413, "upload is too large")
    return job_id, front, back


def _parts(content_type: str, body: bytes) -> dict[str, bytes]:
    match = re.search(r"boundary=([^;]+)", content_type, re.IGNORECASE)
    if match is None:
        raise _Bad(400, "multipart body is missing a boundary")
    marker = b"--" + match.group(1).strip().strip('"').encode()
    found: dict[str, bytes] = {}
    for chunk in body.split(marker):
        chunk = chunk.strip(b"\r\n")
        if not chunk or chunk == b"--":
            continue
        header, _, payload = chunk.partition(b"\r\n\r\n")
        name = _name(header.decode("utf-8", "replace"))
        if name:
            found[name] = payload[:-2] if payload.endswith(b"\r\n") else payload
    return found


def _name(header: str) -> str:
    match = re.search(r'name="([^"]+)"', header)
    if match is None:
        match = re.search(r"name=([^;\r\n]+)", header)
    return "" if match is None else match.group(1).strip()


def _wait(raw: str) -> float:
    try:
        value = int(raw)
    except ValueError as exc:
        raise _Bad(400, "wait must be a whole number of seconds") from exc
    if value < 0:
        raise _Bad(400, "wait must be a whole number of seconds")
    return float(min(value, _MAX_WAIT_S))


def _safe(message: str) -> str:
    text = " ".join(message.split())
    return text[:200] if text else "the job failed"


class _Bad(Exception):
    def __init__(self, status: int, message: str) -> None:
        self.status = status
        self.message = message
        super().__init__(message)
