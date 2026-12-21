"""Call the queue the way a card client does: upload, then ask until it is finished."""

from __future__ import annotations

import json
import mimetypes
import urllib.error
import urllib.request
import uuid
from pathlib import Path


class QueueError(Exception):
    """The queue rejected the upload or the job never left working."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


def recognize(base_url: str, front: bytes, back: bytes, *, attempts: int = 8) -> dict:
    """POST /jobs, then GET /jobs/{jobId} until the card is done or failed."""

    job_id = str(uuid.uuid4())
    status, body = _request(
        "POST",
        f"{base_url.rstrip('/')}/jobs",
        _multipart(job_id, front, back),
        {"Content-Type": "multipart/form-data; boundary=----tccc"},
    )
    if status != 202:
        raise QueueError(body.get("error") or f"upload returned {status}")
    echoed = body.get("jobId")
    if echoed != job_id:
        raise QueueError("the queue did not return the job id")
    for _ in range(attempts):
        status, body = _request("GET", f"{base_url.rstrip('/')}/jobs/{job_id}?wait=30")
        if status == 200 and body.get("status") in {"done", "failed"}:
            return body
        if status != 200:
            raise QueueError(body.get("error") or f"the job returned {status}")
    raise QueueError("the job is still working")


def _multipart(job_id: str, front: bytes, back: bytes) -> bytes:
    boundary = b"----tccc"

    def field(name: str, payload: bytes, filename: str | None = None, content_type: str | None = None) -> bytes:
        disposition = f'Content-Disposition: form-data; name="{name}"'
        if filename:
            disposition += f'; filename="{filename}"'
        headers = [f"--{boundary.decode()}", disposition]
        if content_type:
            headers.append(f"Content-Type: {content_type}")
        return ("\r\n".join(headers) + "\r\n\r\n").encode() + payload + b"\r\n"

    return b"".join(
        [
            field("jobId", job_id.encode()),
            field("front", front, "front.jpg", "image/jpeg"),
            field("back", back, "back.jpg", "image/jpeg"),
            b"--" + boundary + b"--\r\n",
        ]
    )


def _request(method: str, url: str, data: bytes | None = None, headers: dict | None = None) -> tuple[int, dict]:
    request = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            return response.status, json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            body = json.loads(raw.decode())
        except json.JSONDecodeError:
            body = {"error": "the queue did not return json"}
        return exc.code, body


def image_bytes(path: str | None) -> bytes | None:
    """Read an uploaded image. Gradio passes the temp file path."""

    if not path:
        return None
    file = Path(path)
    if not file.is_file():
        return None
    guessed = mimetypes.guess_type(file.name)[0] or ""
    if guessed and not guessed.startswith("image/"):
        return None
    return file.read_bytes()
