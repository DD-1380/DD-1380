"""The upload is acknowledged before the job finishes, and a lost reply can be asked for again."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
import uuid

from tccc_queue.server import JobFailed, JobResult, serve


def _post(port: int, job_id: str, front: bytes, back: bytes) -> tuple[int, dict]:
    boundary = "----tccc"
    body = b"".join(
        [
            f"--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="jobId"\r\n\r\n',
            job_id.encode(),
            b"\r\n",
            f"--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="front"; filename="front.jpg"\r\n',
            b"Content-Type: image/jpeg\r\n\r\n",
            front,
            b"\r\n",
            f"--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="back"; filename="back.jpg"\r\n',
            b"Content-Type: image/jpeg\r\n\r\n",
            back,
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/jobs",
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _get(port: int, job_id: str, wait: int = 0) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/jobs/{job_id}?wait={wait}") as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


class QueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0

        def worker(job_id: str, front: bytes, back: bytes) -> JobResult:
            self.calls += 1
            self.seen = (job_id, front, back)
            self.started.set()
            self.release.wait(2)
            if front == b"missing":
                raise JobFailed("couldn't find a card in the image")
            return JobResult({"NAME": "DOE, JOHN A", "ALLERGIES": "N/A", "CB_GENDER_MALE": True, "CB_GENDER_FEMALE": False})

        self.server = serve(worker, "127.0.0.1", 0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.release.set()
        self.server.shutdown()
        self.server.server_close()

    def test_upload_is_accepted_before_the_job_finishes(self) -> None:
        job_id = str(uuid.uuid4())
        status, body = _post(self.port, job_id, b"\xff\xd8front", b"\xff\xd8back")
        self.assertEqual(status, 202)
        self.assertEqual(body, {"jobId": job_id, "status": "working"})
        self.assertTrue(self.started.wait(2))
        status, waiting = _get(self.port, job_id, 0)
        self.assertEqual(status, 200)
        self.assertEqual(waiting["status"], "working")
        self.release.set()
        status, done = _get(self.port, job_id, 5)
        self.assertEqual(status, 200)
        self.assertEqual(done["jobId"], job_id)
        self.assertEqual(done["status"], "done")
        self.assertEqual(
            done["values"],
            {
                "NAME": "DOE, JOHN A",
                "ALLERGIES": "N/A",
                "CB_GENDER_MALE": True,
                "CB_GENDER_FEMALE": False,
            },
        )
        self.assertNotIn(b"front", json.dumps(done).encode())

    def test_a_dropped_reply_can_be_read_again(self) -> None:
        job_id = str(uuid.uuid4())
        self.release.set()
        _post(self.port, job_id, b"front", b"back")
        self.assertEqual(_get(self.port, job_id, 5)[1]["status"], "done")
        self.assertEqual(_get(self.port, job_id, 0)[1]["status"], "done")

    def test_unknown_job_is_a_missing_upload(self) -> None:
        status, body = _get(self.port, str(uuid.uuid4()))
        self.assertEqual(status, 404)
        self.assertNotIn("image", body["error"])

    def test_the_same_upload_is_not_queued_twice(self) -> None:
        job_id = str(uuid.uuid4())
        self.release.set()
        self.assertEqual(_post(self.port, job_id, b"front", b"back")[0], 202)
        self.assertTrue(self.started.wait(2))
        self.assertEqual(_post(self.port, job_id, b"front", b"back")[0], 202)
        self.assertEqual(_post(self.port, job_id, b"other", b"back")[0], 409)
        self.assertEqual(self.calls, 1)

    def test_a_missed_card_is_a_failed_job(self) -> None:
        job_id = str(uuid.uuid4())
        self.release.set()
        _post(self.port, job_id, b"missing", b"back")
        status, body = _get(self.port, job_id, 5)
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "failed")
        self.assertEqual(body["error"], "couldn't find a card in the image")

    def test_images_are_encrypted_and_then_dropped(self) -> None:
        job_id = str(uuid.uuid4())
        _post(self.port, job_id, b"\xff\xd8secret-front", b"\xff\xd8secret-back")
        self.assertTrue(self.started.wait(2))
        store = self.server.RequestHandlerClass._store
        held = store.image_material(job_id)
        self.assertNotIn(b"secret-front", held)
        self.assertNotIn(b"secret-back", held)
        self.assertTrue(held)
        self.release.set()
        self.assertEqual(_get(self.port, job_id, 5)[1]["status"], "done")
        self.assertEqual(store.image_material(job_id), b"")


if __name__ == "__main__":
    unittest.main()
