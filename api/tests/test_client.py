"""The demo client uses the queue's upload and long-poll routes."""

from __future__ import annotations

import threading
import unittest

from tccc_queue.client import QueueError, recognize
from tccc_queue.server import JobResult, serve


class ClientTests(unittest.TestCase):
    def setUp(self) -> None:
        def worker(job_id: str, front: bytes, back: bytes) -> JobResult:
            self.seen = (job_id, front, back)
            return JobResult({"NAME": "DOE, JOHN"})

        self.server = serve(worker, "127.0.0.1", 0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()

    def test_upload_then_poll(self) -> None:
        body = recognize(f"http://127.0.0.1:{self.port}", b"front-bytes", b"back-bytes", attempts=2)
        self.assertEqual(body["status"], "done")
        self.assertEqual(body["values"]["NAME"], "DOE, JOHN")
        self.assertEqual(self.seen[1:], (b"front-bytes", b"back-bytes"))
        self.assertEqual(body["jobId"], self.seen[0])

    def test_rejected_upload(self) -> None:
        with self.assertRaises(QueueError):
            recognize(f"http://127.0.0.1:{self.port}", b"", b"back-bytes", attempts=1)


if __name__ == "__main__":
    unittest.main()
