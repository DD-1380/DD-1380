"""HTTPS job queue for a TCCC card autofill.

BATDOK posts the front and back images with its own job id. The upload is
acknowledged with 202 before recognition finishes. A later GET holds the
connection open until the job leaves ``working`` or the wait elapses.
"""

from tccc_queue.server import JobFailed, JobResult, serve
from tccc_queue.store import JobStore

__all__ = ["JobFailed", "JobResult", "JobStore", "serve"]
