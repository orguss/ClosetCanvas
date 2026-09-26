"""Manage in-memory background jobs used by the API pipeline entry point."""

import concurrent.futures
import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

JobRunner = Callable[["Job"], list]


@dataclass
class Job:
    id: str
    type: str
    params: dict[str, Any]
    status: str = "queued"  # queued | running | done | failed
    progress: dict[str, int] = field(default_factory=lambda: {"batch": 0, "total": 0})
    error: str | None = None
    results: list | None = None


class JobManager:
    """Tracks background jobs and runs them one at a time.

    A single-worker executor is what makes sharing one PaddleOCR instance across
    requests safe by construction - PaddleOCR isn't thread-safe, and a second
    concurrent job would otherwise race on it. Job state lives in memory only: it does
    not survive a process restart.
    """

    def __init__(self, max_workers: int = 1):
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._runners: dict[str, JobRunner] = {}

    def register(self, job_type: str, runner: JobRunner) -> None:
        self._runners[job_type] = runner

    def submit(self, job_type: str, params: dict[str, Any]) -> Job:
        if job_type not in self._runners:
            raise ValueError(f"Unknown job type: {job_type!r}")

        job = Job(id=uuid.uuid4().hex, type=job_type, params=params)
        with self._lock:
            self._jobs[job.id] = job

        self._executor.submit(self._run, job)
        return job

    def _run(self, job: Job) -> None:
        job.status = "running"
        try:
            job.results = self._runners[job.type](job)
            job.status = "done"
        except Exception as exc:
            logger.exception("Job %s (%s) failed", job.id, job.type)
            job.error = str(exc)
            job.status = "failed"

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self, job_type: str | None = None) -> list[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        return [j for j in jobs if job_type is None or j.type == job_type]


job_manager = JobManager()
