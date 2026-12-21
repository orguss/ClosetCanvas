"""Manage in-memory background jobs used by the API pipeline entry point."""

import concurrent.futures
import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from closet_canvas.sizing.application.settings import settings

logger = logging.getLogger(__name__)

JobRunner = Callable[["Job"], list]
FINISHED_STATUSES = frozenset({"done", "failed"})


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
    not survive a process restart. When a job is submitted, finished jobs beyond the most
    recent ``max_finished_jobs`` are dropped; queued and running jobs are always kept.
    """

    def __init__(self, max_finished_jobs: int, max_workers: int = 1):
        if max_finished_jobs < 1:
            raise ValueError("max_finished_jobs must be at least 1")
        self._max_finished_jobs = max_finished_jobs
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
            finished = [
                job_id
                for job_id, kept in self._jobs.items()
                if kept.status in FINISHED_STATUSES
            ]
            # Dicts keep insertion order, so the oldest finished jobs come first.
            for job_id in finished[: max(0, len(finished) - self._max_finished_jobs)]:
                del self._jobs[job_id]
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


job_manager = JobManager(max_finished_jobs=settings.max_finished_jobs)
