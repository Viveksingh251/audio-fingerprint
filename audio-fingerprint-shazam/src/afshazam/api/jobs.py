"""In-process registry for background batch jobs.

Jobs are tracked in memory (single-process deployments); each job records
progress so clients can poll ``GET /jobs/{id}``. Nothing here touches the
database schema — job state is ephemeral by design.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

from .schemas import BatchItemOut, JobStatusOut

JobKind = Literal["index", "recognize"]
JobState = Literal["queued", "running", "done", "failed"]


@dataclass(slots=True)
class _Job:
    kind: JobKind
    state: JobState = "queued"
    total: int = 0
    processed: int = 0
    ok: int = 0
    failed: int = 0
    results: list[BatchItemOut] = field(default_factory=list)
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def snapshot(self, job_id: str) -> JobStatusOut:
        with self.lock:
            return JobStatusOut(
                job_id=job_id,
                kind=self.kind,
                state=self.state,
                total=self.total,
                processed=self.processed,
                ok=self.ok,
                failed=self.failed,
                results=list(self.results),
                error=self.error,
                started_at=self.started_at,
                finished_at=self.finished_at,
            )

    def record(self, item: BatchItemOut) -> None:
        with self.lock:
            self.results.append(item)
            self.processed += 1
            if item.ok:
                self.ok += 1
            else:
                self.failed += 1

    def mark_running(self, total: int) -> None:
        with self.lock:
            self.state = "running"
            self.total = total
            self.started_at = datetime.now(UTC)

    def mark_done(self) -> None:
        with self.lock:
            self.state = "done"
            self.finished_at = datetime.now(UTC)

    def mark_failed(self, error: str) -> None:
        with self.lock:
            self.state = "failed"
            self.error = error
            self.finished_at = datetime.now(UTC)


class JobRegistry:
    """Thread-safe job registry; prunes finished jobs beyond ``keep``."""

    def __init__(self, keep: int = 200) -> None:
        self._jobs: dict[str, _Job] = {}
        self._order: list[str] = []
        self._keep = keep
        self._lock = threading.Lock()

    def create(self, kind: JobKind) -> str:
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[job_id] = _Job(kind=kind)
            self._order.append(job_id)
            while len(self._order) > self._keep:
                old = self._order.pop(0)
                self._jobs.pop(old, None)
        return job_id

    def get(self, job_id: str) -> _Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def status(self, job_id: str) -> JobStatusOut | None:
        job = self.get(job_id)
        return job.snapshot(job_id) if job else None


REGISTRY = JobRegistry()

__all__ = ["REGISTRY", "JobRegistry"]
