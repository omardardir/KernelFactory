"""The default queue: first in, first out."""
from __future__ import annotations

from kernel_judge.interfaces import JobQueue


class FifoQueue(JobQueue):
    def __init__(self):
        self._jobs: list[str] = []

    def put(self, job_id: str, job: dict):
        self._jobs.append(job_id)

    def next(self) -> str | None:
        return self._jobs.pop(0) if self._jobs else None

    def waiting(self) -> list[str]:
        return list(self._jobs)
