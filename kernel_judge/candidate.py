"""What goes into the judge and what comes out of it."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class Candidate:
    """One kernel to judge. The task's README says what `cuda_source` and `launcher` must look like."""
    task: str
    cuda_source: str
    kernel_names: list[str]
    launcher: str
    nvrtc_options: list[str] = field(default_factory=list)
    mode: str = "full"                     # "quick" = public cases and rough timing, "full" = the official verdict
    run_id: str | None = None              # groups jobs for the leaderboard and statistics
    agent_id: str | None = None            # who wrote it
    idea: str | None = None
    parent_id: str | None = None           # the job this one improves on

    @classmethod
    def from_dict(cls, d: dict) -> Candidate:
        """Ignores keys it doesn't know. A missing required one raises TypeError."""
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})

    @classmethod
    def load(cls, path: str | Path) -> Candidate:
        """From a JSON file with these fields."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Verdict:
    job_id: str
    accepted: bool
    category: str | None                   # why it was rejected: STATIC, BUILD, CORRECTNESS, ...; None if accepted
    detail: str                            # the full reason. May describe hidden cases: don't show it to authors
    speedup: float | None                  # vs the baseline, on the first bench shape
    latency_ms: float | None
    flags: list[str]
    summary: str                           # the verdict as text, safe to show to the kernel's author
    job: dict = field(repr=False)          # everything that was saved

    @classmethod
    def from_job(cls, job: dict) -> Verdict:
        return cls(job["job_id"], job["verdict"] == "ACCEPT", job["category"], job["detail"] or "", job["speedup"],
                   job["latency_ms"], json.loads(job["flags"] or "[]"), job["summary"] or "", job)
