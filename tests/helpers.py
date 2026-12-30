from __future__ import annotations

from kernel_judge.interfaces import Store
from kernel_judge.judge import Judge


def judge_candidate(cand: dict, store: Store | None = None, timeout_s: float | None = None) -> dict:
    """The saved job of one candidate, judged the way `kernel-judge run` does it."""
    return Judge(store=store).run(cand, timeout_s).job
