"""The parts of the judge that can be plugged in. Subclass one, then name it in kernel_judge.toml (settings.py).

Tasks have their own file: kernel_judge/tasks/base.py. The built-in rules and checks are written against these same
interfaces and always run; plug-ins come after them and can only add to what they decide.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kernel_judge.gpu import Gpu
    from kernel_judge.gpu_process.context import CheckContext
    from kernel_judge.tasks.base import Task


class Reject(Exception):
    """The candidate is rejected. `detail` is for the judge's logs; kernel authors see only `public_detail`, so it
    must not give away hidden cases (default: the same text as detail)."""

    def __init__(self, category: str, detail: str, public_detail: str | None = None):
        super().__init__(detail)
        self.category = category
        self.detail = detail
        self.public_detail = public_detail if public_detail is not None else detail


class SourceRule(ABC):
    """Looks at a candidate before it is compiled. No GPU. Settings key: source_rules."""

    @abstractmethod
    def check(self, candidate: dict, task: Task) -> list[str]:
        """The problems found, in words the kernel's author can act on. Any problem rejects the candidate (STATIC)."""


class Check(ABC):
    """Looks at the compiled candidate on the GPU. Settings key: checks.

    Runs in the candidate's own process. Anything it launches can disturb the timing, so it runs after the timing
    unless after_timing is False."""
    name: str = ""
    modes: tuple[str, ...] = ("full",)          # "quick", "full" or both
    after_timing: bool = True

    def applies(self, task: Task) -> bool:
        return True

    @abstractmethod
    def run(self, ctx: CheckContext) -> None:
        """Raise Reject to reject. Whatever is put in ctx.report is saved with the job."""


@dataclass(frozen=True)
class Measurement:
    """One bench shape, timed: what a verdict rule decides on."""
    task: Task
    gpu: Gpu
    mode: str | None
    key: str                                    # the shape as text, e.g. "4096x8192"
    shape: tuple
    t_ms: float                                 # median
    speedup: float | None                       # vs the baseline; None = no baseline
    baseline_ms: float | None
    t_min_ms: float                             # the speed limit: no kernel can be faster
    limits: dict[str, Any] = field(default_factory=dict)       # the numbers behind it, as saved with the job
    kernels: dict[str, dict] = field(default_factory=dict)     # per kernel: registers, shared memory, grid, ...


class VerdictRule(ABC):
    """Judges a correct candidate by its speed. Settings key: verdict_rules."""

    @abstractmethod
    def apply(self, m: Measurement) -> Reject | str | None:
        """A Reject to reject (returned, not raised), a flag such as "REVIEW_SPEEDUP" to accept with a mark, or None."""


# ------------------------------------------------------------------ the judge's own machinery

@dataclass
class CompileResult:
    ok: bool
    cubin: bytes = b""
    log: str = ""
    lowered_names: dict[str, str] = field(default_factory=dict)   # kernel name -> symbol in the CUBIN
    error: str = ""


class Compiler(ABC):
    """Turns CUDA source into a binary for the GPU. Settings key: compiler."""

    @abstractmethod
    def compile(self, source: str, kernel_names: list[str], options: list[str]) -> CompileResult:
        """For the GPU in use (kernel_judge.gpu.active().arch). Runs without a CUDA context, in a worker process."""


class ClockMonitor(ABC):
    """Records the GPU's clocks while something is timed. Settings key: clock_monitor.

    A sample is {"t": time.time(), "sm": MHz, "mem": MHz, "temp": C, "reasons": throttle bits as in nvidia-smi's
    clocks_event_reasons.active, "util": %}. Unknown values are None. No samples at all is allowed: the judge then
    can't notice throttling or a change of memory clock."""

    def __init__(self):
        self.samples: list[dict] = []

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    def __enter__(self) -> ClockMonitor:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def window(self, t0: float, t1: float) -> list[dict]:
        return [s for s in self.samples if t0 <= s["t"] <= t1]


class JobQueue(ABC):
    """Decides which waiting job runs next. Jobs still run one at a time. Settings key: queue.

    The judge calls it under a lock, so it needs none of its own. Baseline jobs go through it too (kind "baseline"):
    a queue that holds them back leaves candidates without a fresh baseline."""

    @abstractmethod
    def put(self, job_id: str, job: dict) -> None: ...

    @abstractmethod
    def next(self) -> str | None:
        """Remove and return the job to run now; None if nothing waits."""

    @abstractmethod
    def waiting(self) -> list[str]:
        """The waiting jobs in the order they would run now."""


class Listener(ABC):
    """Told about every finished candidate. Settings key: listeners. An error here is printed and changes nothing."""

    @abstractmethod
    def on_verdict(self, job: dict) -> None:
        """job: the saved row, with job_id, task, agent_id, verdict, category, speedup, latency_ms, summary, ..."""


class Store(ABC):
    """Keeps jobs, baselines and measurements. Settings key: store. Used from several threads.

    Baselines and bandwidths belong to the GPU in use (kernel_judge.gpu.active().name) and must be kept apart by it.
    storage/sqlite.py lists every field of a job."""

    # --- jobs
    @abstractmethod
    def new_job(self, fields: dict) -> str:
        """Save a new job under the next free id and return the id. Unknown fields are ignored."""

    @abstractmethod
    def update_job(self, job_id: str, **fields) -> None: ...

    @abstractmethod
    def job(self, job_id: str) -> dict | None: ...

    @abstractmethod
    def jobs(self, run_id: str, kind: str | None = None) -> list[dict]:
        """A run's jobs, oldest first."""

    @abstractmethod
    def leaderboard(self, run_id: str, agent_id: str | None, accepted_only: bool, limit: int) -> list[dict]:
        """Finished candidates: accepted ones fastest first (full mode before quick), or all of them newest first."""

    @abstractmethod
    def recent(self, field_name: str, n: int) -> list[float]:
        """The latest n known values of a numeric job field, such as "test_time_s"."""

    @abstractmethod
    def fail_unfinished(self, reason: str) -> int:
        """Reject (INFRA) the jobs a stopped judge left behind. Returns how many."""

    @abstractmethod
    def folder(self, job_id: str) -> Path:
        """A local folder for the job's files, created if needed. The GPU process reads and writes it."""

    # --- measurements
    @abstractmethod
    def add_baseline(self, job_id: str, task: str, shape_key: str, summary: dict, measured_at: float,
                     result: dict) -> None: ...

    @abstractmethod
    def latest_baseline(self, task: str, shape_key: str, mem_mhz: float | None = None,
                        since: float = 0) -> dict | None:
        """The newest one, or the newest one measured at this memory clock. Has median_ms, measured_at, mem_mhz."""

    @abstractmethod
    def add_bandwidth(self, job_id: str, gbs: float, measured_at: float, read_gbs: float | None = None,
                      mem_mhz: float | None = None) -> None: ...

    @abstractmethod
    def latest_bandwidth(self, mem_mhz: float | None = None, since: float = 0) -> dict | None:
        """Like latest_baseline. Has gbs, read_gbs, measured_at, mem_mhz."""

    @abstractmethod
    def add_clock_samples(self, job_id: str, shape_key: str, samples: list[dict]) -> None: ...


class Platform(ABC):
    """What differs between operating systems. Picked automatically (kernel_judge/platforms/)."""

    @abstractmethod
    def load_cuda_driver(self) -> Any:
        """The CUDA driver library, through ctypes."""

    @abstractmethod
    def load_nvrtc(self, torch_lib: Path) -> Any:
        """The runtime compiler that ships with PyTorch, through ctypes."""

    @abstractmethod
    def kill_tree(self, pid: int) -> None:
        """Stop a process and everything it started."""

    def popen_options(self) -> dict:
        """Extra subprocess.Popen arguments for background processes."""
        return {}
