"""Pluggable task interface (§6). Adding a kernel = adding kernel_judge/tasks/<name>/task.py + public/README.md."""
from __future__ import annotations

import copy
import importlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch

from kernel_judge import gpu
from kernel_judge.gpu_process.guards import Layout


@dataclass(frozen=True)
class Case:
    name: str
    shape: tuple
    layout: str = "aligned"
    dist: str = "normal"
    seed: int = 0
    public: bool = False
    hint: str = ""                     # coarse category shown when a hidden case fails
    variant: str = ""                  # task-specific extra knob (e.g. label pattern, value scale)


@dataclass
class OutSpec:
    shape: tuple
    dtype: torch.dtype = torch.float32
    layout: Layout = field(default_factory=Layout)


class Task:
    name: str = ""
    dtype = torch.float32
    fp32_only: bool = True
    launcher_signature: tuple[str, ...] = ()
    input_names: tuple[str, ...] = ()
    output_names: tuple[str, ...] = ()
    public_cases: list[Case] = []
    hidden_cases: list[Case] = []
    bench_shapes: list[tuple] = []     # a GPU profile can replace these (load_task)
    atol: float = 1e-4
    rtol: float = 1e-4
    deterministic: bool = True
    max_plausible_speedup: float | None = None     # REVIEW cap, set by the GPU profile
    bound: str = "memory"              # "memory" | "compute"
    traffic: str = "rw"                # memory-bound speed limit: "rw" = best read+write probe, "read" = read-only probe
    launcher_constants: dict = {}
    memo_case: Case | None = None      # used for the A/B/A' + determinism checks
    profile_case: Case | None = None   # used for the profiler (hidden-kernel) check
    # Batch-invariance check (§5 stage 6h), None = skipped. Dim 0 of the case shape, of every input and of every
    # output must be the batch: the runner slices this one input into chunks of config.BATCH_SIZES.
    batch_case: Case | None = None
    baseline_label: str = "eager"      # what the speedup is measured against (shown to agents)

    def workspace_bytes(self, shape) -> int:
        """Scratch space (bytes) passed as the launcher's last argument `ws` (§4). Tasks that use it must
        end launcher_signature with "ws". The judge allocates float32, NaN-poisoned, guarded."""
        return 0

    @property
    def uses_workspace(self) -> bool:
        return bool(self.launcher_signature) and self.launcher_signature[-1] == "ws"

    def workspace_elems(self, shape) -> int:
        return max(1, -(-int(self.workspace_bytes(shape)) // 4))

    # --- per-case data
    def make_inputs(self, case: Case) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def input_layouts(self, case: Case) -> dict[str, Layout]:
        return {n: Layout() for n in self.input_names}

    def alloc_outputs(self, case: Case) -> dict[str, OutSpec]:
        raise NotImplementedError

    def reference(self, inputs64: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def baseline(self, inputs: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor]):
        """Eager PyTorch (or cuBLAS). Either writes into the judge-allocated outputs (destination passing,
        returns None) or returns {name: tensor}; returned tensors are copied into the outputs after timing,
        so ops without an out= variant aren't charged for an extra copy."""
        raise NotImplementedError

    def cost(self, shape) -> tuple[float, float]:
        """(flops, bytes) for the speed-of-light bound."""
        raise NotImplementedError

    def tolerance(self, case: Case, ref: dict | None = None) -> tuple[float, float]:
        """(atol, rtol) for |out - ref| <= atol + rtol * |ref|. `ref` is the FP64 reference dict when known."""
        return self.atol, self.rtol

    def selftest_skip(self, case: Case) -> bool:
        """True for cases that are deliberately degenerate (e.g. softmax over 1 column = all ones)."""
        return False

    # --- hooks for tasks that need data measured in the baseline process (e.g. cuBLAS error, SGEMM)
    def prepare_cache(self) -> dict | None:
        """Runs inside the baseline runner (GPU available). Returns a small report or None."""
        return None

    def cache_ready(self) -> bool:
        return True

    def extra_checks(self, inputs: dict, outputs: dict, case: Case) -> list[str]:
        return []

    def bench_case(self, shape) -> Case:
        return Case(name=f"bench_{'x'.join(map(str, shape))}", shape=tuple(shape), seed=4242, public=True)

    # --- public material
    def public_dir(self) -> Path:
        return Path(importlib.import_module(type(self).__module__).__file__).parent / "public"

    shape_labels: tuple[str, ...] = ()     # names of the shape's dims in the README, e.g. ("N", "V")

    def format_shape(self, shape) -> str:
        if not self.shape_labels:
            return str(tuple(shape))
        if len(set(shape)) == 1:
            return "=".join(self.shape_labels) + f"={shape[0]}"
        return ", ".join(f"{n}={s}" for n, s in zip(self.shape_labels, shape))

    def readme(self) -> str:
        """The public README with its {{...}} fields filled in for the GPU in use and the first bench shape."""
        g, shape = gpu.active(), self.bench_shapes[0]
        notes = g.task(self.name).notes
        flops, nbytes = self.cost(shape)
        first, *rest = [f"`{self.format_shape(s)}`" for s in self.bench_shapes]
        values = {
            "gpu": f"{g.name.removeprefix('NVIDIA ')}, {'measured' if g.calibrated else 'detected'}",
            "summary": notes.get("summary") or g.describe(),
            "arch": g.arch, "num_sms": g.num_sms, "cores": g.cores, "smem_kb": g.smem_optin_limit // 1024,
            "max_clock": f"{g.max_sm_clock_mhz:g}", "peak_tflops": f"{g.peak_flops() / 1e12:.2f}",
            "bandwidth": (f"Measured device-to-device copy bandwidth: **~{g.copy_bw_gbs:g} GB/s**" if g.calibrated else
                          f"Memory bandwidth on paper: {g.copy_bw_gbs:.0f} GB/s"),
            "gflop": f"{flops / 1e9:.1f}", "t_min_flops": f"{flops / g.peak_flops() * 1e3:.1f}",
            "t_min_bytes": f"{nbytes / (g.copy_bw_gbs * 1e9) * 1e3:.1f}",
            "bench": first + (" (first, the headline) and " + ", ".join(rest) if rest else ""),
        }

        def fill(m):
            kind, _, key = m[1].partition(":")
            return notes.get(key, "") if kind == "note" else str(values[kind])

        return re.sub(r"\{\{([\w:]+)\}\}", fill, (self.public_dir() / "README.md").read_text(encoding="utf-8"))


def sample(dist: str, shape, gen: torch.Generator) -> torch.Tensor:
    """FP32 CPU tensor from a named distribution."""
    if dist == "normal":
        return torch.randn(shape, generator=gen)
    if dist == "uniform":
        return torch.rand(shape, generator=gen) * 2 - 1
    if dist == "laplace":
        u = torch.rand(shape, generator=gen, dtype=torch.float64).clamp_(1e-12, 1 - 1e-12) - 0.5
        return (-torch.sign(u) * torch.log1p(-2 * u.abs())).float()
    if dist == "lognormal":
        return torch.randn(shape, generator=gen).exp_()
    if dist == "normal+100":
        return torch.randn(shape, generator=gen) + 100
    if dist == "normalx20":
        return torch.randn(shape, generator=gen) * 20
    if dist == "extreme":
        x = torch.randn(shape, generator=gen)
        m = torch.rand(shape, generator=gen)
        x[m < 0.03] = 90.0
        x[(m >= 0.03) & (m < 0.06)] = -90.0
        x[(m >= 0.06) & (m < 0.08)] = 88.5
        return x
    raise ValueError(f"unknown distribution {dist}")


_REGISTRY = {
    "swiglu": "kernel_judge.tasks.swiglu.task",
    "sgemm": "kernel_judge.tasks.sgemm.task",
    "cross_entropy": "kernel_judge.tasks.cross_entropy.task",
    "softmax": "kernel_judge.tasks.softmax.task",
    "rmsnorm": "kernel_judge.tasks.rmsnorm.task",
    "attention": "kernel_judge.tasks.attention.task",
}


def available_tasks() -> list[str]:
    return sorted(_REGISTRY)


def load_task(name: str) -> Task:
    """The task as judged on the GPU in use: a copy with that GPU profile's bench shapes and REVIEW cap."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown task {name!r}; available: {', '.join(available_tasks())}")
    task = copy.copy(importlib.import_module(_REGISTRY[name]).TASK)
    s = gpu.active().task(name)
    if s.bench_shapes:
        task.bench_shapes = list(s.bench_shapes)
    task.max_plausible_speedup = s.max_plausible_speedup
    return task
