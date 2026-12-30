"""What a check gets to work with."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

from kernel_judge.gpu_process.buffers import CaseBuffers, one_call
from kernel_judge.gpu_process.launch_proxy import KernelSet
from kernel_judge.tasks.base import Case, Task


@dataclass(frozen=True)
class CheckContext:
    task: Task
    kernels: KernelSet                 # the compiled kernels; kernels.attrs[name] has regs, static_smem, local_bytes
    launch: Callable                   # the candidate's launch(k, ...)
    mode: str                          # "quick" or "full"
    kernel_names: list[str]
    timing: list[dict]                 # one entry per bench shape; empty before the timing
    report: dict = field(default_factory=dict)

    def for_report(self, report: dict) -> CheckContext:
        return replace(self, report=report)

    def call(self, case: Case, inputs: dict | None = None) -> dict:
        """Run the candidate once on a case and return its outputs as CPU tensors. Outputs start as NaN; writing out
        of bounds or into an input raises Reject, as in every built-in check."""
        inputs = self.task.make_inputs(case) if inputs is None else inputs
        bufs = CaseBuffers(self.task, case, inputs)
        try:
            one_call(bufs, self.kernels, self.launch, f"case {case.name}")
            out = bufs.outputs_cpu()
            bufs.check_inputs()
            return out
        finally:
            bufs.free()
