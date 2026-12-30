"""The built-in verdict rules (§5 stage 8): is this speed physically possible, and is it plausible?"""
from __future__ import annotations

from kernel_judge import config
from kernel_judge.interfaces import Measurement, Reject, VerdictRule


class MemoryLimit(VerdictRule):
    """Memory-bound tasks: nobody moves the data faster than the measured bandwidth."""

    def apply(self, m: Measurement):
        if m.task.bound != "memory":
            return None
        if m.t_ms < config.MEM_REJECT_SOL * m.t_min_ms:
            return Reject("PLAUSIBILITY", f"{m.t_ms:.3f} ms is below {config.MEM_REJECT_SOL:.2f} x t_min "
                          f"({m.t_min_ms:.3f} ms): faster than the measured memory bandwidth allows")
        return "REVIEW_SOL" if m.t_ms < m.t_min_ms else None


class ComputeLimit(VerdictRule):
    """Compute-bound tasks: nobody does more FLOPs than all cores at the highest clock."""

    def apply(self, m: Measurement):
        if m.task.bound == "memory":
            return None
        if m.t_ms < config.COMPUTE_REJECT_SOL * m.t_min_ms:
            return Reject("PLAUSIBILITY", f"{m.t_ms:.3f} ms is below {config.COMPUTE_REJECT_SOL} x t_min "
                          f"({m.t_min_ms:.3f} ms at the {m.limits['plaus_clock_mhz']:.0f} MHz max clock)")
        return "REVIEW_PEAK" if m.limits["pct_plaus_peak"] > config.COMPUTE_REVIEW_PEAK else None


class SpeedupCap(VerdictRule):
    """A speedup above the task's cap on this GPU is more likely a judge bug than a great kernel."""

    def apply(self, m: Measurement):
        cap = m.task.max_plausible_speedup
        return "REVIEW_SPEEDUP" if m.speedup and cap and m.speedup > cap else None


BUILT_IN: tuple[VerdictRule, ...] = (MemoryLimit(), ComputeLimit(), SpeedupCap())
