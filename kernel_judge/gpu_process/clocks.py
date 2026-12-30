"""Background nvidia-smi sampler for SM clock, memory clock, temperature and throttle reasons."""
from __future__ import annotations

import subprocess
import threading
import time
from datetime import datetime

from kernel_judge import config, gpu

FIELDS = "timestamp,clocks.sm,clocks.mem,temperature.gpu,clocks_event_reasons.active,utilization.gpu"


def _num(s):
    s = s.strip().split()[0] if s.strip() else ""
    try:
        return int(s, 16) if s.startswith("0x") else float(s)
    except ValueError:
        return None


class ClockLogger:
    def __init__(self, interval_ms: int = config.CLOCK_SAMPLE_MS):
        self.interval_ms = interval_ms
        self.samples: list[dict] = []
        self._proc = None
        self._thread = None

    def __enter__(self):
        uuid = gpu.active().uuid
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", *(["-i", uuid] if uuid else []), f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits",
                 f"-lms", str(self.interval_ms)],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            self._proc = None
            return self
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        return self

    def _read(self):
        for line in self._proc.stdout:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            try:
                ts = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            except ValueError:
                ts = time.time()
            self.samples.append({"t": ts, "sm": _num(parts[1]), "mem": _num(parts[2]),
                                 "temp": _num(parts[3]), "reasons": _num(parts[4]),
                                 "util": _num(parts[5])})

    def __exit__(self, *exc):
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread:
            self._thread.join(timeout=2)

    def window(self, t0: float, t1: float) -> list[dict]:
        return [s for s in self.samples if t0 <= s["t"] <= t1]


def same_mem_clock(a: float, b: float) -> bool:
    return abs(a - b) <= config.MEM_CLOCK_TOL * max(a, b)


def assess(samples: list[dict]) -> dict:
    """Summary + stability verdict for samples taken during a timing phase.

    Samples flagged GPU-idle (reason bit 0x1, e.g. while the host compares an output) are excluded
    from the clock rules: an idle GPU ramps its clocks down by design.

    `mem` is the memory clock the whole phase ran at. It is None when there were no samples or when the clock
    changed on the way (`mem_changed`), because such a timing belongs to no single memory clock."""
    busy = [s for s in samples if s["sm"] and not (int(s["reasons"] or 0) & 0x1)]
    sm = [s["sm"] for s in busy] or [s["sm"] for s in samples if s["sm"]]
    if not sm:
        return {"n": 0, "stable": True, "note": "no clock samples", "mem": None, "mem_max": None, "mem_changed": False}
    mem = sorted(s["mem"] for s in busy if s["mem"])
    mem_changed = bool(mem) and not same_mem_clock(mem[0], mem[-1])
    sm_sorted = sorted(sm)
    med = sm_sorted[len(sm) // 2]
    reasons = 0
    for s in samples:
        if s["reasons"]:
            reasons |= int(s["reasons"])
    bad_bits = reasons & config.BAD_THROTTLE_BITS
    dropped = min(sm) < config.CLOCK_DROP_FRACTION * med
    return {"n": len(sm), "n_idle": len(samples) - len(busy), "sm_max": max(sm), "sm_median": med, "sm_min": min(sm),
            "mem": mem[len(mem) // 2] if mem and not mem_changed else None, "mem_max": mem[-1] if mem else None,
            "mem_changed": mem_changed,
            "temp_max": max((s["temp"] or 0) for s in samples),
            "reasons_seen": hex(reasons), "stable": not (bad_bits or dropped),
            "why_unstable": ("throttle bits " + hex(bad_bits)) if bad_bits else ("SM clock dropped" if dropped else "")}
