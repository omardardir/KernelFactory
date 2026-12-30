"""The timing protocol (§7), the same for candidates and baselines."""
from __future__ import annotations

import json
import random
import secrets
import time
from pathlib import Path

import torch

from kernel_judge import config, gpu, plugins
from kernel_judge.gpu_process.buffers import CaseBuffers, call_launcher, compare, gpu_sync, to64
from kernel_judge.gpu_process.clocks import assess
from kernel_judge.interfaces import Reject
from kernel_judge.stats import summarize


def shape_key(shape) -> str:
    return "x".join(str(s) for s in shape)


def time_callable(fn, n_trials: int, warmup: int, flush: torch.Tensor, reset, recheck=None,
                  recheck_idx=frozenset(), warmup_min_s: float = 0.0):
    """The one timing harness for candidates and baselines (§7). Returns (event_ms, wall_ms, t0, t1, calls).

    `reset` runs before every call of fn, warm-up included, and must leave the outputs and workspace as they are
    before a correctness call (NaN). If only the re-checked trials were reset, a kernel could read the output,
    find the previous trial's answer still there, and skip the work in every trial nobody checks (issue 1).

    A re-checked trial is followed by one untimed call, so the host-side comparison (GPU idle) can't
    leave the next timed trial running at ramped-down clocks."""
    calls = 0
    w_end = time.perf_counter() + warmup_min_s
    while calls < warmup or time.perf_counter() < w_end:
        reset()
        fn()
        gpu_sync("warmup")
        calls += 1
    ev, wall = [], []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.time()
    for i in range(n_trials):
        reset()                # before the flush, so the L2 holds none of the output either
        flush.zero_()
        torch.cuda.synchronize()
        start.record()
        w0 = time.perf_counter()
        fn()
        end.record()
        gpu_sync("timed trial")
        w1 = time.perf_counter()
        ev.append(start.elapsed_time(end))
        wall.append((w1 - w0) * 1e3)
        calls += 1
        if recheck and i in recheck_idx:
            recheck(i)
            reset()
            fn()
            gpu_sync("re-warm")
            calls += 1
    return ev, wall, t0, time.time(), calls


def time_until_steady(run, retime_unstable: bool = True) -> list[tuple]:
    """Call `run(attempt)` -> (event_ms, wall_ms, t0, t1, calls) under the clock logger, and once more if the clocks
    moved while it was timing. Returns every attempt as (event_ms, wall_ms, clock, samples, calls); the last counts.

    A memory clock that changed is always retimed, straight away: the trials mix two speeds, and cooling down would
    only let the clock drop again. Throttling or a dropping SM clock gets a cool-down first."""
    attempts = []
    for attempt in range(2):
        with plugins.clock_monitor() as cl:
            time.sleep(0.15)
            ev, wall, t0, t1, calls = run(attempt)
            time.sleep(0.05)
        clock = assess(cl.window(t0, t1))
        attempts.append((ev, wall, clock, cl.samples, calls))
        unstable = retime_unstable and not clock["stable"]
        if attempt == 1 or not (unstable or clock["mem_changed"]):
            break
        if unstable:
            time.sleep(config.COOLDOWN_S)
    return attempts


def clock_flags(attempts: list[tuple]) -> list[str]:
    clock = attempts[-1][2]
    return ((["CLOCK_UNSTABLE"] if not clock["stable"] else [])
            + (["MEM_CLOCK_CHANGED"] if clock["mem_changed"] else [])
            + (["RETIMED"] if len(attempts) > 1 else []))


def time_shape(task, shape, k, launch, mode: str, baseline_ms: float | None, art: Path) -> dict:
    case = task.bench_case(shape)
    inputs = task.make_inputs(case)
    bufs = CaseBuffers(task, case, inputs)
    flush = torch.empty(gpu.active().l2_flush_bytes // 4, device="cuda")
    ref = task.reference(to64(inputs))
    atol, rtol = task.tolerance(case, ref)
    k.sync_each = False

    def fn():
        call_launcher(launch, k, bufs.args, "timing")

    def recheck(i):
        out = bufs.outputs_cpu(check_guards=False)
        for n in task.output_names:
            c = compare(out[n], ref[n], atol, rtol)
            if c["n_bad"]:
                raise Reject("CORRECTNESS", f"timed trial {i}: output wrong ({c['n_bad']} bad elements) "
                             "although correctness passed (behaves differently when timed?)",
                             "output was wrong during a timed trial")

    try:
        bufs.poison()
        torch.cuda.synchronize()
        k.reset_counters()
        w0 = time.perf_counter()
        fn()
        gpu_sync("first timed call")
        first_ms = (time.perf_counter() - w0) * 1e3
        recheck(-1)
        calls = 1
        flags = []
        slow = bool(baseline_ms) and first_ms > config.SLOW_FACTOR * baseline_ms
        if slow:
            n, warm = config.TRIALS_SLOW, 1
            flags.append("SLOW")
        elif mode == "quick":
            n, warm = config.TRIALS_QUICK, config.WARMUP - 1   # same warm-up as full: only n differs
            flags.append("QUICK_ROUGH")
        else:
            n, warm = config.TRIALS_FULL, config.WARMUP - 1
        n_re = max(1, round(n * config.RECHECK_FRACTION))
        rng = random.Random(secrets.randbits(64))
        idx = frozenset(rng.sample(range(n), n_re))
        first_launches = k.launches
        attempts = time_until_steady(
            lambda attempt: time_callable(fn, n, warm if attempt == 0 else 2, flush, bufs.poison, recheck, idx,
                                          0.0 if slow else config.WARMUP_MIN_S),
            retime_unstable=mode != "quick")
        calls += sum(a[4] for a in attempts)
        ev, wall, clock, samples, _ = attempts[-1]
        flags += clock_flags(attempts)
        launches_per_call = (k.launches - first_launches) / max(1, calls - 1)
        bufs.outputs_cpu(check_guards=True)                # guards + inputs once more after all timed calls
        bufs.check_inputs()
        se, sw = summarize(ev), summarize(wall)
        if sw["median"] < 0.99 * se["median"] or sw["median"] > config.TIMER_MISMATCH_HI * se["median"]:
            flags.append("TIMER_MISMATCH")
        key = shape_key(shape)
        (art / f"timings_{key}.json").write_text(json.dumps({"event_ms": ev, "wall_ms": wall}))
        (art / f"clock_{key}.json").write_text(json.dumps(samples))
        return {"shape": list(shape), "key": key, "event": se, "wall": sw, "first_call_ms": first_ms,
                "launches_per_call": round(launches_per_call, 3), "rechecks": n_re, "clock": clock,
                "flags": flags}
    finally:
        k.sync_each = True
        bufs.free()
