"""Baseline jobs: time what the task is compared with, in a process that never runs a candidate."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from kernel_judge import config, gpu
from kernel_judge.gpu_process.bandwidth import steady_bandwidth_probe
from kernel_judge.gpu_process.buffers import CaseBuffers, compare, to64
from kernel_judge.gpu_process.timing import clock_flags, shape_key, time_callable, time_until_steady
from kernel_judge.stats import summarize
from kernel_judge.tasks.base import load_task


def _baseline_kernels(fn) -> list[str]:
    """Names of the CUDA kernels one baseline call runs (e.g. which cuBLAS kernel was picked)."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sorted({e.name for e in prof.events() if e.device_type == DeviceType.CUDA})


def run_baseline(job: dict, job_dir: Path, res: dict):
    task = load_task(job["task"])
    st = res["stage_times"]
    t = time.time()
    if job.get("bandwidth", True):
        res["bandwidth"] = steady_bandwidth_probe()
    st["bandwidth_s"] = time.time() - t
    t = time.time()
    res["baselines"] = []
    flush = torch.empty(gpu.active().l2_flush_bytes // 4, device="cuda")
    for shape in task.bench_shapes:
        case = task.bench_case(shape)
        inputs = task.make_inputs(case)
        bufs = CaseBuffers(task, case, inputs)
        ins = {n: bufs.gin[n].view for n in bufs.gin}
        outs = {n: bufs.gout[n].view for n in bufs.gout}
        fn = lambda: task.baseline(ins, outs)  # noqa: E731
        attempts = time_until_steady(             # same clock rules as candidates
            lambda attempt: time_callable(fn, config.TRIALS_FULL, config.WARMUP, flush, bufs.poison,
                                          warmup_min_s=config.WARMUP_MIN_S))
        ev, wall, clock, *_ = attempts[-1]
        bufs.poison()
        r = fn()
        if r:                                   # baseline returned tensors instead of writing in place
            for n, v in r.items():
                outs[n].copy_(v)
        torch.cuda.synchronize()
        out = bufs.outputs_cpu()
        bufs.free()
        ref = task.reference(to64(inputs))
        errs = {n: compare(out[n], ref[n], *task.tolerance(case, ref)) for n in task.output_names}
        key = shape_key(shape)
        (job_dir / f"timings_{key}.json").write_text(json.dumps({"event_ms": ev, "wall_ms": wall}))
        flags = clock_flags(attempts)
        res["baselines"].append({"shape": list(shape), "key": key, "event": summarize(ev), "wall": summarize(wall),
                                 "clock": clock, "flags": flags,
                                 "max_abs_err": {n: errs[n]["max_abs"] for n in errs},
                                 "ok": all(errs[n]["n_bad"] == 0 for n in errs)})
    # Which kernels the baseline runs (e.g. which cuBLAS kernel was picked). Only after ALL timing: once CUPTI is
    # enabled in a process it perturbs later launches (it doubled the variance of a later SGEMM shape).
    for b in res["baselines"]:
        case = task.bench_case(tuple(b["shape"]))
        bufs = CaseBuffers(task, case, task.make_inputs(case))
        ins = {n: bufs.gin[n].view for n in bufs.gin}
        outs = {n: bufs.gout[n].view for n in bufs.gout}
        try:
            b["kernels"] = _baseline_kernels(lambda: task.baseline(ins, outs))
        except Exception as e:  # informational only
            b["kernels"] = [f"profiler failed: {e}"]
        bufs.free()
    st["timing_s"] = time.time() - t
    t = time.time()
    rep_ = task.prepare_cache()
    if rep_ is not None:
        res["cache"] = rep_
    st["cache_s"] = time.time() - t
    res["status"] = "ok"
