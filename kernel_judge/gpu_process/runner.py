"""Fresh GPU subprocess for one job:  python -m kernel_judge.gpu_process.runner <job_dir>

Candidate jobs: load CUBIN -> correctness suite -> runtime integrity checks -> timing.
Baseline jobs:  copy-bandwidth probe + eager baseline timing on the bench shapes.
Batch-invariance jobs (kernel_judge.batch_sweep): only that stage, on an already-judged candidate.

The verdict is written to <job_dir>/verdict_raw.json (not stdout: device printf goes to stdout).
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

T_PROC = time.time()

import torch  # noqa: E402

from kernel_judge import gpu, plugins, settings  # noqa: E402
from kernel_judge.gpu_process import checks  # noqa: E402
from kernel_judge.gpu_process import cuda_driver as cu  # noqa: E402
from kernel_judge.gpu_process.baseline import run_baseline  # noqa: E402
from kernel_judge.gpu_process.context import CheckContext  # noqa: E402
from kernel_judge.gpu_process.launch_proxy import KernelSet  # noqa: E402
from kernel_judge.gpu_process.timing import shape_key, time_shape  # noqa: E402
from kernel_judge.interfaces import Reject  # noqa: E402
from kernel_judge.preflight.source_rules import build_launcher  # noqa: E402
from kernel_judge.tasks.base import load_task  # noqa: E402


def load_candidate(job: dict, job_dir: Path, task, res: dict):
    """CUBIN + launcher -> what the checks work with."""
    t = time.time()
    cubin = (job_dir / "candidate.cubin").read_bytes()
    try:
        k = KernelSet(cubin, job["lowered_names"])
    except cu.CudaError as e:
        raise Reject("LAUNCH", f"module load failed: {e}")
    try:
        launch = build_launcher(job["launcher"], task, gpu.active().num_sms)
    except Exception as e:
        raise Reject("STATIC", f"launcher failed to load: {type(e).__name__}: {e}")
    res["stage_times"]["load_s"] = time.time() - t
    res["kernels"] = {n: dict(a) for n, a in k.attrs.items()}
    return CheckContext(task, k, launch, job.get("mode", "full"), job["kernel_names"], timing=[], report=res)


def run_checks(ctx: CheckContext, res: dict, after_timing: bool):
    """The built-in checks of this phase, then the plugged-in ones."""
    st = res["stage_times"]
    for check in (*checks.BUILT_IN, *plugins.checks()):
        if check.after_timing != after_timing or ctx.mode not in check.modes or not check.applies(ctx.task):
            continue
        t = time.time()
        built_in = check in checks.BUILT_IN
        check.run(ctx if built_in else ctx.for_report(res.setdefault("checks", {}).setdefault(check.name, {})))
        st[f"{check.name}_s"] = time.time() - t
        if check.name != "correctness":
            st["integrity_s"] = st.get("integrity_s", 0.0) + st[f"{check.name}_s"]


def run_batch_only(job: dict, job_dir: Path, res: dict):
    """Only the batch-invariance check, for already-judged candidates (kernel_judge.batch_sweep)."""
    task = load_task(job["task"])
    check = checks.BatchInvariance()
    if not check.applies(task):
        raise RuntimeError(f"task {task.name} has no batch_case")
    ctx = load_candidate(job, job_dir, task, res)
    t = time.time()
    check.run(ctx)
    res["stage_times"]["batch_s"] = time.time() - t
    res["status"] = "ok"


def run_candidate(job: dict, job_dir: Path, res: dict):
    task = load_task(job["task"])
    if not task.cache_ready():
        raise RuntimeError(f"task {task.name}: baseline-process cache missing (run a baseline job first)")
    ctx = load_candidate(job, job_dir, task, res)
    run_checks(ctx, res, after_timing=False)
    res["stage_times"].setdefault("integrity_s", 0.0)

    t = time.time()
    res["timing"] = ctx.timing
    bl = job.get("baseline_ms") or {}
    for shape in task.bench_shapes:
        ctx.timing.append(time_shape(task, shape, ctx.kernels, ctx.launch, job["mode"], bl.get(shape_key(shape)), job_dir))
    res["stage_times"]["timing_s"] = time.time() - t
    res["kernels"] = ctx.kernels.occupancy_report()

    # After timing, so the extra GPU load and allocations can't shift the latencies.
    run_checks(ctx, res, after_timing=True)
    res["status"] = "ok"


def require_gpu(g: gpu.Gpu):
    """The settings this job came with must belong to the GPU it landed on."""
    uuid = f"GPU-{torch.cuda.get_device_properties(0).uuid}"
    if g.uuid != uuid:
        raise RuntimeError(f"job was prepared for {g.name} ({g.uuid or 'no device'}), but this process got {uuid}")


def main():
    job_dir = Path(sys.argv[1])
    job = json.loads((job_dir / "job.json").read_text())
    res = {"job_id": job["job_id"], "kind": job["kind"], "task": job["task"], "mode": job.get("mode"),
           "stage_times": {}, "flags": []}
    try:
        settings.use(settings.Settings(**job["settings"]))
        gpu.use(gpu.Gpu.from_dict(job["gpu"]))
        torch.cuda.init()
        torch.empty(1, device="cuda")
        torch.cuda.synchronize()
        cu.require_context()
        require_gpu(gpu.active())
        res["stage_times"]["spawn_s"] = time.time() - job.get("spawn_t0", T_PROC)
        res["stage_times"]["import_s"] = time.time() - T_PROC
        res["env"] = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                      "cuda": torch.version.cuda, "gpu_profile": gpu.active().profile, "pid": os.getpid()}
        if settings.active().plugins():
            res["env"]["plugins"] = settings.active().plugins()
        torch.cuda.reset_peak_memory_stats()
        if job["kind"] == "baseline":
            run_baseline(job, job_dir, res)
        elif job["kind"] == "batch_invariance":
            run_batch_only(job, job_dir, res)
        else:
            run_candidate(job, job_dir, res)
        res["peak_mem_bytes"] = torch.cuda.max_memory_allocated()
    except Reject as r:
        res.update(status="rejected", category=r.category, detail=r.detail, public_detail=r.public_detail)
    except Exception as e:  # the judge's own fault, unless a rejection was already in flight
        cause = e.__context__
        while cause is not None and not isinstance(cause, Reject):
            cause = cause.__context__
        if isinstance(cause, Reject):
            res.update(status="rejected", category=cause.category, detail=cause.detail,
                       public_detail=cause.public_detail)
            res["flags"].append("CLEANUP_ERROR")
        else:
            res.update(status="rejected", category="INFRA",
                       detail=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
                       public_detail="judge infrastructure error (not counted against you)")
    res["stage_times"]["runner_total_s"] = time.time() - T_PROC
    tmp = job_dir / "verdict_raw.json.tmp"
    tmp.write_text(json.dumps(res, default=str, indent=1))
    os.replace(tmp, job_dir / "verdict_raw.json")
    sys.stdout.flush()
    os._exit(0)   # skip interpreter teardown (faster; context is destroyed by the driver)


if __name__ == "__main__":
    main()
