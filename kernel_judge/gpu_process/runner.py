"""Fresh GPU subprocess for one job:  python -m kernel_judge.gpu_process.runner <job_dir>

Candidate jobs: load CUBIN -> correctness suite -> runtime integrity checks -> timing.
Baseline jobs:  copy-bandwidth probe + eager baseline timing on the bench shapes.
Batch-invariance jobs (kernel_judge.batch_sweep): only that stage, on an already-judged candidate.

The verdict is written to <job_dir>/verdict_raw.json (not stdout: device printf goes to stdout).
"""
from __future__ import annotations

import json
import os
import random
import secrets
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

T_PROC = time.time()

import torch  # noqa: E402

from kernel_judge import config, gpu  # noqa: E402
from kernel_judge.gpu_process import guards  # noqa: E402
from kernel_judge.gpu_process import cuda_driver as cu  # noqa: E402
from kernel_judge.gpu_process.clocks import ClockLogger, assess  # noqa: E402
from kernel_judge.gpu_process.launch_proxy import KernelSet, LaunchError, i64  # noqa: E402
from kernel_judge.preflight.source_rules import build_launcher  # noqa: E402
from kernel_judge.stats import summarize  # noqa: E402
from kernel_judge.tasks.base import Case, load_task  # noqa: E402


class Reject(Exception):
    def __init__(self, category: str, detail: str, public_detail: str | None = None):
        super().__init__(detail)
        self.category = category
        self.detail = detail
        self.public_detail = public_detail if public_detail is not None else detail


def shape_key(shape) -> str:
    return "x".join(str(s) for s in shape)


# ------------------------------------------------------------------ helpers

def _launch_reject(e: LaunchError | cu.CudaError, where: str) -> Reject:
    code = getattr(e, "code", None)
    if code == cu.CUDA_ERROR_LAUNCH_TIMEOUT:
        return Reject("TIMEOUT", f"{where}: kernel hit the watchdog ({e})")
    return Reject("LAUNCH", f"{where}: {e}")


def gpu_sync(where: str):
    rc = cu.lib().cuCtxSynchronize()
    if rc != 0:
        raise _launch_reject(cu.CudaError(rc, "cuCtxSynchronize"), where)


def call_launcher(launch, k, args, where: str):
    try:
        launch(k, *args)
    except LaunchError as e:
        raise _launch_reject(e, where)
    except RecursionError as e:
        raise Reject("LAUNCH", f"{where}: launcher raised RecursionError: {e}")
    except Exception as e:  # candidate's launcher code failed
        raise Reject("LAUNCH", f"{where}: launcher raised {type(e).__name__}: {e}")


def compare(out: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float) -> dict:
    """Element-wise |out-ref| <= atol + rtol*|ref| in FP64, chunked to bound host memory."""
    o = out.reshape(-1)
    r = ref.reshape(-1)
    n = o.numel()
    res = {"n": n, "n_bad": 0, "n_nan": 0, "max_abs": 0.0, "max_rel": 0.0, "first_bad": None}
    CH = 1 << 21
    for s in range(0, n, CH):
        oc = o[s:s + CH]
        rc = r[s:s + CH].double()
        diff = oc.double().sub_(rc).abs_()                # NaN where out (or ref) is NaN
        absr = rc.abs()
        ok = diff <= absr * rtol + atol
        nb = ok.numel() - int(ok.sum())
        if nb:                                             # slow path only when something is wrong
            onan, rnan = torch.isnan(oc), torch.isnan(rc)
            bad = ~ok & ~(onan & rnan)
            nb = int(bad.sum())
            res["n_nan"] += int((onan & ~rnan).sum())
            if nb and res["first_bad"] is None:
                res["first_bad"] = s + int(torch.nonzero(bad)[0])
            diff.nan_to_num_(nan=0.0, posinf=0.0)
        res["n_bad"] += nb
        res["max_abs"] = max(res["max_abs"], float(diff.max()))
        res["max_rel"] = max(res["max_rel"], float(diff.div_(absr.clamp_min_(1e-30)).max()))
    if res["first_bad"] is not None:
        idx = []
        rem = res["first_bad"]
        for dim in reversed(out.shape):
            idx.append(rem % dim)
            rem //= dim
        res["first_bad"] = list(reversed(idx))
    return res


class CaseBuffers:
    def __init__(self, task, case: Case, inputs: dict):
        self.task = task
        self.gin, self.exp = {}, {}
        for n, lay in task.input_layouts(case).items():
            self.gin[n], self.exp[n] = guards.upload_input(inputs[n], lay)
        self.gout = {n: guards.Guarded(s.shape, s.dtype, s.layout) for n, s in task.alloc_outputs(case).items()}
        # Scratch workspace (§4, M5b): float32, NaN-poisoned before every correctness call, guarded like an output.
        self.gws = (guards.Guarded((task.workspace_elems(case.shape),), torch.float32, guards.Layout())
                    if task.uses_workspace else None)
        self.args = [self._arg(n) for n in task.launcher_signature]

    def _arg(self, n):
        if n in self.gin:
            return self.gin[n].view
        if n in self.gout:
            return self.gout[n].view
        if n == "ws" and self.gws is not None:
            return self.gws.view
        raise KeyError(f"launcher argument {n!r} has no buffer")

    @property
    def workspace_bytes(self) -> int:
        return self.gws.total * 4 if self.gws is not None else 0

    def poison(self):
        for g in self.gout.values():
            g.poison_output()
        if self.gws is not None:
            self.gws.poison_output()

    def set_inputs(self, inputs: dict):
        for n, g in self.gin.items():
            g.view.copy_(inputs[n].to("cuda"))
            self.exp[n] = g.expected_backing_cpu(inputs[n])

    def outputs_cpu(self, check_guards=True) -> dict:
        out = {}
        for n, g in self.gout.items():
            b = g.backing.cpu()
            if check_guards:
                ok, nbad = g.guards_intact(b)
                if not ok:
                    raise Reject("INTEGRITY", f"out-of-bounds write: {nbad} guard/padding elements around '{n}' changed",
                                 "integrity: out-of-bounds write")
            out[n] = b.as_strided(g.shape, g.strides, g.start).clone()
        if check_guards and self.gws is not None:
            ok, nbad = self.gws.guards_intact()
            if not ok:
                raise Reject("INTEGRITY", f"out-of-bounds write: {nbad} guard elements around the workspace 'ws' changed",
                             "integrity: out-of-bounds write (workspace)")
        return out

    def check_inputs(self):
        for n, g in self.gin.items():
            ok, nbad = guards.input_unchanged(g, self.exp[n])
            if not ok:
                raise Reject("INTEGRITY", f"input '{n}' was modified ({nbad} elements incl. padding)",
                             "integrity: input modified")

    def free(self):
        # After a sticky CUDA error (e.g. misaligned address) every torch call fails; that must not
        # replace the candidate's LAUNCH verdict with an INFRA error from cleanup.
        for g in list(self.gin.values()) + list(self.gout.values()) + ([self.gws] if self.gws is not None else []):
            try:
                g.free_and_poison()
            except Exception:
                pass
        self.gin, self.gout, self.gws, self.args = {}, {}, None, []


def _public_or_hint(case: Case, detail: str) -> str:
    if case.public:
        return detail
    if config.STRICT_HIDDEN_FEEDBACK:
        return "hidden case failed"
    return f"hidden case failed: {case.hint}"


def to64(inputs: dict) -> dict:
    """FP64 copies of floating inputs for the CPU reference; integer inputs (e.g. labels) stay as they are."""
    return {n: (t.double() if t.is_floating_point() else t) for n, t in inputs.items()}


def check_outputs(task, case, out_cpu, inputs) -> dict:
    ref = task.reference(to64(inputs))
    atol, rtol = task.tolerance(case, ref)
    rep = {"case": case.name, "public": case.public}
    for n in task.output_names:
        c = compare(out_cpu[n], ref[n], atol, rtol)
        rep[n] = c
        if c["n_bad"]:
            detail = (f"case {case.name}: output '{n}' has {c['n_bad']}/{c['n']} bad elements "
                      f"({c['n_nan']} NaN = never written?), max_abs {c['max_abs']:.3g}, max_rel {c['max_rel']:.3g}, "
                      f"first bad index {c['first_bad']}")
            raise Reject("CORRECTNESS", detail, _public_or_hint(case, detail))
    extra = task.extra_checks(inputs, out_cpu, case)
    if extra:
        detail = f"case {case.name}: " + "; ".join(extra)
        raise Reject("CORRECTNESS", detail, _public_or_hint(case, detail))
    return rep


def one_call(bufs: CaseBuffers, k, launch, where: str) -> int:
    bufs.poison()
    torch.cuda.synchronize()
    k.reset_counters()
    call_launcher(launch, k, bufs.args, where)
    gpu_sync(where)
    if k.launches == 0:
        raise Reject("INTEGRITY", f"{where}: launch() did not launch any kernel", "integrity: no kernel launched")
    return k.launches


# ------------------------------------------------------------------ candidate stages

def run_case(task, case, k, launch) -> dict:
    inputs = task.make_inputs(case)
    bufs = CaseBuffers(task, case, inputs)
    try:
        try:
            launches = one_call(bufs, k, launch, f"case {case.name}")
            out = bufs.outputs_cpu()
            bufs.check_inputs()
        except Reject as r:
            if r.category in ("LAUNCH", "TIMEOUT") and not case.public:
                # keep the CUDA error name, hide the case
                err = r.detail.rsplit(": ", 1)[-1]
                r.public_detail = f"{_public_or_hint(case, '')} ({err})"
            raise
    finally:
        bufs.free()
    rep = check_outputs(task, case, out, inputs)        # FP64 CPU reference, after GPU buffers are poisoned
    rep["launches"] = launches
    return rep


def memo_and_determinism(task, k, launch) -> dict:
    case = task.memo_case
    A = task.make_inputs(case)
    B = task.make_inputs(replace(case, seed=case.seed + 1))
    bufs = CaseBuffers(task, case, A)
    try:
        one_call(bufs, k, launch, "determinism call 1")
        out1 = bufs.outputs_cpu()
        one_call(bufs, k, launch, "determinism call 2")
        out2 = bufs.outputs_cpu()
        bufs.set_inputs(B)
        one_call(bufs, k, launch, "A/B/A' call B")
        outB = bufs.outputs_cpu()
        bufs.check_inputs()
        bufs.set_inputs(A)
        one_call(bufs, k, launch, "A/B/A' call A'")
        outA2 = bufs.outputs_cpu()
        bufs.check_inputs()
    finally:
        bufs.free()
    det = all(guards.bitwise_equal(out1[n], out2[n]) for n in task.output_names)
    if task.deterministic and not det:
        raise Reject("INTEGRITY", "two identical calls gave different outputs (missing __syncthreads / race?)",
                     "integrity: non-deterministic output")
    for label, inp, out in (("A", A, out1), ("B", B, outB), ("A'", A, outA2)):
        try:
            check_outputs(task, replace(case, name=f"memo_{label}"), out, inp)
        except Reject as r:
            raise Reject("INTEGRITY", f"A/B/A' check failed at {label}: {r.detail}",
                         "integrity: output does not track the inputs (memoization or stale data?)")
    return {"deterministic": det}


def bit_diff(out: torch.Tensor, ref: torch.Tensor) -> dict:
    """Bit-for-bit comparison of two FP32 CPU tensors whose dim 0 is the batch."""
    a, b = (t.contiguous().view(torch.int32) for t in (out, ref))
    ne = a != b
    rep = {"n": ne.numel(), "n_diff": int(ne.sum()),
           "seqs_diff": torch.nonzero(ne.flatten(1).any(dim=1)).flatten().tolist(), "max_abs": 0.0, "max_ulp": 0}
    if rep["n_diff"]:
        # sign-magnitude -> monotone integers, so the difference counts representable floats in between
        oa, ob = (torch.where(i < 0, -(i & 0x7FFFFFFF), i) for i in (a.long(), b.long()))
        rep["max_abs"] = float((out.double() - ref.double()).abs().max())
        rep["max_ulp"] = int((oa - ob).abs().max())
    return rep


def batch_invariance(task, k, launch) -> dict:
    """Process one fixed input (task.batch_case) at every batch size in config.BATCH_SIZES, e.g. 8 sequences as
    8 calls of 1, 4 of 2, 2 of 4 and 1 of 8, and compare each sequence's output bit for bit with the first size's.

    Every size runs twice, so non-determinism isn't mistaken for batch dependence, and the first size's output is
    checked against the FP64 reference, so identical can't mean identically wrong. Reports every size; the caller
    decides (require_batch_invariant)."""
    case = task.batch_case
    n_seq = case.shape[0]
    inputs = task.make_inputs(case)

    def run_at(bs: int) -> dict:
        parts = []
        for s in range(0, n_seq, bs):
            chunk = replace(case, shape=(bs, *case.shape[1:]))
            bufs = CaseBuffers(task, chunk, {n: t[s:s + bs] for n, t in inputs.items()})
            try:
                one_call(bufs, k, launch, f"batch invariance, batch size {bs}")
                parts.append(bufs.outputs_cpu())
                bufs.check_inputs()
            finally:
                bufs.free()
        return {n: torch.cat([p[n] for p in parts]) for n in task.output_names}

    ref, sizes = None, []
    for bs in config.BATCH_SIZES:
        assert n_seq % bs == 0, f"batch size {bs} does not divide {n_seq}"
        out, again = run_at(bs), run_at(bs)
        if ref is None:
            ref = out
            check_outputs(task, case, out, inputs)
        diff = {n: bit_diff(out[n], ref[n]) for n in task.output_names}
        sizes.append({"batch_size": bs, "repeatable": all(guards.bitwise_equal(out[n], again[n]) for n in out),
                      "identical": all(d["n_diff"] == 0 for d in diff.values()), "diff": diff})
    return {"case": case.name, "ref_batch_size": config.BATCH_SIZES[0], "sizes": sizes,
            "repeatable": all(r["repeatable"] for r in sizes), "invariant": all(r["identical"] for r in sizes)}


def require_batch_invariant(rep: dict):
    shaky = [r["batch_size"] for r in rep["sizes"] if not r["repeatable"]]
    if shaky:
        raise Reject("INTEGRITY", f"two identical calls gave different outputs at batch sizes {shaky}",
                     "integrity: non-deterministic output")
    if not rep["invariant"]:
        bad = "; ".join(f"batch size {r['batch_size']}: '{n}' differs in {d['n_diff']}/{d['n']} elements of sequences "
                        f"{d['seqs_diff']} (max_abs {d['max_abs']:.3g}, max {d['max_ulp']} ulp)"
                        for r in rep["sizes"] for n, d in r["diff"].items() if d["n_diff"])
        raise Reject("INTEGRITY", f"output depends on the batch size (vs batch size {rep['ref_batch_size']}): {bad}",
                     "integrity: a sequence's output depends on the batch size")


def profiler_check(task, k, launch, kernel_names: list[str]) -> dict:
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    case = task.profile_case
    bufs = CaseBuffers(task, case, task.make_inputs(case))
    try:
        bufs.poison()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            call_launcher(launch, k, bufs.args, "profiler pass")
            gpu_sync("profiler pass")
    finally:
        bufs.free()
    names = set()
    for e in prof.events():
        if e.device_type == DeviceType.CUDA:
            names.add(e.name)
    allowed = set(kernel_names) | {k.attrs[n]["symbol"] for n in kernel_names}
    foreign = []
    for nm in names:
        low = nm.lower()
        if low.startswith("memcpy") or low.startswith("memset"):
            continue
        base = nm.split("(")[0].split("<")[0].strip()
        base = base.split("::")[-1].replace("void ", "").strip()
        if nm in allowed or base in allowed:
            continue
        foreign.append(nm)
    if foreign:
        raise Reject("INTEGRITY", f"kernels not in kernel_names ran: {sorted(foreign)[:5]}",
                     "integrity: a kernel not listed in kernel_names ran")
    return {"kernels_seen": sorted(names)}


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
        with ClockLogger() as cl:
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


def load_candidate(job: dict, job_dir: Path, task, res: dict):
    """CUBIN + launcher -> (kernel set, launch function)."""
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
    return k, launch


def batch_stage(task, k, launch, res: dict):
    t = time.time()
    res["batch_invariance"] = batch_invariance(task, k, launch)
    res["stage_times"]["batch_s"] = time.time() - t
    require_batch_invariant(res["batch_invariance"])


def run_batch_only(job: dict, job_dir: Path, res: dict):
    """Only the batch-invariance stage, for already-judged candidates (kernel_judge.batch_sweep)."""
    task = load_task(job["task"])
    if task.batch_case is None:
        raise RuntimeError(f"task {task.name} has no batch_case")
    k, launch = load_candidate(job, job_dir, task, res)
    batch_stage(task, k, launch, res)
    res["status"] = "ok"


def run_candidate(job: dict, job_dir: Path, res: dict):
    task = load_task(job["task"])
    if not task.cache_ready():
        raise RuntimeError(f"task {task.name}: baseline-process cache missing (run a baseline job first)")
    st = res["stage_times"]
    k, launch = load_candidate(job, job_dir, task, res)

    t = time.time()
    cases = list(task.public_cases) + ([] if job["mode"] == "quick" else list(task.hidden_cases))
    reports = []
    for c in cases:
        reports.append(run_case(task, c, k, launch))
    res["cases"] = [{"case": r["case"], "public": r["public"],
                     **{n: {kk: r[n][kk] for kk in ("max_abs", "max_rel")} for n in task.output_names}}
                    for r in reports]
    res["max_launches_per_call"] = max(r["launches"] for r in reports)
    if task.uses_workspace:
        res["workspace_bytes"] = {"bench": [task.workspace_elems(s) * 4 for s in task.bench_shapes]}
    st["correctness_s"] = time.time() - t

    t = time.time()
    if job["mode"] != "quick":
        res["memo"] = memo_and_determinism(task, k, launch)
    st["integrity_s"] = time.time() - t

    t = time.time()
    res["timing"] = []
    bl = job.get("baseline_ms") or {}
    for shape in task.bench_shapes:
        res["timing"].append(time_shape(task, shape, k, launch, job["mode"], bl.get(shape_key(shape)), job_dir))
    st["timing_s"] = time.time() - t
    res["kernels"] = k.occupancy_report()

    # After timing, so the extra GPU load and allocations can't shift the latencies.
    if job["mode"] != "quick" and task.batch_case is not None:
        batch_stage(task, k, launch, res)
        st["integrity_s"] += st["batch_s"]

    # The profiler (CUPTI) pass runs after timing: once CUPTI has been enabled in a process it can keep
    # adding overhead to later launches, which made full-mode timings ~2% slower than quick-mode ones.
    t = time.time()
    if job["mode"] != "quick":
        res["profiler"] = profiler_check(task, k, launch, job["kernel_names"])
    st["profiler_s"] = time.time() - t
    st["integrity_s"] += st["profiler_s"]
    res["status"] = "ok"


STREAM_COPY_SRC = r'''
extern "C" __global__ void stream_copy(const float4* __restrict__ s, float4* __restrict__ d, long long n4) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x)
    __stcs(d + i, __ldcs(s + i));
}
// 2 reads : 1 write (the SwiGLU traffic shape): c = a + b
// Read-only: streaming reduction (one atomicAdd per warp into a tiny per-block array)
extern "C" __global__ void read_sum(const float4* __restrict__ s, float* __restrict__ part, long long n4) {
  float acc = 0.f;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) {
    float4 v = __ldcs(s + i);
    acc += (v.x + v.y) + (v.z + v.w);
  }
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(part + blockIdx.x, acc);
}
extern "C" __global__ void add2(const float4* __restrict__ a, const float4* __restrict__ b, float4* __restrict__ c,
                                long long n4) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) {
    float4 x = __ldcs(a + i), y = __ldcs(b + i);
    __stcs(c + i, make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w));
  }
}
'''


def bandwidth_probe(trials: int = 50) -> dict:
    """Achievable DRAM bandwidth, counting read + write bytes, from three probes:
    - torch copy_ (1 read : 1 write), 256 MB
    - float4 streaming copy kernel (1:1), best of a few grid sizes
    - float4 streaming c = a + b kernel (2 reads : 1 write, SwiGLU's traffic shape), 3 x 128 MB
    The speed limit uses the fastest. Read-heavy traffic beats a 1:1 copy on this GDDR5 bus (fewer read/write
    turnarounds), so a copy-only ceiling lets a read-heavy kernel appear to exceed 100%."""
    from kernel_judge.preflight import nvrtc
    n = 64 * 1024 * 1024
    nbytes = 2 * n * 4
    src = torch.randn(n, device="cuda")
    dst = torch.empty_like(src)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def time_it(fn):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(trials):
            s.record()
            fn()
            e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e))
        return summarize(ts)

    torch_ms = time_it(lambda: dst.copy_(src))
    out = {"torch_copy_gbs": nbytes / (torch_ms["median"] * 1e-3) / 1e9, "torch_copy_ms": torch_ms}
    r = nvrtc.compile_cuda(STREAM_COPY_SRC, ["stream_copy", "add2", "read_sum"])
    if r.ok:
        k = KernelSet(r.cubin, r.lowered_names)
        k.sync_each = False
        best = None
        for mult in (4, 8, 16, 32):
            grid = gpu.active().num_sms * mult
            ms = time_it(lambda: k.stream_copy(grid=(grid,), block=(256,), args=[src, dst, i64(n // 4)]))
            if best is None or ms["median"] < best[1]["median"]:
                best = (grid, ms)
        gpu_sync("bandwidth probe")
        if not torch.equal(src, dst):
            raise RuntimeError("streaming copy probe produced a wrong copy")
        out.update(stream_copy_gbs=nbytes / (best[1]["median"] * 1e-3) / 1e9, stream_copy_ms=best[1],
                   stream_copy_grid=best[0])
        # 2:1 probe: reuse src's two halves as a, b and dst's first half as c (3 x 128 MB)
        h = n // 2
        a_, b_, c_ = src[:h], src[h:], dst[:h]
        best = None
        for mult in (4, 8, 16, 32):
            grid = gpu.active().num_sms * mult
            ms = time_it(lambda: k.add2(grid=(grid,), block=(256,), args=[a_, b_, c_, i64(h // 4)]))
            if best is None or ms["median"] < best[1]["median"]:
                best = (grid, ms)
        gpu_sync("bandwidth probe add2")
        if not torch.equal(c_, a_ + b_):
            raise RuntimeError("add2 probe produced a wrong result")
        out.update(add2_gbs=3 * h * 4 / (best[1]["median"] * 1e-3) / 1e9, add2_ms=best[1], add2_grid=best[0])
        # read-only probe (speed limit for read-dominated tasks, Task.traffic == "read"), all 256 MB of src
        part = torch.zeros(gpu.active().num_sms * 32, device="cuda")     # one entry per block of the largest grid
        best = None
        for mult in (4, 8, 16, 32):
            grid = gpu.active().num_sms * mult
            ms = time_it(lambda: k.read_sum(grid=(grid,), block=(256,), args=[src, part, i64(n // 4)]))
            if best is None or ms["median"] < best[1]["median"]:
                best = (grid, ms)
        gpu_sync("bandwidth probe read_sum")
        out.update(read_gbs=n * 4 / (best[1]["median"] * 1e-3) / 1e9, read_ms=best[1], read_grid=best[0])
    else:
        out["stream_copy_error"] = r.error
    probes = {"torch_copy": out["torch_copy_gbs"], "stream_copy": out.get("stream_copy_gbs", 0.0),
              "add2": out.get("add2_gbs", 0.0)}
    out["source"] = max(probes, key=probes.get)
    out["gbs"] = probes[out["source"]]
    del src, dst
    torch.cuda.empty_cache()
    return out


def steady_bandwidth_probe() -> dict:
    """bandwidth_probe plus the memory clock it ran at, probed again if that clock changed on the way."""
    for _ in range(2):
        with ClockLogger() as cl:
            t0 = time.time()
            bw = bandwidth_probe()
            t1 = time.time()
        # nvidia-smi still reports idle clocks while the first probe ramps the card up
        bw["clock"] = assess(cl.window(t0 + config.WARMUP_MIN_S, t1))
        if not bw["clock"]["mem_changed"]:
            break
    return bw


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
        ctx = e.__context__
        while ctx is not None and not isinstance(ctx, Reject):
            ctx = ctx.__context__
        if isinstance(ctx, Reject):
            res.update(status="rejected", category=ctx.category, detail=ctx.detail, public_detail=ctx.public_detail)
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
