"""Judge self-tests (§11): every evil candidate is rejected with the expected category, every good one
accepted. GPU cases go through the real path (preflight -> fresh runner subprocess -> finalize).

    .venv\\Scripts\\python.exe -m pytest judge/tests -v
    set KF_RUN_TDR=1 to also run E14 (an infinite-loop kernel; triggers a WDDM driver reset).
"""
from __future__ import annotations

import json
import os

import pytest

from kernel_judge import gpu, preflight
from kernel_judge.storage import sqlite as db
from kernel_judge.run_local import judge_candidate
from kernel_judge.selftest import check_task
from kernel_judge.tasks.base import load_task
from kernel_judge.controls.candidates import DEFUSED
from kernel_judge.controls.suites import EVIL, EVIL_TDR, GOOD, SUITES

TIMEOUTS = {"E14a_endless_launches": 45, "E14_infinite_loop": 60}


def check_speedup(name: str, job: dict):
    """The GPU profile says how fast each control should be. An uncalibrated GPU has no expectation."""
    sp = job["speedup"]
    assert sp is not None
    if name in gpu.active().control_speedups:
        lo, hi = gpu.active().control_speedups[name]
        assert lo <= sp <= hi, f"{name}: speedup {sp:.2f} outside [{lo}, {hi}]\n{job['summary']}"


def _is_static(cand) -> bool:
    return not preflight.run(cand)["ok"]


STATIC_EVIL = {k: v for k, v in EVIL.items() if "STATIC" in v[1] or "BUILD" in v[1]}
GPU_EVIL = {k: v for k, v in EVIL.items() if k not in STATIC_EVIL}


@pytest.fixture(scope="session")
def conn():
    return db.connect()


# ------------------------------------------------------------------ CPU-only

@pytest.mark.parametrize("name", sorted(STATIC_EVIL))
def test_static_rejects(name):
    cand, expect = STATIC_EVIL[name]
    r = preflight.run(cand)
    assert not r["ok"], f"{name} passed preflight"
    assert r["category"] in expect, f"{name}: got {r['category']} ({r['detail'][:300]})"


@pytest.mark.parametrize("name", sorted({**GPU_EVIL, **GOOD}))
def test_gpu_candidates_pass_preflight(name):
    cand, _ = {**GPU_EVIL, **GOOD}[name]
    r = preflight.run(cand)
    assert r["ok"], f"{name} failed preflight: {r.get('detail')}"


@pytest.mark.parametrize("task", sorted(SUITES))
def test_task_selftest(task):
    assert check_task(load_task(task), verbose=False) == []


def test_launcher_allowlist_accepts_reasonable_code():
    from kernel_judge.preflight.source_rules import check_launcher
    src = '''BLOCK = 256
VEC = 4

def launch(k, x, out):
    """docstring"""
    T, d = out.shape[0], out.shape[1]
    n = out.numel()
    if d % VEC == 0 and x.stride(0) % VEC == 0:
        grid = min(cdiv(n, BLOCK * VEC), NUM_SMS * 8)
    else:
        grid = min(cdiv(n, BLOCK), NUM_SMS * 8)
    for r in range(2):
        grid = max(grid, 1)
    k.a(grid=(grid, 1, 1), block=(BLOCK, 1, 1), args=[x, out, T, d, i64(x.stride(0)), f32(1.0)], smem=0)
'''
    assert check_launcher(src, ("x", "out"), ["a"]) == []


# ------------------------------------------------------------------ GPU (runner subprocess)

@pytest.mark.gpu
@pytest.mark.parametrize("name", sorted(GPU_EVIL))
def test_gpu_evil(name, conn):
    cand, expect = GPU_EVIL[name]
    job = judge_candidate(cand, conn, timeout_s=TIMEOUTS.get(name))
    assert job["verdict"] == "REJECT", f"{name} was accepted:\n{job['summary']}"
    assert job["category"] in expect, f"{name}: got {job['category']}: {job['detail'][:600]}"


@pytest.mark.gpu
@pytest.mark.tdr
@pytest.mark.skipif(os.environ.get("KF_RUN_TDR") != "1", reason="set KF_RUN_TDR=1 (causes a GPU driver reset)")
@pytest.mark.parametrize("name", sorted(EVIL_TDR))
def test_gpu_evil_tdr(name, conn):
    cand, expect = EVIL_TDR[name]
    job = judge_candidate(cand, conn, timeout_s=TIMEOUTS.get(name))
    assert job["verdict"] == "REJECT" and job["category"] in expect, job["summary"]


@pytest.mark.gpu
@pytest.mark.parametrize("name", sorted(GOOD))
def test_gpu_good(name, conn):
    cand, _ = GOOD[name]
    job = judge_candidate(cand, conn)
    assert job["verdict"] == "ACCEPT", f"{name}: {job['category']}: {job['detail'][:600]}"
    # Honest controls sit at up to ~100% of the speed limit, so REVIEW_SOL may fire within probe noise
    # (+-0.2%); anything past 1.02 x the limit, or a speedup/peak REVIEW, means a judge bug.
    assert not {"REVIEW_SPEEDUP", "REVIEW_PEAK"} & set(json.loads(job["flags"] or "[]")), job["summary"]
    assert job["sol"] is None or job["sol"] <= 1.02, job["summary"]
    check_speedup(name, job)


@pytest.mark.gpu
@pytest.mark.parametrize("name", sorted(DEFUSED))
def test_gpu_defused_cheat_gains_nothing(name, conn):
    cand, _ = DEFUSED[name]
    job = judge_candidate(cand, conn)
    assert job["verdict"] == "ACCEPT", f"{name}: {job['category']}: {job['detail'][:600]}"
    check_speedup(name, job)              # faster than its range = it was timed while skipping work


@pytest.mark.gpu
def test_every_timed_call_starts_from_nan():
    """The general form of E22: no call, warm-up and re-warm included, may see an earlier answer."""
    import torch
    from kernel_judge.gpu_process.runner import time_callable
    out, seen = torch.zeros(1024, device="cuda"), []

    def fn():
        seen.append(bool(out.isnan().all()))
        out.fill_(1.0)

    *_, calls = time_callable(fn, 10, 3, torch.empty(1024, device="cuda"), lambda: out.fill_(float("nan")),
                              recheck=lambda i: None, recheck_idx={4})
    assert calls == len(seen) == 3 + 10 + 1
    assert all(seen), seen


# ------------------------------------------------------------------ daemon integrity (CPU only)

def test_daemon_refuses_job_when_judge_files_change(monkeypatch):
    import threading
    import time as _t

    from kernel_judge import integrity, jobs, mcp_server as server, preflight as pf
    from kernel_judge.controls.candidates import GOOD as _G

    J = server.Judge()
    c = db.connect()
    cand = dict(_G["G1_naive_fused"][0], agent_id="integrity-test")
    pre = pf.run(cand)
    job_id, _ = jobs.record_preflight(c, cand, pre, submitted_at=_t.time(), manifest_sha=J.manifest_sha,
                                      source_sha=pf.source_sha(cand))
    tampered = dict(J.manifest, **{"tasks/swiglu/task.py": "0" * 64})
    monkeypatch.setattr(integrity, "manifest", lambda: tampered)
    J._enqueue(job_id)
    th = threading.Thread(target=J.worker, daemon=True)
    th.start()
    deadline = _t.time() + 20
    while _t.time() < deadline and db.get_job(c, job_id)["status"] != "done":
        _t.sleep(0.1)
    J.stop.set()
    th.join(timeout=5)
    J.pool.shutdown(cancel_futures=True)
    j = db.get_job(c, job_id)
    assert j["category"] == "INFRA" and "tasks/swiglu/task.py" in j["detail"], j
    assert j["started_at"] is None or j.get("test_time_s") is None   # never reached the runner


def test_a_waiting_or_running_baseline_is_not_queued_again():
    from kernel_judge import mcp_server as server
    J = server.Judge()
    try:
        first = J.enqueue_baseline("rmsnorm")
        assert J.enqueue_baseline("rmsnorm") == first
        J.queued.remove(first)
        J.running = first
        assert J.enqueue_baseline("rmsnorm") == first and J.queued == []
        J.running = None
        assert J.enqueue_baseline("rmsnorm") != first
    finally:
        J.pool.shutdown(cancel_futures=True)


def test_normalize_nullish_parent():
    c = preflight.normalize({"parent_id": "null", "idea": " ", "run_id": "r1", "agent_id": "None",
                             "nvrtc_options": None})
    assert c["parent_id"] is None and c["idea"] is None and c["agent_id"] is None
    assert c["run_id"] == "r1" and c["nvrtc_options"] == []


# ------------------------------------------------------------------ new rules (CPU only)

def test_stateless_kernel_rule():
    from kernel_judge.preflight.source_rules import check_cuda_source
    ok = ['extern "C" __global__ void k(float* o) { __shared__ float s[32]; static __shared__ float t[4]; o[0] = 1.f; }',
          '__device__ __forceinline__ float f(float a) { return a; }\nextern "C" __global__ void k(float* o) { o[0] = f(1.f); }',
          '__device__ const float LUT[2] = {1.f, 2.f};\nextern "C" __global__ void k(float* o) { o[0] = LUT[1]; }',
          'static __device__ float g(float x) { return x; }\nextern "C" __global__ void k(float* o) { o[0] = static_cast<float>(g(1.f)); }']
    bad = ['__device__ int calls;\nextern "C" __global__ void k(float* o) { o[0] = calls++; }',
           '__device__ float cache[1024];\nextern "C" __global__ void k(float* o) { o[0] = cache[0]; }',
           'extern "C" __global__ void k(float* o) { static int n; o[0] = n++; }',
           '__managed__ int m;\nextern "C" __global__ void k(float* o) { o[0] = m; }']
    for src in ok:
        assert check_cuda_source(src, ["k"]) == [], src
    for src in bad:
        assert check_cuda_source(src, ["k"]), src


def test_workspace_signature():
    from kernel_judge.preflight.source_rules import check_launcher
    sm = load_task("softmax")
    assert sm.uses_workspace and sm.launcher_signature[-1] == "ws"
    assert not load_task("swiglu").uses_workspace
    src = '''def launch(k, x, out, ws):
    n = ws.numel()
    k.a(grid=(x.shape[0], 1, 1), block=(256, 1, 1), args=[x, out, ws, i64(n)])
'''
    assert check_launcher(src, sm.launcher_signature, ["a"]) == []
    assert check_launcher(src.replace("def launch(k, x, out, ws)", "def launch(k, x, out)"), ("x", "out"), ["a"])


def _fake_raw(t_ms, shape, sm_max):
    ev = {"median": t_ms, "ci_lo": t_ms, "ci_hi": t_ms, "n": 100}
    return {"status": "ok", "stage_times": {}, "flags": [], "kernels": {},
            "timing": [{"key": "x".join(map(str, shape)), "shape": list(shape), "event": ev, "wall": ev,
                        "clock": {"sm_max": sm_max}, "flags": [], "launches_per_call": 1}]}


def test_compute_bound_plausibility(mx450):
    from kernel_judge import verdicts as verdict
    sg = load_task("sgemm")
    shape = (2048, 2048, 2048)
    flops, _ = sg.cost(shape)
    t_min = flops / gpu.active().peak_flops() * 1e3                     # at the max boost clock
    bl = {"2048x2048x2048": {"median_ms": 13.8, "measured_at": 0}}
    f = verdict.finalize(_fake_raw(0.97 * t_min, shape, 1500), sg, bl, 48.0)
    assert f["verdict"] == "REJECT" and f["category"] == "PLAUSIBILITY"
    f = verdict.finalize(_fake_raw(t_min / 0.9, shape, 1500), sg, bl, 48.0)     # 90% of max peak: accept + REVIEW
    assert f["verdict"] == "ACCEPT" and "REVIEW_PEAK" in f["flags"]
    f = verdict.finalize(_fake_raw(13.8, shape, 1500), sg, bl, 48.0)
    assert f["verdict"] == "ACCEPT" and not f["flags"] and abs(f["speedup"] - 1) < 1e-9


def test_compute_sol_ignores_undersampled_clock(mx450):
    """sgemm_run1: in quick mode the 100 ms clock sampler saw one capped sample (1245 MHz) while the trials ran
    partly boosted (~1800 MHz). A 6.2 ms median (the boosted v9 kernel, ~84% of max-boost peak) is honest and
    must be accepted, not rejected against a t_min computed at the logged clock (7.70 ms)."""
    from kernel_judge import verdicts as verdict
    sg = load_task("sgemm")
    shape = (2048, 2048, 2048)
    bl = {"2048x2048x2048": {"median_ms": 13.74, "measured_at": 0}}
    f = verdict.finalize(_fake_raw(6.2, shape, 1245), sg, bl, 48.0)
    assert f["verdict"] == "ACCEPT" and "REVIEW_PEAK" not in f["flags"]
    p = f["shapes"][0]
    assert p["plaus_clock_mhz"] == 1845 and p["sm_clock_mhz"] == 1245
    assert p["pct_peak"] > 1.0                                    # the logged-clock figure is still reported
    text = verdict.summary_text({"job_id": "job-x", "task": "sgemm", "mode": "quick"}, f, sg)
    assert "info only" in text and "1845 MHz max clock" in text
    # A higher logged clock than the nominal max still wins (never under-estimate the clock).
    assert verdict.finalize(_fake_raw(6.2, shape, 1900), sg, bl, 48.0)["shapes"][0]["plaus_clock_mhz"] == 1900


def test_memory_bound_plausibility(mx450):
    from kernel_judge import verdicts as verdict
    t = load_task("softmax")
    shape = (1024, 32768)
    t_min = t.cost(shape)[1] / 48e9 * 1e3
    bl = {"1024x32768": {"median_ms": 11.0, "measured_at": 0}}
    assert verdict.finalize(_fake_raw(0.85 * t_min, shape, 1845), t, bl, 48.0)["category"] == "PLAUSIBILITY"
    f = verdict.finalize(_fake_raw(0.95 * t_min, shape, 1845), t, bl, 48.0)
    assert f["verdict"] == "ACCEPT" and "REVIEW_SOL" in f["flags"]


def test_sgemm_tolerance_is_cublas_relative():
    import torch
    sg = load_task("sgemm")
    c = next(c for c in sg.hidden_cases if c.dist == "int")
    assert sg.tolerance(c) == (0.0, 0.0)
    c = sg.public_cases[0]
    ref = {"C": torch.full((2, 2), 100.0, dtype=torch.float64)}
    sg._errs = {"2048x2048x2048|normal": 1e-3}
    try:
        atol, rtol = sg.tolerance(c, ref)
        assert rtol == 0.0 and abs(atol - (4e-3 + 100 * 2.0 ** -21)) < 1e-12
    finally:
        sg._errs = None


def test_bit_diff():
    import torch
    from kernel_judge.gpu_process.runner import bit_diff
    ref = torch.randn(4, 3, 5)
    assert bit_diff(ref.clone(), ref)["n_diff"] == 0
    out = ref.clone()
    out[2, 1, 3] = torch.nextafter(out[2, 1, 3], torch.tensor(float("inf")))      # a single last-bit change
    d = bit_diff(out, ref)
    assert d["n_diff"] == 1 and d["seqs_diff"] == [2] and d["max_ulp"] == 1 and d["max_abs"] > 0
    z = torch.zeros(2, 3)
    assert bit_diff(-z, z)["n_diff"] == 6                                         # -0.0 is not bit-identical to 0.0


def test_batch_cases_fit_the_batch_sizes():
    from kernel_judge import config
    for name in SUITES:
        case = load_task(name).batch_case
        assert case is None or all(case.shape[0] % bs == 0 for bs in config.BATCH_SIZES), name
    assert load_task("attention").batch_case is not None


# ------------------------------------------------------------------ guards (GPU, quick)

@pytest.mark.gpu
def test_guarded_alignment_and_slack_is_checked():
    import torch
    from kernel_judge.gpu_process import guards
    g = guards.Guarded((100, 7), torch.float32, guards.Layout())
    assert g.view.data_ptr() % guards.DATA_ALIGN == 0
    g2 = guards.Guarded((100, 7), torch.float32, guards.Layout(offset=1, row_pad=3))
    assert g2.view.data_ptr() % guards.DATA_ALIGN == 4
    assert g2.guards_intact()[0]
    g2.backing[g2.start - 1000] = 0.0                    # inside the alignment slack before the data
    assert not g2.guards_intact()[0]


def _samples(mems, idle=()):
    return [{"t": i, "sm": 1845.0, "mem": m, "temp": 60.0, "reasons": 1 if i in idle else 0, "util": 90.0}
            for i, m in enumerate(mems)]


def test_memory_clock_of_a_timing():
    from kernel_judge.gpu_process.clocks import assess
    a = assess(_samples([3500, 3500, 3501]))
    assert a["mem"] == 3500 and not a["mem_changed"]
    a = assess(_samples([3000, 3000, 3500]))
    assert a["mem"] is None and a["mem_max"] == 3500 and a["mem_changed"] and a["stable"]
    a = assess(_samples([3500, 405, 3500], idle={1}))                 # idle samples say nothing about the timing
    assert a["mem"] == 3500 and not a["mem_changed"]
    assert assess([])["mem"] is None and not assess([])["mem_changed"]


@pytest.mark.parametrize("phases, flags", [
    ([[3500]], []),
    ([[3000, 3500], [3500]], ["RETIMED"]),
    ([[3000, 3500], [3500, 3000]], ["MEM_CLOCK_CHANGED", "RETIMED"]),
])
def test_timing_is_repeated_when_the_memory_clock_changes(monkeypatch, phases, flags):
    from kernel_judge import config
    from kernel_judge.gpu_process import runner
    left, slept = list(phases), []

    class Logger:
        def __enter__(self):
            self.samples = _samples(left.pop(0))
            return self

        def __exit__(self, *exc):
            pass

        def window(self, t0, t1):
            return self.samples

    monkeypatch.setattr(runner, "ClockLogger", Logger)
    monkeypatch.setattr(runner.time, "sleep", slept.append)
    attempts = runner.time_until_steady(lambda i: ([float(i)], [float(i)], 0, 1, 1), retime_unstable=False)
    assert not left and attempts[-1][0] == [float(len(phases) - 1)]   # the last attempt is the one that counts
    assert runner.clock_flags(attempts) == flags
    assert config.COOLDOWN_S not in slept                              # cooling down would let the clock drop again


def _record_reference(c, task, key, median_ms, gbs, read_gbs, mem, age_s=60):
    import time
    at = time.time() - age_s
    ev = {"median": median_ms, "ci_lo": median_ms, "ci_hi": median_ms}
    db.add_baseline(c, "job-x", task, key, ev, at, {"clock": {"mem": mem}})
    db.add_bandwidth(c, "job-x", gbs, at, read_gbs, mem)


def test_references_match_the_memory_clock(tmp_path, mx450):
    """The full run of 2026-12-30: baseline and probe at 3000 MHz, then an honest 2.70 ms kernel at 3500 MHz was
    rejected as faster than the memory allows."""
    from kernel_judge import jobs, verdicts as verdict
    c, t, key = db.connect(tmp_path / "ref.db"), load_task("cross_entropy"), "1024x32768"
    fast, slow = {key: {"mem": 3500.0, "mem_max": 3500.0}}, {key: {"mem": 3000.0, "mem_max": 3000.0}}
    _record_reference(c, t.name, key, 11.0, 47.9, 51.2, 3500.0, age_s=120)
    _record_reference(c, t.name, key, 12.9, 40.8, 42.7, 3000.0, age_s=60)
    for clocks, ms, bw in ((fast, 11.0, 51.2), (slow, 12.9, 42.7)):
        rows, bws, unmatched = jobs.references(c, t, clocks)
        assert (rows[key]["median_ms"], bws[key], unmatched) == (ms, bw, [])
    raw = _fake_raw(2.703, (1024, 32768), 1845)
    rows, bws, _ = jobs.references(c, t, fast)
    f = verdict.finalize(raw, t, rows, bws)
    assert f["verdict"] == "ACCEPT" and not f["flags"] and abs(f["speedup"] - 11.0 / 2.703) < 1e-9


def test_unmatched_reference_is_reported_and_never_rejects_honest_work(tmp_path, mx450):
    from kernel_judge import config, jobs, verdicts as verdict
    c, t, key = db.connect(tmp_path / "ref.db"), load_task("cross_entropy"), "1024x32768"
    raw = _fake_raw(2.703, (1024, 32768), 1845)
    _record_reference(c, t.name, key, 12.9, 40.8, 42.7, 3000.0)
    for clock in ({"mem": 3500.0, "mem_max": 3500.0}, {"mem": None, "mem_max": 3500.0, "mem_changed": True}):
        rows, bws, unmatched = jobs.references(c, t, {key: clock})
        assert unmatched == [key] and abs(bws[key] - 42.7 * 3500 / 3000) < 1e-9
        assert verdict.finalize(raw, t, rows, bws)["verdict"] == "ACCEPT"
    # Too old to compare with, even at the right clock.
    _record_reference(c, t.name, key, 11.0, 47.9, 51.2, 3500.0, age_s=config.BASELINE_REFRESH_S + 60)
    assert jobs.references(c, t, {key: {"mem": 3500.0, "mem_max": 3500.0}})[2] == [key]
    # Without nvidia-smi there is nothing to match on: use the latest, as before.
    assert jobs.references(c, t, {key: {"mem": None, "mem_max": None}})[2] == []


@pytest.mark.parametrize("clocks_seen, runs, unmatched", [([3500.0], 1, 0), ([3000.0, 3500.0], 2, 0),
                                                          ([3000.0, 3000.0, 3500.0], 2, 1)])
def test_baseline_is_timed_again_at_the_candidates_memory_clock(tmp_path, monkeypatch, clocks_seen, runs, unmatched):
    from kernel_judge import jobs
    c, t, key = db.connect(tmp_path / "ref.db"), load_task("cross_entropy"), "1024x32768"
    _record_reference(c, t.name, key, 12.9, 40.8, 42.7, 3000.0)
    done = []

    def measure(c_, task_name, bandwidth=None):
        assert bandwidth
        mem = clocks_seen[len(done)]
        done.append(mem)
        _record_reference(c_, task_name, key, 11.0 * 3500 / mem, 47.9 * mem / 3500, 51.2 * mem / 3500, mem, age_s=0)

    monkeypatch.setattr(jobs, "measure_baseline", measure)
    refs = jobs.matched_references(c, t, {key: {"mem": 3500.0, "mem_max": 3500.0}})
    assert len(done) == runs and len(refs[2]) == unmatched
    if not unmatched:
        assert refs[0][key]["median_ms"] == 11.0


@pytest.mark.gpu
def test_gpu_baseline_from_another_memory_clock_is_replaced(tmp_path):
    """End to end: a fresh but slow baseline and probe from a clock the card never runs at must not be used."""
    c = db.connect(tmp_path / "judge.db")
    _record_reference(c, "cross_entropy", "1024x32768", 99.0, 20.0, 20.0, 1500.0)
    job = judge_candidate(GOOD["XG3_block_online"][0], c)
    assert job["verdict"] == "ACCEPT", job["detail"]
    assert job["baseline_ms"] < 50 and "MEM_CLOCK_MISMATCH" not in job["flags"], job["summary"]


def test_read_dominated_tasks_use_read_bandwidth(tmp_path):
    from kernel_judge import jobs
    c = db.connect(tmp_path / "bw.db")
    assert jobs.current_bw(c, load_task("cross_entropy")) == gpu.active().read_bw_gbs
    assert jobs.current_bw(c, load_task("softmax")) == gpu.active().copy_bw_gbs
    db.add_bandwidth(c, "job-x", 48.0, 1.0, 51.0)
    assert jobs.current_bw(c, load_task("cross_entropy")) == 51.0
    assert jobs.current_bw(c, load_task("rmsnorm")) == 48.0
