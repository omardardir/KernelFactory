"""Runs one job: starts the GPU process, picks what to compare with, decides the verdict and saves it."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from kernel_judge import config, gpu, integrity, platforms, settings, verdicts
from kernel_judge.interfaces import Store
from kernel_judge.tasks.base import load_task

STDOUT_LIMIT = 64 * 1024
BANDWIDTH_REUSE_S = 5 * 60      # back-to-back baseline jobs (one per task) share one bandwidth probe


def write_candidate_artifacts(d: Path, cand: dict, pre: dict):
    (d / "candidate.json").write_text(json.dumps({k: v for k, v in cand.items()}, indent=1))
    (d / "source.cu").write_text(cand.get("cuda_source", ""), encoding="utf-8")
    (d / "launcher.py").write_text(cand.get("launcher", ""), encoding="utf-8")
    if pre.get("nvrtc_log"):
        (d / "nvrtc.log").write_text(pre["nvrtc_log"], encoding="utf-8")
    if pre.get("cubin"):
        (d / "candidate.cubin").write_bytes(pre["cubin"])


def spawn_runner(d: Path, spec: dict, timeout_s: float) -> dict:
    """Run gpu_process/runner.py on a job folder, in a fresh process that sees only the judge's GPU. Returns the raw
    verdict dict."""
    g, system = gpu.active(), platforms.current()
    spec = dict(spec, gpu=g.to_dict(), settings=settings.active().to_dict(), spawn_t0=time.time())
    (d / "job.json").write_text(json.dumps(spec, indent=1))
    raw_path = d / "verdict_raw.json"
    if raw_path.exists():
        raw_path.unlink()
    env = dict(os.environ, PYTHONPATH=str(config.ROOT), PYTHONDONTWRITEBYTECODE="1",
               KF_DATA_DIR=str(settings.data_dir()))
    if g.uuid:
        env["CUDA_VISIBLE_DEVICES"] = g.uuid
    out_path = d / "runner_stdout.txt"
    with open(out_path, "wb") as fo:
        p = subprocess.Popen([sys.executable, "-m", "kernel_judge.gpu_process.runner", str(d.resolve())],
                             cwd=str(config.ROOT), env=env, stdout=fo, stderr=subprocess.STDOUT,
                             **system.popen_options())
        try:
            rc = p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            system.kill_tree(p.pid)
            p.wait(timeout=30)
            rc = None
    try:
        if out_path.stat().st_size > STDOUT_LIMIT:
            with open(out_path, "r+b") as f:
                f.truncate(STDOUT_LIMIT)
    except OSError:
        pass
    if rc is None:
        return {"status": "rejected", "category": "TIMEOUT",
                "detail": f"runner exceeded {timeout_s:.0f} s and was killed",
                "public_detail": f"job exceeded the {timeout_s:.0f} s time limit", "stage_times": {}, "flags": []}
    if not raw_path.exists():
        tail = out_path.read_text(errors="replace")[-2000:] if out_path.exists() else ""
        return {"status": "rejected", "category": "INFRA", "detail": f"runner exited rc={rc} without a verdict\n{tail}",
                "public_detail": "judge infrastructure error (not counted against you)", "stage_times": {}, "flags": []}
    return json.loads(raw_path.read_text())


def baseline_rows(store: Store, task) -> dict[str, dict]:
    out = {}
    for shape in task.bench_shapes:
        key = "x".join(map(str, shape))
        r = store.latest_baseline(task.name, key)
        if r:
            out[key] = r
    return out


def current_bw(store: Store, task=None) -> float:
    """Speed-limit bandwidth for a task: the read-only probe for read-dominated tasks, else the best
    read+write probe."""
    return _probe_bw(store.latest_bandwidth(), task)


def _probe_bw(r: dict | None, task=None) -> float:
    if task is not None and getattr(task, "traffic", "rw") == "read":
        return (r["read_gbs"] if r and r.get("read_gbs") else gpu.active().read_bw_gbs)
    return r["gbs"] if r else gpu.active().copy_bw_gbs


def references(store: Store, task, clocks: dict[str, dict]) -> tuple[dict[str, dict], dict[str, float], list[str]]:
    """What to hold a candidate's timings against: baselines and speed-limit bandwidths measured recently at the
    memory clock each shape was timed at. clocks: shape_key -> clocks.assess() of that timing.

    Returns (baseline rows, bandwidths, shape keys with no match). An unmatched shape still gets the latest
    baseline, and a bandwidth scaled up to its memory clock, so the judge's own drift can't reject honest work."""
    since = time.time() - config.BASELINE_REFRESH_S
    rows, bws, unmatched = {}, {}, []
    for key, clock in clocks.items():
        mem = clock.get("mem")
        if mem or not clock.get("mem_max"):              # one memory clock, or no clock data at all
            b = store.latest_baseline(task.name, key, mem, since if mem else 0)
            p = store.latest_bandwidth(mem, since if mem else 0)
        else:                                            # it changed during the timing: nothing can match
            b = p = None
        if b is None or (p is None and task.bound == "memory"):
            unmatched.append(key)
        b = b or store.latest_baseline(task.name, key)
        if b:
            rows[key] = b
        if p:
            bws[key] = _probe_bw(p, task)
        else:
            p = store.latest_bandwidth()
            fallback = _probe_bw(None, task)
            if p and p["mem_mhz"] and clock.get("mem_max"):
                bws[key] = _probe_bw(p, task) * max(1.0, clock["mem_max"] / p["mem_mhz"])
            else:
                bws[key] = max(_probe_bw(p, task), fallback)
    return rows, bws, unmatched


def matched_references(store: Store, task, clocks: dict[str, dict]) -> tuple[dict[str, dict], dict[str, float], list[str]]:
    """references(), timing the baseline again (in its own process, as always) while it was measured at another
    memory clock than the candidate."""
    refs = references(store, task, clocks)
    for _ in range(config.BASELINE_REMEASURE_MAX):
        if not any(clocks[key].get("mem") for key in refs[2]):
            break
        measure_baseline(store, task.name, bandwidth=True)
        refs = references(store, task, clocks)
    return refs


def bandwidth_is_fresh(store: Store, max_age_s: float = BANDWIDTH_REUSE_S) -> bool:
    r = store.latest_bandwidth()
    return bool(r) and time.time() - r["measured_at"] < max_age_s


def baseline_is_fresh(store: Store, task_name: str, max_age_s: float = config.BASELINE_REFRESH_S) -> bool:
    task = load_task(task_name)
    if not task.cache_ready():
        return False
    rows = baseline_rows(store, task)
    if len(rows) < len(task.bench_shapes):
        return False
    return all(time.time() - r["measured_at"] < max_age_s for r in rows.values())


def measure_baseline(store: Store, task_name: str, bandwidth: bool | None = None) -> str:
    """Create a baseline job and run it right away, outside the daemon's queue. Returns the job id."""
    now = time.time()
    job_id = store.new_job({"kind": "baseline", "task": task_name, "mode": "baseline", "run_id": "baseline",
                            "agent_id": "judge", "submitted_at": now, "enqueued_at": now, "status": "queued",
                            "judge_manifest_sha": integrity.manifest_sha()})
    execute_baseline(store, job_id, task_name, bandwidth)
    return job_id


def execute_baseline(store: Store, job_id: str, task_name: str, bandwidth: bool | None = None) -> dict:
    """Run a baseline job (job row must exist). Stores baselines + bandwidth probe. bandwidth: probe it or not;
    None probes only if the last probe is old."""
    d = store.folder(job_id)
    started = time.time()
    store.update_job(job_id, status="running", started_at=started,
                     queue_wait_s=(started - (store.job(job_id).get("enqueued_at") or started)))
    task = load_task(task_name)
    raw = spawn_runner(d, {"job_id": job_id, "kind": "baseline", "task": task_name, "mode": "baseline",
                           "bandwidth": not bandwidth_is_fresh(store) if bandwidth is None else bandwidth},
                       config.JOB_TIMEOUT_S["baseline"])
    fin_t = time.time()
    if raw.get("status") == "ok":
        if raw.get("bandwidth"):
            store.add_bandwidth(job_id, raw["bandwidth"]["gbs"], fin_t, raw["bandwidth"].get("read_gbs"),
                                (raw["bandwidth"].get("clock") or {}).get("mem"))
        for b in raw["baselines"]:
            store.add_baseline(job_id, task_name, b["key"], b["event"], fin_t, b)
        bw_s = f"copy BW {raw['bandwidth']['gbs']:.1f} GB/s" if raw.get("bandwidth") else f"copy BW {current_bw(store):.1f} GB/s (reused)"

        def _one(b):
            s_ = (f"{b['key']} {task.baseline_label} {b['event']['median']:.3f} ms (CI {b['event']['ci_lo']:.3f}-"
                  f"{b['event']['ci_hi']:.3f})")
            if task.bound == "compute":
                clk = (b.get("clock") or {}).get("sm_max") or gpu.active().max_sm_clock_mhz
                flops, _ = task.cost(tuple(b["shape"]))
                tf = flops / (b['event']['median'] * 1e-3)
                s_ += (f" = {tf / 1e12:.3f} TFLOPS, {100 * tf / gpu.active().peak_flops():.1f}% "
                       f"of nominal peak ({100 * tf / gpu.active().peak_flops(clk):.1f}% at the {clk:.0f} MHz max "
                       f"logged clock); kernels {', '.join(b.get('kernels', [])[:3])}")
            if b.get("flags"):
                s_ += f" [{', '.join(b['flags'])}]"
            return s_ + ("" if b["ok"] else " [BASELINE OUTPUT WRONG]")

        summ = f"BASELINE {job_id} {task_name}: {bw_s}; " + "; ".join(_one(b) for b in raw["baselines"])
        verdict_s, cat = "ACCEPT", None
    else:
        summ = f"BASELINE {job_id} {task_name} FAILED: {raw.get('category')}: {raw.get('detail', '')[:500]}"
        verdict_s, cat = "REJECT", raw.get("category")
    j = store.job(job_id)
    store.update_job(job_id, status="done", verdict=verdict_s, category=cat, finished_at=fin_t,
                     test_time_s=fin_t - started, turnaround_s=fin_t - j["submitted_at"],
                     spawn_s=raw.get("stage_times", {}).get("spawn_s"), timing_s=raw.get("stage_times", {}).get("timing_s"),
                     result=raw, summary=summ, detail=raw.get("detail"), env=raw.get("env"))
    (d / "verdict.json").write_text(json.dumps({"summary": summ, "raw": raw}, indent=1, default=str))
    return raw


def execute_candidate(store: Store, job_id: str, timeout_s: float | None = None) -> dict:
    """Run a queued candidate job (row + artifacts must exist). Returns the updated job row."""
    j = store.job(job_id)
    task = load_task(j["task"])
    d = store.folder(job_id)
    cand = json.loads((d / "candidate.json").read_text())
    lowered = json.loads((d / "lowered_names.json").read_text())
    started = time.time()
    store.update_job(job_id, status="running", started_at=started,
                     queue_wait_s=started - (j.get("enqueued_at") or started))
    bls = baseline_rows(store, task)
    spec = {"job_id": job_id, "kind": "candidate", "task": j["task"], "mode": j["mode"],
            "kernel_names": cand["kernel_names"], "lowered_names": lowered, "launcher": cand["launcher"],
            "baseline_ms": {k: r["median_ms"] for k, r in bls.items()}}
    raw = spawn_runner(d, spec, timeout_s or config.JOB_TIMEOUT_S[j["mode"]])
    finished = time.time()
    bws = {}
    if raw.get("status") == "ok":
        clocks = {tm["key"]: tm.get("clock") or {} for tm in raw["timing"]}
        bls, bws, unmatched = matched_references(store, task, clocks)
        if unmatched:
            raw.setdefault("flags", []).append("MEM_CLOCK_MISMATCH")
    fin = verdicts.finalize(raw, task, bls, bws)
    for tm in raw.get("timing", []) or []:
        p = d / f"clock_{tm['key']}.json"
        if p.exists():
            store.add_clock_samples(job_id, tm["key"], json.loads(p.read_text()))
    j = store.job(job_id)
    j.update(test_time_s=finished - started, turnaround_s=finished - j["submitted_at"],
             queue_wait_s=started - (j.get("enqueued_at") or started))
    summ = verdicts.summary_text(j, fin, task)
    fields = {k: v for k, v in fin.items() if k not in ("shapes",)}
    store.update_job(job_id, status="done", finished_at=finished, test_time_s=j["test_time_s"],
                     turnaround_s=j["turnaround_s"], summary=summ, **fields)
    (d / "verdict.json").write_text(json.dumps({"summary": summ, **fin}, indent=1, default=str))
    return store.job(job_id)


def record_preflight(store: Store, cand: dict, pre: dict, *, kind="candidate", submitted_at: float, manifest_sha: str,
                     source_sha: str) -> tuple[str, dict]:
    """Insert the job row after preflight. Rejected candidates are finished here."""
    row = {"kind": kind, "task": cand.get("task"), "mode": cand.get("mode", "full"),
           "run_id": cand.get("run_id") or "default", "agent_id": cand.get("agent_id") or "anon",
           "parent_id": cand.get("parent_id"), "idea": cand.get("idea"), "source_sha256": source_sha,
           "submitted_at": submitted_at, "preflight_s": pre.get("preflight_s"), "compile_s": pre.get("compile_s"),
           "judge_manifest_sha": manifest_sha, "flags": [], "status": "preflight"}
    job_id = store.new_job(row)
    d = store.folder(job_id)
    write_candidate_artifacts(d, cand, pre)
    if pre["ok"]:
        (d / "lowered_names.json").write_text(json.dumps(pre["lowered_names"]))
        store.update_job(job_id, status="preflight_ok")
    else:
        now = time.time()
        row.update(status="done", verdict="REJECT", category=pre["category"], detail=pre["detail"],
                   public_detail=pre["detail"], finished_at=now, turnaround_s=now - submitted_at)
        row["summary"] = (f"REJECT {job_id}  {cand.get('task')}  category={pre['category']}  (mode={row['mode']})\n"
                          f"detail   {pre['detail']}")
        (d / "verdict.json").write_text(json.dumps({"summary": row["summary"], "verdict": "REJECT",
                                                    "category": pre["category"]}, indent=1))
        store.update_job(job_id, **{k: row[k] for k in ("status", "verdict", "category", "detail", "public_detail",
                         "finished_at", "turnaround_s", "summary")})
    return job_id, row
