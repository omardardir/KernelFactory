"""The Judge: connects the plug-ins and runs jobs, one at a time on one GPU.

    with Judge() as judge:                         # settings from ./kernel_judge.toml
        verdict = judge.run(Candidate.load("kernel.json"))

run() judges one candidate and waits for it. start() turns the judge into a service: a worker thread then takes jobs
from the queue, submit() returns at once, and baselines are kept fresh. The MCP server is a thin layer on top of that.

Settings, plug-ins and the GPU are shared by the whole process, so use one Judge per process. This process never
creates a CUDA context: every job runs in a fresh GPU process (gpu_process/runner.py).
"""
from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from kernel_judge import config, gpu, integrity, jobs, plugins, preflight, settings
from kernel_judge.candidate import Candidate, Verdict
from kernel_judge.export import run_stats
from kernel_judge.interfaces import Listener, Store
from kernel_judge.stats import median
from kernel_judge.tasks.base import available_tasks, load_task


class Judge:
    def __init__(self, settings_file: str | Path | None = None, *, store: Store | None = None,
                 listeners: list[Listener] = (), **changes):
        """changes: settings to override, by name, such as tasks=["conv.py:TASK"] or data_dir="out" (settings.py)."""
        if settings_file:
            settings.use(settings.load(Path(settings_file)))
        if changes:
            settings.use(settings.with_changes(**changes))
        plugins.verify()
        self.store = store or plugins.store()
        self.queue = plugins.queue()
        self.listeners = [*plugins.listeners(), *listeners]
        self.manifest = integrity.manifest()
        self.manifest_sha = integrity.manifest_sha(self.manifest)
        self.lock = threading.RLock()            # guards the queue and everything below
        self.running: str | None = None
        self.running_since: float | None = None
        self.unfinished: dict[str, str] = {}     # job_id -> agent_id (preflight, queued or running)
        self.jobs_since_baseline = 0
        self._gpu_lock = threading.Lock()        # one job at a time, whoever asks
        self._pool: ProcessPoolExecutor | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._threads: list[threading.Thread] = []

    def __enter__(self) -> Judge:
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------------------------------------------------------------- one candidate, start to finish
    def run(self, candidate: Candidate | dict, timeout_s: float | None = None) -> Verdict:
        """Judge a candidate and wait for the verdict, timing the baseline first if there is no recent one.
        timeout_s limits the GPU process."""
        cand = preflight.normalize(_as_dict(candidate))
        job_id, pre = self._record(cand, preflight.run(cand), time.time())
        if pre["ok"]:
            if not jobs.baseline_is_fresh(self.store, cand["task"]):
                with self._gpu_lock:
                    jobs.measure_baseline(self.store, cand["task"])
            self.store.update_job(job_id, status="queued", enqueued_at=time.time(), queue_len_at_enqueue=0)
            self._execute(job_id, timeout_s)
        return Verdict.from_job(self.store.job(job_id))

    def _record(self, cand: dict, pre: dict, submitted: float) -> tuple[str, dict]:
        job_id, _ = jobs.record_preflight(self.store, cand, pre, submitted_at=submitted,
                                          manifest_sha=self.manifest_sha, source_sha=preflight.source_sha(cand))
        if not pre["ok"]:
            self._announce(job_id)
        return job_id, pre

    def _execute(self, job_id: str, timeout_s: float | None = None):
        """Run a recorded job now. Whatever goes wrong ends up in the job, never as an exception."""
        kind = None
        try:
            j = self.store.job(job_id)
            kind = j["kind"]
            now = integrity.manifest()
            if now != self.manifest:
                changed = integrity.diff(self.manifest, now)
                self.store.update_job(
                    job_id, status="done", verdict="REJECT", category="INFRA", finished_at=time.time(),
                    detail=f"judge files changed since startup: {changed}; refusing to run",
                    public_detail="judge integrity check failed; job not run",
                    summary=f"REJECT {job_id}  category=INFRA  (judge integrity check failed)")
            else:
                with self._gpu_lock:
                    if kind == "baseline":
                        jobs.execute_baseline(self.store, job_id, j["task"])
                        self.jobs_since_baseline = 0
                    else:
                        jobs.execute_candidate(self.store, job_id, timeout_s)
                        self.jobs_since_baseline += 1
        except Exception as e:
            self.store.update_job(
                job_id, status="done", verdict="REJECT", category="INFRA", finished_at=time.time(),
                detail=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
                public_detail="judge infrastructure error (not counted against you)",
                summary=f"REJECT {job_id}  category=INFRA")
        if kind == "candidate":
            self._announce(job_id)

    def _announce(self, job_id: str):
        for listener in self.listeners:
            try:
                listener.on_verdict(self.store.job(job_id))
            except Exception:
                print(f"[judge] listener {type(listener).__name__} failed:\n{traceback.format_exc()}", file=sys.stderr)

    # ---------------------------------------------------------------- the service
    def start(self):
        """Start the worker and time every task's baseline. Jobs a stopped judge left unfinished are marked INFRA."""
        n = self.store.fail_unfinished("daemon restarted while the job was pending")
        if n:
            print(f"[judge] marked {n} stale job(s) from a previous daemon as INFRA")
        for _ in range(config.PREFLIGHT_WORKERS):
            self._workers().submit(preflight.warm)
        for t in available_tasks():
            self.enqueue_baseline(t)
        for target in (self._work, self._refresh_baselines):
            self._threads.append(threading.Thread(target=target, name=target.__name__, daemon=True))
            self._threads[-1].start()

    def close(self):
        """Stop taking jobs. A job that is running keeps its GPU process until it is done."""
        self._stop.set()
        self._wake.set()
        if self._pool:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def _workers(self) -> ProcessPoolExecutor:
        with self.lock:
            if self._pool is None:
                self._pool = ProcessPoolExecutor(config.PREFLIGHT_WORKERS, initializer=preflight.start_worker,
                                                 initargs=(settings.active(), gpu.active()))
            return self._pool

    def submit(self, candidate: Candidate | dict) -> dict:
        """Check and compile a candidate now, then queue it. Returns its job_id and place in the queue, or why it was
        turned away. Needs start()."""
        submitted = time.time()
        cand = preflight.normalize(_as_dict(candidate))
        cand.update(run_id=cand["run_id"] or "default", agent_id=cand["agent_id"] or "anon")
        agent_id, token = cand["agent_id"], object()
        with self.lock:
            mine = sum(1 for a in self.unfinished.values() if a == agent_id)
            if mine < config.MAX_QUEUED_PER_AGENT:
                self.unfinished[token] = agent_id
        if mine >= config.MAX_QUEUED_PER_AGENT:
            job_id = self.store.new_job({
                "kind": "candidate", "task": cand["task"], "mode": cand["mode"], "run_id": cand["run_id"],
                "agent_id": agent_id, "idea": cand["idea"], "parent_id": cand["parent_id"], "submitted_at": submitted,
                "finished_at": submitted, "status": "done", "verdict": "REFUSED", "category": "QUEUE_LIMIT",
                "public_detail": f"you already have {mine} unfinished jobs", "judge_manifest_sha": self.manifest_sha,
                "source_sha256": preflight.source_sha(cand)})
            return {"job_id": job_id, "status": "refused", "category": "QUEUE_LIMIT",
                    "detail": f"agent {agent_id} already has {mine} unfinished jobs (max "
                              f"{config.MAX_QUEUED_PER_AGENT}); wait for one to finish"}
        try:
            try:
                pre = self._workers().submit(preflight.run, cand).result()
            except Exception as e:
                pre = {"ok": False, "category": "INFRA", "detail": f"preflight crashed: {type(e).__name__}: {e}"}
            job_id, _ = self._record(cand, pre, submitted)
            if not pre["ok"]:
                return {"job_id": job_id, "status": "rejected", "category": pre["category"], "detail": pre["detail"]}
            with self.lock:
                self.unfinished[job_id] = agent_id
                ahead = self.enqueue(job_id)
                position = ahead + (0 if self.running else 1)
        finally:
            with self.lock:
                self.unfinished.pop(token, None)
        return {"job_id": job_id, "status": "queued", "queue_position": position, "jobs_ahead": ahead,
                "est_wait_s": round(self.est_wait(ahead), 1), "preflight_s": round(pre.get("preflight_s", 0), 3)}

    def enqueue(self, job_id: str) -> int:
        """Queue a recorded job. Returns how many jobs run before it."""
        with self.lock:
            self.queue.put(job_id, self.store.job(job_id))
            waiting = self.queue.waiting()
            ahead = (waiting.index(job_id) if job_id in waiting else len(waiting)) + (1 if self.running else 0)
            self.store.update_job(job_id, status="queued", enqueued_at=time.time(), queue_len_at_enqueue=ahead)
        self._wake.set()
        return ahead

    def enqueue_baseline(self, task_name: str) -> str:
        with self.lock:
            for jid in [*self.queue.waiting(), *([self.running] if self.running else [])]:
                j = self.store.job(jid)
                if j and j["kind"] == "baseline" and j["task"] == task_name:
                    return jid
            job_id = self.store.new_job({"kind": "baseline", "task": task_name, "mode": "baseline",
                                         "run_id": "baseline", "agent_id": "judge", "submitted_at": time.time(),
                                         "judge_manifest_sha": self.manifest_sha, "status": "preflight_ok"})
            self.enqueue(job_id)
        return job_id

    def _work(self):
        while not self._stop.is_set():
            self._wake.clear()
            with self.lock:
                job_id = self.queue.next()
                if job_id:
                    self.running, self.running_since = job_id, time.time()
            if job_id is None:
                self._wake.wait(0.5)
                continue
            try:
                self._execute(job_id)
            except Exception:                    # the store itself failed: keep serving the other jobs
                print(f"[judge] {job_id} could not be saved:\n{traceback.format_exc()}", file=sys.stderr)
            finally:
                with self.lock:
                    self.running, self.running_since = None, None
                    self.unfinished.pop(job_id, None)
            if self.jobs_since_baseline >= config.BASELINE_REFRESH_JOBS:
                self.jobs_since_baseline = 0
                for t in available_tasks():
                    self.enqueue_baseline(t)

    def _refresh_baselines(self):
        while not self._stop.wait(30):
            for t in available_tasks():
                if not jobs.baseline_is_fresh(self.store, t):
                    self.enqueue_baseline(t)

    # ---------------------------------------------------------------- questions about jobs
    def position(self, job_id: str) -> dict:
        with self.lock:
            if self.running == job_id:
                return {"status": "running", "queue_position": 0, "jobs_ahead": 0,
                        "running_for_s": round(time.time() - (self.running_since or time.time()), 1)}
            waiting = self.queue.waiting()
            if job_id in waiting:
                i = waiting.index(job_id)
                ahead = i + (1 if self.running else 0)
                return {"status": "queued", "queue_position": i + 1, "jobs_ahead": ahead,
                        "est_wait_s": round(self.est_wait(ahead), 1)}
        return {}

    def est_wait(self, ahead: int) -> float:
        times = self.store.recent("test_time_s", 20)
        per = median(times) if times else 20.0
        rem = 0.0
        if self.running and self.running_since:
            rem = max(0.0, per - (time.time() - self.running_since))
        return rem + max(0, ahead - (1 if self.running else 0)) * per

    def status(self, job_id: str) -> dict:
        """What the kernel's author may know about a job: its place in the queue, or the verdict."""
        j = self.store.job(job_id)
        if not j:
            return {"error": f"unknown job {job_id}"}
        if j["status"] != "done":
            return {"job_id": job_id, **(self.position(job_id) or {"status": j["status"]})}
        out = {"job_id": job_id, "status": "done", "verdict": j["verdict"], "category": j["category"],
               "summary": j["summary"]}
        for k in ("latency_ms", "speedup", "sol", "gbps", "queue_wait_s", "test_time_s", "turnaround_s"):
            if j.get(k) is not None:
                out[k] = round(j[k], 4)
        if j["verdict"] == "REJECT":
            out["detail"] = j["public_detail"]
        out["flags"] = json.loads(j["flags"]) if j.get("flags") else []
        return out

    def queue_info(self) -> dict:
        now = time.time()
        with self.lock:
            running, since, waiting = self.running, self.running_since, self.queue.waiting()

        def brief(jid):
            j = self.store.job(jid) or {}
            return {"job_id": jid, "agent_id": j.get("agent_id"), "kind": j.get("kind"), "task": j.get("task"),
                    "age_s": round(now - (j.get("submitted_at") or now), 1)}

        waits = self.store.recent("queue_wait_s", 20)
        return {"running": ({**brief(running), "running_for_s": round(now - since, 1)} if running else None),
                "queued": [brief(j) for j in waiting],
                "recent_mean_queue_wait_s": round(sum(waits) / len(waits), 2) if waits else None}

    def history(self, run_id: str, agent_id: str | None = None, accepted_only: bool = True, limit: int = 20) -> list[dict]:
        keys = ("job_id", "agent_id", "parent_id", "idea", "mode", "verdict", "category", "latency_ms", "speedup", "sol")
        rows = self.store.leaderboard(run_id, agent_id or None, accepted_only, max(1, min(int(limit), 200)))
        return [{k: r[k] for k in keys} for r in rows]

    def stats(self, run_id: str) -> dict:
        return run_stats(self.store, run_id)

    def describe_task(self, name: str) -> str:
        """The task's public README and the numbers measured on this GPU. Raises KeyError for an unknown task."""
        t = load_task(name)
        g, bw = gpu.active(), jobs.current_bw(self.store, t)
        kind = "read-only" if t.traffic == "read" else "copy"
        lines = [t.readme(), "", "## Live judge numbers",
                 f"- measured {kind} bandwidth (speed-limit denominator): {bw:.1f} GB/s"]
        for shape in t.bench_shapes:
            key = "x".join(map(str, shape))
            flops, nbytes = t.cost(shape)
            if t.bound == "memory":
                lines.append(f"- bench {key}: t_min = {nbytes / (bw * 1e9) * 1e3:.3f} ms ({nbytes / 1e6:.1f} MB moved)")
            else:
                lines.append(f"- bench {key}: {flops / 1e9:.1f} GFLOP; t_min = {flops / g.peak_flops() * 1e3:.3f} ms at the "
                             f"{g.max_sm_clock_mhz:g} MHz max boost clock (the speed-of-light rule uses this clock)")
            b = self.store.latest_baseline(t.name, key)
            if b:
                mem = f", memory at {b['mem_mhz']:.0f} MHz" if b["mem_mhz"] else ""
                lines.append(f"- {t.baseline_label} baseline {key}: {b['median_ms']:.3f} ms (measured "
                             f"{time.strftime('%H:%M', time.localtime(b['measured_at']))}{mem})")
        lines.append("- feedback policy: hidden-case failures show "
                     f"{'nothing' if config.STRICT_HIDDEN_FEEDBACK else 'a coarse hint'}")
        lines.append(f"- queue: at most {config.MAX_QUEUED_PER_AGENT} unfinished jobs per agent_id")
        return "\n".join(lines)


def _as_dict(candidate: Candidate | dict) -> dict:
    return candidate.to_dict() if isinstance(candidate, Candidate) else dict(candidate)
