"""The judge daemon (§3):  kernel-judge serve --host 127.0.0.1 --port 8765

One MCP server over streamable HTTP shared by every agent. Submissions go through CPU-only preflight
(process pool, outside the queue), then a FIFO queue feeds exactly one GPU worker thread, which runs
every job in a fresh runner subprocess. The daemon itself never creates a CUDA context.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor

from mcp.server.mcpserver import MCPServer

from kernel_judge import config, gpu, integrity, jobs, preflight
from kernel_judge.storage import sqlite as db
from kernel_judge.export import run_stats
from kernel_judge.stats import median
from kernel_judge.tasks.base import available_tasks, load_task

INSTRUCTIONS = """Kernel Factory judge. Workflow: get_task(task) for the contract and rules -> submit(...) a
candidate (static/build errors come back immediately) -> wait(job_id) repeatedly until the verdict arrives.
mode="quick" = public cases + rough timing; mode="full" = official verdict. One GPU, one FIFO queue shared by
all agents; at most 2 unfinished jobs per agent."""


class Judge:
    def __init__(self):
        self.manifest = integrity.manifest()
        self.manifest_sha = integrity.manifest_sha(self.manifest)
        self.q: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.queued: list[str] = []              # job ids waiting, FIFO order
        self.running: str | None = None
        self.running_since: float | None = None
        self.unfinished: dict[str, str] = {}     # job_id -> agent_id (preflight, queued or running)
        self.jobs_since_baseline = 0
        self.pool = ProcessPoolExecutor(config.PREFLIGHT_WORKERS, initializer=gpu.use, initargs=(gpu.active(),))
        self.stop = threading.Event()
        c = db.connect()
        n = c.execute("UPDATE jobs SET status='done', verdict='REJECT', category='INFRA', "
                      "public_detail='daemon restarted while the job was pending', "
                      "detail='daemon restarted while the job was pending' "
                      "WHERE status IN ('preflight_ok','queued','running')").rowcount
        if n:
            print(f"[judge] marked {n} stale job(s) from a previous daemon as INFRA")

    # ---------------------------------------------------------------- queue
    def _enqueue(self, job_id: str):
        c = db.connect()
        with self.lock:
            ahead = len(self.queued) + (1 if self.running else 0)
            self.queued.append(job_id)
            db.update_job(c, job_id, status="queued", enqueued_at=time.time(), queue_len_at_enqueue=ahead)
        self.q.put(job_id)
        return ahead

    def enqueue_baseline(self, task_name: str) -> str:
        c = db.connect()
        with self.lock:
            for jid in [*self.queued, *([self.running] if self.running else [])]:
                j = db.get_job(c, jid)
                if j and j["kind"] == "baseline" and j["task"] == task_name:
                    return jid
            job_id = db.insert_new_job(c, {"kind": "baseline", "task": task_name,
                              "mode": "baseline", "run_id": "baseline", "agent_id": "judge",
                              "submitted_at": time.time(), "judge_manifest_sha": self.manifest_sha,
                              "status": "preflight_ok"})
        self._enqueue(job_id)
        return job_id

    def position(self, job_id: str) -> dict:
        with self.lock:
            if self.running == job_id:
                return {"status": "running", "queue_position": 0, "jobs_ahead": 0,
                        "running_for_s": round(time.time() - (self.running_since or time.time()), 1)}
            if job_id in self.queued:
                i = self.queued.index(job_id)
                ahead = i + (1 if self.running else 0)
                return {"status": "queued", "queue_position": i + 1, "jobs_ahead": ahead,
                        "est_wait_s": round(self.est_wait(ahead), 1)}
        return {}

    def est_wait(self, ahead: int) -> float:
        c = db.connect()
        tt = [r[0] for r in c.execute("SELECT test_time_s FROM jobs WHERE test_time_s IS NOT NULL "
                                      "ORDER BY finished_at DESC LIMIT 20")]
        per = median(tt) if tt else 20.0
        rem = 0.0
        if self.running and self.running_since:
            rem = max(0.0, per - (time.time() - self.running_since))
        return rem + max(0, ahead - (1 if self.running else 0)) * per

    # ---------------------------------------------------------------- GPU worker
    def worker(self):
        c = db.connect()
        while not self.stop.is_set():
            try:
                job_id = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            with self.lock:
                if job_id in self.queued:
                    self.queued.remove(job_id)
                self.running, self.running_since = job_id, time.time()
            try:
                j = db.get_job(c, job_id)
                now_m = integrity.manifest()
                if now_m != self.manifest:
                    changed = integrity.diff(self.manifest, now_m)
                    db.update_job(c, job_id, status="done", verdict="REJECT", category="INFRA",
                                  detail=f"judge files changed since startup: {changed}; refusing to run",
                                  public_detail="judge integrity check failed; job not run", finished_at=time.time(),
                                  summary=f"REJECT {job_id}  category=INFRA  (judge integrity check failed)")
                elif j["kind"] == "baseline":
                    jobs.execute_baseline(c, job_id, j["task"])
                    self.jobs_since_baseline = 0
                else:
                    jobs.execute_candidate(c, job_id)
                    self.jobs_since_baseline += 1
            except Exception as e:  # never let the worker die
                import traceback
                db.update_job(c, job_id, status="done", verdict="REJECT", category="INFRA",
                              detail=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
                              public_detail="judge infrastructure error (not counted against you)",
                              finished_at=time.time(), summary=f"REJECT {job_id}  category=INFRA")
            finally:
                with self.lock:
                    self.running, self.running_since = None, None
                    self.unfinished.pop(job_id, None)
            if self.jobs_since_baseline >= config.BASELINE_REFRESH_JOBS:
                self.jobs_since_baseline = 0
                for t in available_tasks():
                    self.enqueue_baseline(t)

    def refresher(self):
        while not self.stop.wait(30):
            c = db.connect()
            for t in available_tasks():
                if not jobs.baseline_is_fresh(c, t):
                    self.enqueue_baseline(t)

    def start(self):
        for _ in range(config.PREFLIGHT_WORKERS):
            self.pool.submit(preflight.warm)
        for t in available_tasks():
            self.enqueue_baseline(t)
        threading.Thread(target=self.worker, name="gpu-worker", daemon=True).start()
        threading.Thread(target=self.refresher, name="baseline-refresher", daemon=True).start()

    # ---------------------------------------------------------------- views
    def job_view(self, job_id: str) -> dict:
        c = db.connect()
        j = db.get_job(c, job_id)
        if not j:
            return {"error": f"unknown job {job_id}"}
        if j["status"] == "done":
            out = {"job_id": job_id, "status": "done", "verdict": j["verdict"], "category": j["category"],
                   "summary": j["summary"]}
            for k in ("latency_ms", "speedup", "sol", "gbps", "queue_wait_s", "test_time_s", "turnaround_s"):
                if j.get(k) is not None:
                    out[k] = round(j[k], 4)
            if j["verdict"] == "REJECT":
                out["detail"] = j["public_detail"]
            out["flags"] = json.loads(j["flags"]) if j.get("flags") else []
            return out
        pos = self.position(job_id)
        return {"job_id": job_id, **(pos or {"status": j["status"]})}


JUDGE: Judge | None = None
mcp = MCPServer("kernel-judge", instructions=INSTRUCTIONS)


def _j() -> Judge:
    assert JUDGE is not None
    return JUDGE


@mcp.tool()
def get_task(task: str) -> str:
    """Public README for a task (contract, launcher rules, shapes, hardware) plus live judge numbers:
    measured copy bandwidth, current eager baseline latencies and the speed-of-light time."""
    try:
        t = load_task(task)
    except KeyError as e:
        return str(e)
    c = db.connect()
    bw = jobs.current_bw(c, t)
    kind = "read-only" if t.traffic == "read" else "copy"
    lines = [t.readme(), "", "## Live judge numbers", f"- measured {kind} bandwidth (speed-limit denominator): {bw:.1f} GB/s"]
    for shape in t.bench_shapes:
        key = "x".join(map(str, shape))
        flops, nbytes = t.cost(shape)
        if t.bound == "memory":
            lines.append(f"- bench {key}: t_min = {nbytes / (bw * 1e9) * 1e3:.3f} ms ({nbytes / 1e6:.1f} MB moved)")
        else:
            g = gpu.active()
            lines.append(f"- bench {key}: {flops / 1e9:.1f} GFLOP; t_min = {flops / g.peak_flops() * 1e3:.3f} ms at the "
                         f"{g.max_sm_clock_mhz:g} MHz max boost clock (the speed-of-light rule uses this clock)")
        b = db.latest_baseline(c, t.name, key)
        if b:
            mem = f", memory at {b['mem_mhz']:.0f} MHz" if b["mem_mhz"] else ""
            lines.append(f"- {t.baseline_label} baseline {key}: {b['median_ms']:.3f} ms (measured "
                         f"{time.strftime('%H:%M', time.localtime(b['measured_at']))}{mem})")
    lines.append(f"- feedback policy: hidden-case failures show {'nothing' if config.STRICT_HIDDEN_FEEDBACK else 'a coarse hint'}")
    lines.append(f"- queue: at most {config.MAX_QUEUED_PER_AGENT} unfinished jobs per agent_id")
    return "\n".join(lines)


@mcp.tool()
async def submit(task: str, cuda_source: str, kernel_names: list[str], launcher: str,
                 run_id: str = "default", agent_id: str = "anon", mode: str = "full", idea: str = "",
                 parent_id: str | None = None, nvrtc_options: list[str] | None = None) -> dict:
    """Submit a candidate kernel. Static and build errors come back immediately; otherwise the job is queued
    and you get a job_id: call wait(job_id) until status is "done"."""
    J = _j()
    submitted = time.time()
    cand = {"task": task, "cuda_source": cuda_source, "kernel_names": kernel_names, "launcher": launcher,
            "run_id": run_id, "agent_id": agent_id, "mode": mode, "idea": idea, "parent_id": parent_id,
            "nvrtc_options": nvrtc_options or []}
    cand = preflight.normalize(cand)
    run_id, agent_id = cand["run_id"] or "default", cand["agent_id"] or "anon"
    cand.update(run_id=run_id, agent_id=agent_id)
    idea, parent_id = cand["idea"], cand["parent_id"]
    with J.lock:
        mine = sum(1 for a in J.unfinished.values() if a == agent_id)
        if mine >= config.MAX_QUEUED_PER_AGENT:
            c = db.connect()
            job_id = db.insert_new_job(c, {"kind": "candidate", "task": task, "mode": mode,
                              "run_id": run_id, "agent_id": agent_id, "idea": idea, "parent_id": parent_id,
                              "submitted_at": submitted, "finished_at": submitted, "status": "done",
                              "verdict": "REFUSED", "category": "QUEUE_LIMIT",
                              "public_detail": f"you already have {mine} unfinished jobs",
                              "judge_manifest_sha": J.manifest_sha, "source_sha256": preflight.source_sha(cand)})
            return {"job_id": job_id, "status": "refused", "category": "QUEUE_LIMIT",
                    "detail": f"agent {agent_id} already has {mine} unfinished jobs (max "
                              f"{config.MAX_QUEUED_PER_AGENT}); wait for one to finish"}
        token = f"pending-{submitted}-{id(cand)}"
        J.unfinished[token] = agent_id
    try:
        pre = await asyncio.wrap_future(J.pool.submit(preflight.run, cand))
    except Exception as e:
        pre = {"ok": False, "category": "INFRA", "detail": f"preflight crashed: {type(e).__name__}: {e}"}
    c = db.connect()
    job_id, row = jobs.record_preflight(c, cand, pre, submitted_at=submitted, manifest_sha=J.manifest_sha,
                                        source_sha=preflight.source_sha(cand))
    with J.lock:
        J.unfinished.pop(token, None)
        if pre["ok"]:
            J.unfinished[job_id] = agent_id
    if not pre["ok"]:
        return {"job_id": job_id, "status": "rejected", "category": pre["category"], "detail": pre["detail"]}
    ahead = J._enqueue(job_id)
    return {"job_id": job_id, "status": "queued", "queue_position": ahead + (0 if J.running else 1),
            "jobs_ahead": ahead, "est_wait_s": round(J.est_wait(ahead), 1),
            "preflight_s": round(pre.get("preflight_s", 0), 3)}


@mcp.tool()
async def wait(job_id: str, timeout_s: float = config.DEFAULT_WAIT_S) -> dict:
    """Long-poll a job for up to timeout_s seconds (max 55). Returns the verdict when done; otherwise
    status queued/running with the queue position. Call it again until status is "done"."""
    J = _j()
    deadline = time.time() + max(0.0, min(float(timeout_s), 55.0))
    while True:
        v = J.job_view(job_id)
        if v.get("status") in ("done", None) or "error" in v or time.time() >= deadline:
            return v
        await asyncio.sleep(0.5)


@mcp.tool()
def status(job_id: str) -> dict:
    """Non-blocking job status (same shape as wait)."""
    return _j().job_view(job_id)


@mcp.tool(name="queue")
def queue_info() -> dict:
    """The running job and the queued jobs (agent, age), plus the recent mean queue wait."""
    J = _j()
    c = db.connect()
    now = time.time()
    with J.lock:
        running, since, qd = J.running, J.running_since, list(J.queued)

    def brief(jid):
        j = db.get_job(c, jid) or {}
        return {"job_id": jid, "agent_id": j.get("agent_id"), "kind": j.get("kind"), "task": j.get("task"),
                "age_s": round(now - (j.get("submitted_at") or now), 1)}

    waits = [r[0] for r in c.execute("SELECT queue_wait_s FROM jobs WHERE queue_wait_s IS NOT NULL "
                                     "ORDER BY finished_at DESC LIMIT 20")]
    return {"running": ({**brief(running), "running_for_s": round(now - since, 1)} if running else None),
            "queued": [brief(j) for j in qd],
            "recent_mean_queue_wait_s": round(sum(waits) / len(waits), 2) if waits else None}


@mcp.tool()
def history(run_id: str, agent_id: str | None = None, accepted_only: bool = True, limit: int = 20) -> list[dict]:
    """Leaderboard for a run (fastest accepted first), usable as a shared blackboard."""
    c = db.connect()
    q = "SELECT * FROM jobs WHERE run_id=? AND kind='candidate' AND status='done'"
    args: list = [run_id]
    if agent_id:
        q += " AND agent_id=?"
        args.append(agent_id)
    if accepted_only:
        q += " AND verdict='ACCEPT' ORDER BY (mode='full') DESC, latency_ms ASC"
    else:
        q += " ORDER BY seq DESC"
    q += " LIMIT ?"
    args.append(max(1, min(int(limit), 200)))
    out = []
    for r in c.execute(q, args):
        out.append({"job_id": r["job_id"], "agent_id": r["agent_id"], "parent_id": r["parent_id"],
                    "idea": r["idea"], "mode": r["mode"], "verdict": r["verdict"], "category": r["category"],
                    "latency_ms": r["latency_ms"], "speedup": r["speedup"], "sol": r["sol"]})
    return out


@mcp.tool()
def stats(run_id: str) -> dict:
    """Queue-wait / test-time aggregates for a run, overall and per agent."""
    return run_stats(db.connect(), run_id)


def main(argv=None):
    global JUDGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=config.HOST)
    ap.add_argument("--port", type=int, default=config.PORT)
    a = ap.parse_args(argv)
    JUDGE = Judge()
    import atexit
    atexit.register(lambda: JUDGE.pool.shutdown(wait=False, cancel_futures=True))
    JUDGE.start()
    g = gpu.active()
    print(f"[judge] GPU {g.name}, profile {g.profile or 'none: verdicts get the flag UNCALIBRATED_GPU'}")
    print(f"[judge] manifest {JUDGE.manifest_sha[:12]}  data {config.DATA_DIR}")
    print(f"[judge] serving MCP on http://{a.host}:{a.port}/mcp", flush=True)
    mcp.run("streamable-http", host=a.host, port=a.port, streamable_http_path="/mcp")


if __name__ == "__main__":
    main()
