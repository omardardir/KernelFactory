"""M3 acceptance check: N concurrent fake agents against a real daemon over MCP/HTTP.

    .venv\\Scripts\\python.exe -m judge.tests.fake_agents [--agents 3] [--jobs 2] [--port 8766]

Starts its own daemon (throwaway data dir) unless --url is given, then asserts:
  - GPU jobs ran strictly one at a time (no overlapping [started_at, finished_at])
  - queue_wait_s = started - enqueued, test_time_s = finished - started for every job
  - turnaround_s = (enqueued - submitted) + queue_wait_s + test_time_s
  - sum of test times <= wall time
  - a 3rd concurrent submission from one agent is refused with QUEUE_LIMIT
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from mcp.client import Client

from judge import config
from judge.tests.candidates import GOOD


def _payload(res) -> dict:
    sc = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    if isinstance(sc, dict):
        return sc.get("result", sc) if set(sc) == {"result"} else sc
    for c in res.content:
        if getattr(c, "text", None):
            try:
                return json.loads(c.text)
            except json.JSONDecodeError:
                return {"text": c.text}
    return {}


async def agent(url: str, name: str, n_jobs: int, run_id: str, log: list):
    async with Client(url, read_timeout_seconds=120, mode="legacy") as cl:
        goods = list(GOOD.items())[:2]
        cands = []
        for i in range(n_jobs):
            g = goods[i % len(goods)][1][0]
            cands.append({k: g[k] for k in ("task", "cuda_source", "kernel_names", "launcher", "nvrtc_options")}
                         | {"run_id": run_id, "agent_id": name, "mode": "quick", "idea": f"{name} job {i}"})
        subs = await asyncio.gather(*[cl.call_tool("submit", c) for c in cands])
        ids = []
        for s in subs:
            p = _payload(s)
            log.append((time.time(), name, "submit", p))
            if p.get("status") == "queued":
                ids.append(p["job_id"])
        # one more while two are unfinished -> must be refused
        extra = _payload(await cl.call_tool("submit", cands[0]))
        log.append((time.time(), name, "submit-extra", extra))
        results = {}
        while len(results) < len(ids):
            for jid in ids:
                if jid in results:
                    continue
                v = _payload(await cl.call_tool("wait", {"job_id": jid, "timeout_s": 20}))
                if v.get("status") == "done":
                    results[jid] = v
                    log.append((time.time(), name, "done", {"job_id": jid, "verdict": v.get("verdict"),
                                                           "queue_wait_s": v.get("queue_wait_s"),
                                                           "test_time_s": v.get("test_time_s")}))
        return extra, results


def start_daemon(port: int, data_dir: str) -> subprocess.Popen:
    env = dict(os.environ, KF_DATA_DIR=data_dir, PYTHONPATH=str(config.ROOT))
    logf = open(Path(data_dir) / "daemon.log", "wb")
    return subprocess.Popen([config.PYTHON, "-m", "judge.server", "--port", str(port)], cwd=str(config.ROOT),
                            env=env, stdout=logf, stderr=subprocess.STDOUT)


async def wait_ready(url: str, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            async with Client(url, mode="legacy") as cl:
                await cl.list_tools()
                return
        except Exception:
            await asyncio.sleep(1)
    raise RuntimeError("daemon did not come up")


def check_db(db_path: str, run_id: str) -> list[str]:
    c = sqlite3.connect(db_path)
    c.row_factory = sqlite3.Row
    rows = [dict(r) for r in c.execute("SELECT * FROM jobs WHERE started_at IS NOT NULL ORDER BY started_at")]
    errs = []
    print(f"\n{'job':9s} {'kind':9s} {'agent':6s} {'verdict':7s} {'q_len':>5s} {'queue_wait':>10s} {'test_time':>9s} "
          f"{'turnaround':>10s}  started->finished (s since first start)")
    t0 = rows[0]["started_at"]
    for r in rows:
        print(f"{r['job_id']:9s} {r['kind']:9s} {r['agent_id']:6s} {str(r['verdict']):7s} "
              f"{str(r['queue_len_at_enqueue']):>5s} {r['queue_wait_s']:10.2f} {r['test_time_s']:9.2f} "
              f"{r['turnaround_s']:10.2f}  {r['started_at'] - t0:7.2f} -> {r['finished_at'] - t0:7.2f}")
    for a, b in zip(rows, rows[1:]):
        if b["started_at"] < a["finished_at"] - 1e-6:
            errs.append(f"overlap: {a['job_id']} [{a['started_at']}, {a['finished_at']}] vs {b['job_id']} starts {b['started_at']}")
    for r in rows:
        if abs(r["queue_wait_s"] - (r["started_at"] - r["enqueued_at"])) > 0.05:
            errs.append(f"{r['job_id']}: queue_wait_s inconsistent")
        if abs(r["test_time_s"] - (r["finished_at"] - r["started_at"])) > 0.05:
            errs.append(f"{r['job_id']}: test_time_s inconsistent")
        tt = (r["enqueued_at"] - r["submitted_at"]) + r["queue_wait_s"] + r["test_time_s"]
        if abs(r["turnaround_s"] - tt) > 0.1:
            errs.append(f"{r['job_id']}: turnaround {r['turnaround_s']:.2f} != parts {tt:.2f}")
    wall = rows[-1]["finished_at"] - rows[0]["started_at"]
    busy = sum(r["test_time_s"] for r in rows)
    print(f"\nwall {wall:.1f} s, GPU busy {busy:.1f} s ({100 * busy / wall:.1f}%)  "
          f"[busy <= wall: {busy <= wall + 1e-6}]")
    if busy > wall + 1e-6:
        errs.append("sum of test times exceeds wall time (jobs overlapped)")
    return errs


async def main_async(a):
    run_id = f"fake-{int(time.time())}"
    proc = None
    data_dir = None
    url = a.url or f"http://127.0.0.1:{a.port}/mcp"
    if not a.url:
        data_dir = tempfile.mkdtemp(prefix="kf_fake_agents_")
        proc = start_daemon(a.port, data_dir)
    try:
        await wait_ready(url)
        log: list = []
        t0 = time.time()
        res = await asyncio.gather(*[agent(url, f"A{i + 1}", a.jobs, run_id, log) for i in range(a.agents)])
        print(f"all agents done in {time.time() - t0:.1f} s")
        for t, who, what, p in sorted(log, key=lambda x: x[0]):
            print(f"  +{t - t0:6.1f}s {who} {what}: {json.dumps(p)[:160]}")
        errs = []
        for extra, results in res:
            if extra.get("category") != "QUEUE_LIMIT":
                errs.append(f"extra submission was not refused: {extra}")
            for jid, v in results.items():
                if v.get("verdict") != "ACCEPT":
                    errs.append(f"{jid} not accepted: {v}")
        async with Client(url, mode="legacy") as cl:
            st = _payload(await cl.call_tool("stats", {"run_id": run_id}))
            print("\nstats overall:", json.dumps({k: st["overall"][k] for k in
                                                 ("submissions", "accepted", "queue_wait_s", "test_time_s",
                                                  "gpu_busy_fraction", "jobs_per_hour")}, default=str))
        if data_dir:
            errs += check_db(str(Path(data_dir) / "judge.db"), run_id)
        print("\nRESULT:", "PASS" if not errs else "FAIL")
        for e in errs:
            print("  -", e)
        return 0 if not errs else 1
    finally:
        if proc:
            # kill the whole tree: on Windows terminate() leaves the preflight workers orphaned
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                proc.terminate()
            proc.wait(timeout=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--url")
    sys.exit(asyncio.run(main_async(ap.parse_args())))


if __name__ == "__main__":
    main()
