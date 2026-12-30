"""The judge as an MCP server (§3):  kernel-judge serve --host 127.0.0.1 --port 8765

One server over streamable HTTP, shared by every agent. Each tool is a thin layer over a method of Judge (judge.py).
"""
from __future__ import annotations

import argparse
import asyncio
import atexit
import time

from mcp.server.mcpserver import MCPServer

from kernel_judge import config, gpu, settings
from kernel_judge.judge import Judge

INSTRUCTIONS = """Kernel Factory judge. Workflow: get_task(task) for the contract and rules -> submit(...) a
candidate (static/build errors come back immediately) -> wait(job_id) repeatedly until the verdict arrives.
mode="quick" = public cases + rough timing; mode="full" = official verdict. One GPU, one FIFO queue shared by
all agents; at most 2 unfinished jobs per agent."""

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
        return _j().describe_task(task)
    except KeyError as e:
        return str(e)


@mcp.tool()
async def submit(task: str, cuda_source: str, kernel_names: list[str], launcher: str,
                 run_id: str = "default", agent_id: str = "anon", mode: str = "full", idea: str = "",
                 parent_id: str | None = None, nvrtc_options: list[str] | None = None) -> dict:
    """Submit a candidate kernel. Static and build errors come back immediately; otherwise the job is queued
    and you get a job_id: call wait(job_id) until status is "done"."""
    return await asyncio.to_thread(_j().submit, {
        "task": task, "cuda_source": cuda_source, "kernel_names": kernel_names, "launcher": launcher,
        "run_id": run_id, "agent_id": agent_id, "mode": mode, "idea": idea, "parent_id": parent_id,
        "nvrtc_options": nvrtc_options or []})


@mcp.tool()
async def wait(job_id: str, timeout_s: float = config.DEFAULT_WAIT_S) -> dict:
    """Long-poll a job for up to timeout_s seconds (max 55). Returns the verdict when done; otherwise
    status queued/running with the queue position. Call it again until status is "done"."""
    deadline = time.time() + max(0.0, min(float(timeout_s), 55.0))
    while True:
        v = _j().status(job_id)
        if v.get("status") in ("done", None) or "error" in v or time.time() >= deadline:
            return v
        await asyncio.sleep(0.5)


@mcp.tool()
def status(job_id: str) -> dict:
    """Non-blocking job status (same shape as wait)."""
    return _j().status(job_id)


@mcp.tool(name="queue")
def queue_info() -> dict:
    """The running job and the queued jobs (agent, age), plus the recent mean queue wait."""
    return _j().queue_info()


@mcp.tool()
def history(run_id: str, agent_id: str | None = None, accepted_only: bool = True, limit: int = 20) -> list[dict]:
    """Leaderboard for a run (fastest accepted first), usable as a shared blackboard."""
    return _j().history(run_id, agent_id, accepted_only, limit)


@mcp.tool()
def stats(run_id: str) -> dict:
    """Queue-wait / test-time aggregates for a run, overall and per agent."""
    return _j().stats(run_id)


def main(argv=None):
    global JUDGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=config.HOST)
    ap.add_argument("--port", type=int, default=config.PORT)
    a = ap.parse_args(argv)
    JUDGE = Judge()
    atexit.register(JUDGE.close)
    JUDGE.start()
    g = gpu.active()
    print(f"[judge] GPU {g.name}, profile {g.profile or 'none: verdicts get the flag UNCALIBRATED_GPU'}")
    if settings.active().plugins():
        print(f"[judge] plug-ins {', '.join(settings.active().plugins())}")
    print(f"[judge] manifest {JUDGE.manifest_sha[:12]}  data {settings.data_dir()}")
    print(f"[judge] serving MCP on http://{a.host}:{a.port}/mcp", flush=True)
    mcp.run("streamable-http", host=a.host, port=a.port, streamable_http_path="/mcp")


if __name__ == "__main__":
    main()
