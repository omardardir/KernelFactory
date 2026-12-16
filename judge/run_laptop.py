"""Laptop entry point (RTX 3050 Laptop GPU):  python -m judge.run_laptop [--tasks swiglu,sgemm] [--mode quick]

Checks that the GPU matches judge/config.py, then for every task times the baseline and judges the honest "good"
control kernels through the normal judge path (preflight -> fresh runner -> verdict). Writes
results/<gpu>/results.md and results.json. Needs the GPU to itself: stop the daemon and close games/CUDA apps first.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from judge import config, db
from judge.run_local import ensure_baseline, judge_candidate
from judge.tasks.base import available_tasks, load_task
from judge.tests.suites import SUITES

OUT_DIR = config.ROOT / "results" / "rtx-3050-laptop"


def power_state() -> str:
    """Charger state and GPU power limit: on battery the card is capped far below its default limit."""
    smi = subprocess.run(["nvidia-smi", "-q", "-d", "POWER"], capture_output=True, text=True).stdout
    lim = {k: next((ln.split(":")[1].strip() for ln in smi.splitlines() if ln.strip().startswith(k)), "?")
           for k in ("Current Power Limit", "Default Power Limit")}
    if os.name == "nt":
        st = (ctypes.c_ubyte * 12)()
        ctypes.windll.kernel32.GetSystemPowerStatus(st)
        online = st[0]
    else:                                       # WSL exposes the charger as an online mains supply
        online = max((int(p.read_text()) for p in Path("/sys/class/power_supply").glob("*/online")), default=255)
    src = {0: "ON BATTERY", 1: "charger connected"}.get(online, "power source unknown")
    return f"{src}, GPU power limit {lim['Current Power Limit']} (default {lim['Default Power Limit']})"


def run_task(c, name: str, mode: str) -> dict:
    task = load_task(name)
    ensure_baseline(c, name, force=True)
    rec = {"task": name, "bound": task.bound, "baseline_label": task.baseline_label, "baselines": [], "kernels": []}
    for shape in task.bench_shapes:
        key = "x".join(map(str, shape))
        b = db.latest_baseline(c, name, key)
        rec["baselines"].append({"shape": key, "median_ms": b["median_ms"] if b else None})
    for cand_name, (cand, _) in SUITES[name][1].items():
        job = judge_candidate(dict(cand, mode=mode, run_id="laptop", agent_id="laptop"), c)
        print(f"\n--- {cand_name}\n{job['summary']}", flush=True)
        rec["kernels"].append({k: job.get(k) for k in ("job_id", "verdict", "category", "latency_ms", "ci_lo_ms",
                                                       "ci_hi_ms", "speedup", "sol", "gbps", "flags", "summary",
                                                       "detail")} | {"name": cand_name})
    return rec


def to_markdown(rep: dict) -> str:
    def f(v, spec):
        return format(v, spec) if v is not None else "-"
    bw = rep["bandwidth"] or {}
    L = [f"# Results: {rep['gpu']}", "",
         f"Run {rep['started']}, mode `{rep['mode']}`, {rep['elapsed_s'] / 60:.1f} min. Every job ran in a fresh "
         "process through the normal judge path.", "",
         f"- nvidia-smi: {rep['nvidia_smi']}",
         f"- Platform: {rep['platform']}",
         f"- Power at start: {rep['power_start']}; at end: {rep['power_end']}",
         f"- Bandwidth used for the speed limit: {f(bw.get('gbs'), '.1f')} GB/s read+write, "
         f"{f(bw.get('read_gbs'), '.1f')} GB/s read-only", "",
         "## Control kernels (first bench shape)", "",
         "| Task | Kernel | Verdict | Latency (ms) | Baseline (ms) | Speedup | % of speed limit | Flags |",
         "|---|---|---|---|---|---|---|---|"]
    for t in rep["tasks"]:
        base = t["baselines"][0]["median_ms"]
        for k in t["kernels"]:
            flags = ", ".join(json.loads(k["flags"] or "[]")) or "-"
            verdict = k["verdict"] + (f" ({k['category']})" if k["category"] else "")
            L.append(f"| {t['task']} | {k['name']} | {verdict} | {f(k['latency_ms'], '.3f')} | {f(base, '.3f')} "
                     f"({t['baseline_label']}) | {f(k['speedup'], '.2f') + 'x' if k['speedup'] else '-'} | "
                     f"{f(100 * k['sol'], '.1f') + '%' if k['sol'] else '-'} | {flags} |")
    L += ["", "## Full verdicts", ""]
    for t in rep["tasks"]:
        for k in t["kernels"]:
            L += [f"### {k['name']}", "", "```", k["summary"] or "", "```", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(available_tasks()))
    ap.add_argument("--mode", choices=["quick", "full"], default="full")
    a = ap.parse_args(argv)
    # hwprobe runs in a subprocess so this process never holds a CUDA context
    if subprocess.run([sys.executable, "-m", "judge.hwprobe"], cwd=config.ROOT).returncode:
        return 2
    power0 = power_state()
    print(power0)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    c = db.connect()
    t0 = time.time()
    tasks = [run_task(c, n, a.mode) for n in a.tasks.split(",")]
    bw = db.latest_bandwidth(c)
    rep = {"gpu": smi.split(",")[0], "nvidia_smi": smi, "platform": f"{platform.platform()}, Python {platform.python_version()}", "power_start": power0, "power_end": power_state(), "mode": a.mode,
           "started": time.strftime("%Y-%m-%d %H:%M", time.localtime(t0)), "elapsed_s": time.time() - t0,
           "bandwidth": dict(bw) if bw else None, "tasks": tasks}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    (OUT_DIR / "results.md").write_text(to_markdown(rep), encoding="utf-8")
    print(f"\nwrote {OUT_DIR / 'results.md'}")
    return 0 if all(k["verdict"] == "ACCEPT" for t in tasks for k in t["kernels"]) else 1


if __name__ == "__main__":
    sys.exit(main())
