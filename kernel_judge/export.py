"""Run aggregates (§8) and CSV export:  kernel-judge export --run <run_id> [--csv out.csv]"""
from __future__ import annotations

import argparse
import csv
import json
import sys

from kernel_judge.storage import sqlite as db
from kernel_judge.stats import median, quantile

CSV_COLS = ["job_id", "run_id", "agent_id", "task", "mode", "parent_id", "idea", "verdict", "category", "flags",
            "submitted_at", "preflight_s", "enqueued_at", "queue_len_at_enqueue", "started_at", "finished_at",
            "queue_wait_s", "spawn_s", "correctness_s", "integrity_s", "timing_s", "test_time_s", "turnaround_s",
            "latency_ms", "ci_lo_ms", "ci_hi_ms", "speedup", "sol", "gbps", "pct_peak", "baseline_ms",
            "peak_mem_bytes", "source_sha256", "judge_manifest_sha"]


def _agg(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": sum(xs) / len(xs), "median": median(xs), "p95": quantile(xs, 0.95),
            "max": max(xs), "total": sum(xs)}


def _block(rows: list[dict]) -> dict:
    cand = [r for r in rows if r["kind"] == "candidate"]
    done = [r for r in cand if r["status"] == "done"]
    acc = [r for r in done if r["verdict"] == "ACCEPT"]
    rej = {}
    for r in done:
        if r["verdict"] == "REJECT":
            rej[r["category"]] = rej.get(r["category"], 0) + 1
    gpu = [r for r in done if r["started_at"]]
    t0 = min((r["submitted_at"] for r in cand), default=None)
    t1 = max((r["finished_at"] or 0 for r in done), default=None)
    wall = (t1 - t0) if (t0 and t1 and t1 > t0) else None
    busy = sum(r["test_time_s"] or 0 for r in gpu)
    first_acc = min((r["finished_at"] for r in acc), default=None)
    best, curve = None, []
    for r in sorted((r for r in acc if r["mode"] == "full" and r["latency_ms"]), key=lambda r: r["finished_at"]):
        if best is None or r["latency_ms"] < best:
            best = r["latency_ms"]
            curve.append({"t_s": round(r["finished_at"] - t0, 1), "latency_ms": round(best, 4), "job_id": r["job_id"]})
    return {
        "submissions": len(cand), "finished": len(done), "accepted": len(acc), "rejections": rej,
        "acceptance_rate": (len(acc) / len(done)) if done else None,
        "queue_wait_s": _agg([r["queue_wait_s"] for r in gpu]),
        "test_time_s": _agg([r["test_time_s"] for r in gpu]),
        "turnaround_s": _agg([r["turnaround_s"] for r in done]),
        "wall_s": wall, "gpu_busy_s": busy, "gpu_busy_fraction": (busy / wall) if wall else None,
        "jobs_per_hour": (len(gpu) / wall * 3600) if wall else None,
        "time_to_first_accept_s": (first_acc - t0) if first_acc and t0 else None,
        "best_so_far": curve,
    }


def run_stats(c, run_id: str) -> dict:
    rows = [dict(r) for r in c.execute("SELECT * FROM jobs WHERE run_id=? ORDER BY seq", (run_id,))]
    out = {"run_id": run_id, "overall": _block(rows), "per_agent": {}}
    for a in sorted({r["agent_id"] for r in rows}):
        out["per_agent"][a] = _block([r for r in rows if r["agent_id"] == a])
    return out


def export_csv(c, run_id: str, path: str):
    rows = [dict(r) for r in c.execute("SELECT * FROM jobs WHERE run_id=? AND kind='candidate' ORDER BY seq",
                                       (run_id,))]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--csv")
    a = ap.parse_args(argv)
    c = db.connect()
    print(json.dumps(run_stats(c, a.run), indent=1, default=str))
    if a.csv:
        print(f"wrote {export_csv(c, a.run, a.csv)} rows to {a.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
