"""Judge one candidate locally, without the daemon:  python -m judge.run_local cand.json [--mode quick]

Same path as the daemon (preflight -> fresh runner -> finalize), recorded in data/judge.db.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from judge import db, integrity, jobs, preflight


def ensure_baseline(c, task_name: str, force=False):
    if not force and jobs.baseline_is_fresh(c, task_name):
        return
    now = time.time()
    job_id = db.insert_new_job(c, {"kind": "baseline", "task": task_name, "mode": "baseline",
                      "run_id": "baseline", "agent_id": "judge", "submitted_at": now, "enqueued_at": now,
                      "status": "queued", "judge_manifest_sha": integrity.manifest_sha()})
    print(f"[run_local] timing baseline ({job_id}) ...", file=sys.stderr)
    jobs.execute_baseline(c, job_id, task_name)
    print(db.get_job(c, job_id)["summary"], file=sys.stderr)


def judge_candidate(cand: dict, c=None, timeout_s: float | None = None) -> dict:
    c = c or db.connect()
    cand = preflight.normalize(cand)
    submitted = time.time()
    pre = preflight.run(cand)
    job_id, row = jobs.record_preflight(c, cand, pre, submitted_at=submitted,
                                        manifest_sha=integrity.manifest_sha(), source_sha=preflight.source_sha(cand))
    if not pre["ok"]:
        return db.get_job(c, job_id)
    ensure_baseline(c, cand["task"])
    db.update_job(c, job_id, status="queued", enqueued_at=time.time(), queue_len_at_enqueue=0)
    return jobs.execute_candidate(c, job_id, timeout_s)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--mode", choices=["quick", "full"])
    ap.add_argument("--run-id", default="local")
    ap.add_argument("--json", action="store_true", help="print the full job row as JSON")
    ap.add_argument("--timeout", type=float, help="runner timeout in seconds")
    a = ap.parse_args(argv)
    with open(a.candidate, encoding="utf-8") as f:
        cand = json.load(f)
    cand.setdefault("run_id", a.run_id)
    cand.setdefault("agent_id", "local")
    if a.mode:
        cand["mode"] = a.mode
    job = judge_candidate(cand, timeout_s=a.timeout)
    if a.json:
        print(json.dumps(job, indent=1, default=str))
    else:
        print(job["summary"])
        if job.get("verdict") == "REJECT" and job.get("detail") and job["detail"] != job.get("public_detail"):
            print("\n[full detail, judge-side only]\n" + job["detail"][:3000])
    return 0 if job.get("verdict") == "ACCEPT" else 1


if __name__ == "__main__":
    sys.exit(main())
