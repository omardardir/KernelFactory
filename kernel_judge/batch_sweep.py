"""Run only the batch-invariance stage (§5 stage 6h) over already-judged candidates:

    kernel-judge batch-sweep attention_data

Uses each job folder's stored candidate.cubin and launcher (the exact judged binary, no recompile) in a fresh runner
process. The input folder is only read. Results: data/batch_invariance/<time>/results.json, results.csv and one folder
per job. The judge manifest hash is recorded before and after, to show the stage did not change during the sweep.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kernel_judge import config, integrity, jobs, settings


def sweep_job(src: Path, out: Path) -> dict:
    spec = json.loads((src / "job.json").read_text())
    meta = json.loads((src / "metadata.json").read_text(encoding="utf-8")) if (src / "metadata.json").exists() else {}
    out.mkdir(parents=True)
    shutil.copyfile(src / "candidate.cubin", out / "candidate.cubin")
    raw = jobs.spawn_runner(out, {"job_id": spec["job_id"], "kind": "batch_invariance", "task": spec["task"],
                                  "kernel_names": spec["kernel_names"], "lowered_names": spec["lowered_names"],
                                  "launcher": spec["launcher"]}, config.JOB_TIMEOUT_S["full"])
    rep = raw.get("batch_invariance")
    row = {"job_id": spec["job_id"], "run_id": meta.get("run_id"), "agent_id": meta.get("agent_id"),
           "mode": spec.get("mode"), "source_sha256": meta.get("source_sha256"), "latency_ms": meta.get("latency_ms"),
           "speedup": meta.get("speedup"), "result": "PASS" if raw.get("status") == "ok" else "FAIL",
           "category": raw.get("category"), "detail": raw.get("detail", ""),
           "repeatable": rep["repeatable"] if rep else None, "batch_s": raw.get("stage_times", {}).get("batch_s")}
    for r in (rep or {}).get("sizes", []):
        bs, diffs = r["batch_size"], r["diff"].values()
        row[f"n_diff_b{bs}"] = sum(d["n_diff"] for d in diffs)
        row[f"max_abs_b{bs}"] = max(d["max_abs"] for d in diffs)
        row[f"max_ulp_b{bs}"] = max(d["max_ulp"] for d in diffs)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=3,
                    help="runner processes at once (nothing is timed, so sharing the GPU is fine; ~0.4 GB each)")
    a = ap.parse_args(argv)
    srcs = sorted(p.parent for p in a.folder.rglob("candidate.cubin"))
    if not srcs:
        sys.exit(f"no candidate.cubin under {a.folder}")
    out = settings.data_dir() / "batch_invariance" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    sha = integrity.manifest_sha()
    print(f"{len(srcs)} candidates, judge manifest {sha}\nresults in {out}", flush=True)
    rows = []
    with ThreadPoolExecutor(a.workers) as pool:
        for i, row in enumerate(pool.map(lambda s: sweep_job(s, out / s.relative_to(a.folder)), srcs), 1):
            rows.append(row)
            print(f"[{i}/{len(srcs)}] {row['job_id']} {row['result']}"
                  + (f" {row['category']}: {row['detail'][:300]}" if row["result"] != "PASS" else ""), flush=True)
            (out / "results.json").write_text(json.dumps({"manifest_sha": sha, "batch_sizes": config.BATCH_SIZES,
                                                          "complete": i == len(srcs), "rows": rows}, indent=1))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    n_pass = sum(r["result"] == "PASS" for r in rows)
    same = integrity.manifest_sha() == sha
    print(f"{n_pass} PASS, {len(rows) - n_pass} FAIL; judge files unchanged during the sweep: {same}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
