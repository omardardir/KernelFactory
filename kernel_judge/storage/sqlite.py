"""SQLite store (WAL): jobs, baselines, bandwidth_probes, clock_samples (§8)."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from kernel_judge import config, gpu
from kernel_judge.gpu_process.clocks import same_mem_clock

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT PRIMARY KEY, seq INTEGER UNIQUE, kind TEXT, task TEXT, mode TEXT,
  run_id TEXT, agent_id TEXT, parent_id TEXT, idea TEXT, source_sha256 TEXT,
  status TEXT, verdict TEXT, category TEXT, public_detail TEXT, detail TEXT, flags TEXT,
  submitted_at REAL, preflight_s REAL, compile_s REAL, enqueued_at REAL, queue_len_at_enqueue INTEGER,
  started_at REAL, finished_at REAL, queue_wait_s REAL, spawn_s REAL, correctness_s REAL,
  integrity_s REAL, timing_s REAL, test_time_s REAL, turnaround_s REAL,
  latency_ms REAL, ci_lo_ms REAL, ci_hi_ms REAL, speedup REAL, sol REAL, gbps REAL, pct_peak REAL,
  baseline_ms REAL, baseline_at REAL, peak_mem_bytes INTEGER,
  judge_manifest_sha TEXT, env TEXT, result TEXT, summary TEXT
);
CREATE INDEX IF NOT EXISTS jobs_run ON jobs(run_id, agent_id);
CREATE TABLE IF NOT EXISTS baselines (
  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT, task TEXT, shape_key TEXT,
  median_ms REAL, ci_lo_ms REAL, ci_hi_ms REAL, measured_at REAL, result TEXT,
  gpu TEXT
);
CREATE TABLE IF NOT EXISTS bandwidth_probes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT, gbs REAL, measured_at REAL, read_gbs REAL, mem_mhz REAL,
  gpu TEXT
);
CREATE TABLE IF NOT EXISTS clock_samples (
  job_id TEXT, shape_key TEXT, t REAL, sm REAL, mem REAL, temp REAL, reasons INTEGER, util REAL
);
"""

JOB_COLS = None
_local = threading.local()
_init_lock = threading.Lock()


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path or config.DB_PATH)
    key = str(path)
    conns = getattr(_local, "conns", None)
    if conns is None:
        conns = _local.conns = {}
    if key in conns:
        return conns[key]
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(key, timeout=30, isolation_level=None)
    c.row_factory = sqlite3.Row
    with _init_lock:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)
        cols = {r["name"] for r in c.execute("PRAGMA table_info(bandwidth_probes)")}
        if "read_gbs" not in cols:                       # databases from before M7
            c.execute("ALTER TABLE bandwidth_probes ADD COLUMN read_gbs REAL")
        if "mem_mhz" not in cols:                        # databases from before memory clocks were matched
            c.execute("ALTER TABLE bandwidth_probes ADD COLUMN mem_mhz REAL")
        for table in ("baselines", "bandwidth_probes"):      # databases from before more than one GPU was supported
            if "gpu" not in {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}:
                c.execute(f"ALTER TABLE {table} ADD COLUMN gpu TEXT")
    conns[key] = c
    return c


def _jobcols(c) -> set[str]:
    global JOB_COLS
    if JOB_COLS is None:
        JOB_COLS = {r["name"] for r in c.execute("PRAGMA table_info(jobs)")}
    return JOB_COLS


def _enc(v):
    return json.dumps(v, default=str) if isinstance(v, (dict, list)) else v


_id_lock = threading.Lock()


def insert_new_job(c, row: dict) -> str:
    """Allocate the next job id and insert the row atomically. Returns the job id."""
    with _id_lock:
        c.execute("BEGIN IMMEDIATE")
        try:
            seq = c.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM jobs").fetchone()[0]
            job_id = f"job-{seq:04d}"
            insert_job(c, {**row, "job_id": job_id, "seq": seq})
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise
    return job_id


def insert_job(c, row: dict):
    cols = [k for k in row if k in _jobcols(c)]
    c.execute(f"INSERT INTO jobs ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
              [_enc(row[k]) for k in cols])


def update_job(c, job_id: str, **fields):
    cols = [k for k in fields if k in _jobcols(c)]
    if not cols:
        return
    c.execute(f"UPDATE jobs SET {','.join(f'{k}=?' for k in cols)} WHERE job_id=?",
              [_enc(fields[k]) for k in cols] + [job_id])


def get_job(c, job_id: str) -> dict | None:
    r = c.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
    return dict(r) if r else None


def _latest_at_mem_clock(rows, mem_mhz: float | None) -> dict | None:
    """First of `rows` (newest first), or the first one measured at the given memory clock."""
    for r in map(dict, rows):
        if mem_mhz is None or (r["mem_mhz"] and same_mem_clock(r["mem_mhz"], mem_mhz)):
            return r
    return None


# References are stored and looked up per GPU, so timings from another card in this machine are never compared.

def latest_baseline(c, task: str, shape_key: str, mem_mhz: float | None = None, since: float = 0) -> dict | None:
    return _latest_at_mem_clock(
        c.execute("SELECT *, json_extract(result, '$.clock.mem') AS mem_mhz FROM baselines "
                  "WHERE gpu=? AND task=? AND shape_key=? AND measured_at>=? ORDER BY measured_at DESC",
                  (gpu.active().name, task, shape_key, since)), mem_mhz)


def latest_bandwidth(c, mem_mhz: float | None = None, since: float = 0) -> dict | None:
    return _latest_at_mem_clock(
        c.execute("SELECT * FROM bandwidth_probes WHERE gpu=? AND measured_at>=? ORDER BY measured_at DESC",
                  (gpu.active().name, since)), mem_mhz)


def add_baseline(c, job_id, task, shape_key, summ: dict, measured_at: float, result: dict):
    c.execute("INSERT INTO baselines (job_id, task, shape_key, median_ms, ci_lo_ms, ci_hi_ms, measured_at, result, gpu) "
              "VALUES (?,?,?,?,?,?,?,?,?)", (job_id, task, shape_key, summ["median"], summ["ci_lo"], summ["ci_hi"],
                                          measured_at, json.dumps(result, default=str), gpu.active().name))


def add_bandwidth(c, job_id, gbs, measured_at, read_gbs=None, mem_mhz=None):
    c.execute("INSERT INTO bandwidth_probes (job_id, gbs, measured_at, read_gbs, mem_mhz, gpu) VALUES (?,?,?,?,?,?)",
              (job_id, gbs, measured_at, read_gbs, mem_mhz, gpu.active().name))


def add_clock_samples(c, job_id, shape_key, samples: list[dict]):
    c.executemany("INSERT INTO clock_samples VALUES (?,?,?,?,?,?,?,?)",
                  [(job_id, shape_key, s.get("t"), s.get("sm"), s.get("mem"), s.get("temp"),
                    int(s["reasons"]) if s.get("reasons") is not None else None, s.get("util")) for s in samples])
