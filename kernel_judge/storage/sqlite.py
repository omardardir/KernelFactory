"""The default store: SQLite (WAL) for jobs, baselines, bandwidth probes and clock samples (§8), and a folder of files
per job next to it."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from kernel_judge import gpu, settings
from kernel_judge.gpu_process.clocks import same_mem_clock
from kernel_judge.interfaces import Store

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


def _encode(v):
    return json.dumps(v, default=str) if isinstance(v, (dict, list)) else v


def _latest_at_mem_clock(rows, mem_mhz: float | None) -> dict | None:
    """First of `rows` (newest first), or the first one measured at the given memory clock."""
    for r in map(dict, rows):
        if mem_mhz is None or (r["mem_mhz"] and same_mem_clock(r["mem_mhz"], mem_mhz)):
            return r
    return None


class SqliteStore(Store):
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or settings.data_dir() / "judge.db").resolve()
        self._local = threading.local()        # one connection per thread
        self._new_id = threading.Lock()
        self._columns = {r["name"] for r in self._c.execute("PRAGMA table_info(jobs)")}

    @property
    def _c(self) -> sqlite3.Connection:
        c = getattr(self._local, "connection", None)
        if c is None:
            c = self._local.connection = self._connect()
        return c

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(str(self.path), timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)
        # Databases from before M7, before memory clocks were matched, and before more than one GPU was supported.
        for table, column in (("bandwidth_probes", "read_gbs REAL"), ("bandwidth_probes", "mem_mhz REAL"),
                              ("bandwidth_probes", "gpu TEXT"), ("baselines", "gpu TEXT")):
            if column.split()[0] not in {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}:
                c.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
        return c

    # ---------------------------------------------------------------- jobs
    def new_job(self, fields: dict) -> str:
        c = self._c
        with self._new_id:
            c.execute("BEGIN IMMEDIATE")
            try:
                seq = c.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM jobs").fetchone()[0]
                row = {**fields, "job_id": f"job-{seq:04d}", "seq": seq}
                cols = [k for k in row if k in self._columns]
                c.execute(f"INSERT INTO jobs ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                          [_encode(row[k]) for k in cols])
                c.execute("COMMIT")
            except BaseException:
                c.execute("ROLLBACK")
                raise
        return row["job_id"]

    def update_job(self, job_id: str, **fields):
        cols = [k for k in fields if k in self._columns]
        if cols:
            self._c.execute(f"UPDATE jobs SET {','.join(f'{k}=?' for k in cols)} WHERE job_id=?",
                            [_encode(fields[k]) for k in cols] + [job_id])

    def job(self, job_id: str) -> dict | None:
        r = self._c.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        return dict(r) if r else None

    def jobs(self, run_id: str, kind: str | None = None) -> list[dict]:
        return [dict(r) for r in self._c.execute("SELECT * FROM jobs WHERE run_id=? AND (? IS NULL OR kind=?) "
                                                 "ORDER BY seq", (run_id, kind, kind))]

    def leaderboard(self, run_id: str, agent_id: str | None, accepted_only: bool, limit: int) -> list[dict]:
        order = "AND verdict='ACCEPT' ORDER BY (mode='full') DESC, latency_ms ASC" if accepted_only else "ORDER BY seq DESC"
        return [dict(r) for r in self._c.execute(
            "SELECT * FROM jobs WHERE run_id=? AND kind='candidate' AND status='done' AND (? IS NULL OR agent_id=?) "
            f"{order} LIMIT ?", (run_id, agent_id, agent_id, limit))]

    def recent(self, field_name: str, n: int) -> list[float]:
        if field_name not in self._columns:
            raise ValueError(f"jobs have no field {field_name!r}")
        return [r[0] for r in self._c.execute(f"SELECT {field_name} FROM jobs WHERE {field_name} IS NOT NULL "
                                              "ORDER BY finished_at DESC LIMIT ?", (n,))]

    def fail_unfinished(self, reason: str) -> int:
        return self._c.execute("UPDATE jobs SET status='done', verdict='REJECT', category='INFRA', public_detail=?, "
                               "detail=? WHERE status IN ('preflight_ok','queued','running')",
                               (reason, reason)).rowcount

    def folder(self, job_id: str) -> Path:
        d = self.path.parent / "artifacts" / job_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ---------------------------------------------------------------- measurements, kept per GPU
    def add_baseline(self, job_id, task, shape_key, summary, measured_at, result):
        self._c.execute(
            "INSERT INTO baselines (job_id, task, shape_key, median_ms, ci_lo_ms, ci_hi_ms, measured_at, result, gpu) "
            "VALUES (?,?,?,?,?,?,?,?,?)", (job_id, task, shape_key, summary["median"], summary["ci_lo"],
                                          summary["ci_hi"], measured_at, json.dumps(result, default=str),
                                          gpu.active().name))

    def latest_baseline(self, task, shape_key, mem_mhz=None, since=0):
        return _latest_at_mem_clock(
            self._c.execute("SELECT *, json_extract(result, '$.clock.mem') AS mem_mhz FROM baselines WHERE gpu=? "
                            "AND task=? AND shape_key=? AND measured_at>=? ORDER BY measured_at DESC",
                            (gpu.active().name, task, shape_key, since)), mem_mhz)

    def add_bandwidth(self, job_id, gbs, measured_at, read_gbs=None, mem_mhz=None):
        self._c.execute("INSERT INTO bandwidth_probes (job_id, gbs, measured_at, read_gbs, mem_mhz, gpu) "
                        "VALUES (?,?,?,?,?,?)", (job_id, gbs, measured_at, read_gbs, mem_mhz, gpu.active().name))

    def latest_bandwidth(self, mem_mhz=None, since=0):
        return _latest_at_mem_clock(
            self._c.execute("SELECT * FROM bandwidth_probes WHERE gpu=? AND measured_at>=? ORDER BY measured_at DESC",
                            (gpu.active().name, since)), mem_mhz)

    def add_clock_samples(self, job_id, shape_key, samples):
        self._c.executemany("INSERT INTO clock_samples VALUES (?,?,?,?,?,?,?,?)",
                            [(job_id, shape_key, s.get("t"), s.get("sm"), s.get("mem"), s.get("temp"),
                              int(s["reasons"]) if s.get("reasons") is not None else None, s.get("util"))
                             for s in samples])
