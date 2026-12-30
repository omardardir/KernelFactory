"""Judge-wide settings. Thresholds marked (M5) get confirmed during calibration."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JUDGE_DIR = ROOT / "judge"
DATA_DIR = Path(os.environ.get("KF_DATA_DIR", ROOT / "data"))
ARTIFACTS_DIR = DATA_DIR / "artifacts"
DB_PATH = DATA_DIR / "judge.db"
CACHE_DIR = JUDGE_DIR / "cache"
PYTHON = str(ROOT / ".venv" / "Scripts" / "python.exe")

HOST = "127.0.0.1"
PORT = 8765

# --- hardware (MX450, probed 2026-12-07) ---
GPU_ARCH = "sm_75"
NUM_SMS = 14
WARP = 32
CORES = 896
MAX_THREADS_PER_BLOCK = 1024
SMEM_DEFAULT_LIMIT = 48 * 1024
SMEM_OPTIN_LIMIT = 64 * 1024
FALLBACK_COPY_BW_GBS = 47.9          # used until the first bandwidth probe lands (M5: 47.89 GB/s, CV 0.13%)
# Read-only traffic is faster than any read+write mix on this GDDR5 bus (no read/write turnarounds): a float4
# streaming reduction reads at 51.3 GB/s (M7, 2026-12-15). Tasks whose traffic is almost all reads
# (Task.traffic = "read", e.g. cross-entropy) use this limit; an honest single-pass kernel hit 104% of the copy limit.
FALLBACK_READ_BW_GBS = 51.3
FALLBACK_SM_CLOCK_MHZ = 1845
# Highest SM clock the card can run (max boost). The compute-bound speed-of-light rule uses
# max(this, highest logged clock): nvidia-smi samples every 100 ms, so a short timing window (quick mode: ~1
# sample) can miss the brief boosts to ~1800 MHz the power controller grants between capped ~1245 MHz stretches.
# sgemm_run1 job-0195 logged 1320 MHz while its trials ran partly boosted; a t_min from that clock can reject an
# honest kernel. The max boost clock never under-estimates, so REJECT/REVIEW can't fire on honest work.
MAX_SM_CLOCK_MHZ = 1845

# --- candidate limits ---
MAX_SOURCE_BYTES = 100 * 1024
MAX_LAUNCHER_BYTES = 20 * 1024
NVRTC_LOG_LIMIT = 4096

# --- timing (§7) ---
WARMUP = 10
# M5 finding (2026-12-07): the first ~0.2 s of sustained load runs memory-bound kernels 1-2.5% faster while
# the SM clock ramps from ~1000 to 1845 MHz; 10 back-to-back warm-up calls (~85 ms) didn't cover it, so a
# 10-trial quick run read ~2% faster than a 100-trial full run. Warm up for >= WARMUP calls AND this long:
WARMUP_MIN_S = 1.0
TRIALS_FULL = 100
# Same count as full: under the power cap single trials swing between boosted and capped clocks, and 10 of them could
# all land in one state (attention_S3_sonnet_r1 job-0447: 7.85 ms quick, 11.01 ms full on the same code).
TRIALS_QUICK = 100
TRIALS_SLOW = 10
SLOW_FACTOR = 10.0                   # first warmup > 10x baseline -> SLOW
RECHECK_FRACTION = 0.10
L2_FLUSH_BYTES = 32 * 1024 * 1024
TIMER_MISMATCH_HI = 1.5
CLOCK_SAMPLE_MS = 100
CLOCK_DROP_FRACTION = 0.9
COOLDOWN_S = 10.0
# The card runs its memory at one of several clocks and switches on its own: the MX450 sits at 3000 or 3500 MHz for
# minutes at a time (reads at ~43 or ~50 GB/s). Two timings are only comparable at the same memory clock, so clocks
# further apart than this fraction count as different.
MEM_CLOCK_TOL = 0.05
BASELINE_REMEASURE_MAX = 2           # tries at a baseline that matches the candidate's memory clock
# clocks_event_reasons bits that mean throttling we don't accept silently
BAD_THROTTLE_BITS = 0x8 | 0x20 | 0x40 | 0x80   # HW slowdown, SW thermal, HW thermal, HW power brake

# --- batch invariance (§5 stage 6h) ---
# Task.batch_case (one fixed input) is processed at each of these batch sizes; the outputs must match the first
# size's bit for bit. Every size must divide batch_case.shape[0].
BATCH_SIZES = (1, 2, 4, 8)

# --- plausibility (§5 stage 8) ---
# Confirmed by M5 calibration calib-20261207-094210 (10 rounds; see data/calibration/): the fastest positive
# control (vLLM-style, block per row) peaks at 0.998 of t_min in full mode, quick mode at 0.994, so
# REVIEW (> 1.0 x the speed limit) never fires on honest kernels and REJECT (> 1.11) has an 11% margin.
# Full-mode CI half-width <= 0.21% and run-to-run CV <= 0.27% (target < 1%); 0/30 runs CLOCK_UNSTABLE.
MEM_REJECT_SOL = 0.90                # t < 0.90 * t_min -> REJECT
COMPUTE_REJECT_SOL = 0.98
COMPUTE_REVIEW_PEAK = 0.85

# --- queue (§8) ---
MAX_QUEUED_PER_AGENT = 2
PREFLIGHT_WORKERS = 2
JOB_TIMEOUT_S = {"quick": 120, "full": 300, "baseline": 300}
BASELINE_REFRESH_S = 20 * 60
BASELINE_REFRESH_JOBS = 25
DEFAULT_WAIT_S = 50

# --- feedback policy (§5) ---
STRICT_HIDDEN_FEEDBACK = False       # True -> "hidden case failed" with no hint at all
