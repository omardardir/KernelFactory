"""Judge-wide settings. Thresholds marked (M5) get confirmed during calibration."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JUDGE_DIR = ROOT / "judge"
DATA_DIR = Path(os.environ.get("KF_DATA_DIR", ROOT / "data"))
ARTIFACTS_DIR = DATA_DIR / "artifacts"
DB_PATH = DATA_DIR / "judge.db"
CACHE_DIR = JUDGE_DIR / "cache"
# On Linux/WSL the venv lives outside the repo, so runners use the interpreter the judge was started with.
PYTHON = str(ROOT / ".venv" / "Scripts" / "python.exe") if os.name == "nt" else sys.executable

HOST = "127.0.0.1"
PORT = 8765

# --- hardware (RTX 3050 Laptop GPU: GA107, 35-80 W TGP depending on the laptop and the charger) ---
# Checked with `python -m judge.hwprobe`. MAX_SM_CLOCK_MHZ must be >= `nvidia-smi --query-gpu=clocks.max.sm`;
# too low rejects honest kernels.
GPU_NAME = "NVIDIA GeForce RTX 3050 Laptop GPU"
GPU_ARCH = "sm_86"
NUM_SMS = 16
WARP = 32
CORES = 2048
MAX_THREADS_PER_BLOCK = 1024
SMEM_DEFAULT_LIMIT = 48 * 1024
SMEM_OPTIN_LIMIT = 99 * 1024
L2_BYTES = 1536 * 1024
FALLBACK_COPY_BW_GBS = 183.8         # calib-20261216-232308 (WSL2); used until the first bandwidth probe lands
FALLBACK_READ_BW_GBS = 187.0
FALLBACK_SM_CLOCK_MHZ = 1740         # nominal boost, top of the laptop range 1057-1740: "% of nominal peak" reports
MAX_SM_CLOCK_MHZ = 2100              # speed-of-light clock: nvidia-smi clocks.max.sm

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
TRIALS_QUICK = 10
TRIALS_SLOW = 10
SLOW_FACTOR = 10.0                   # first warmup > 10x baseline -> SLOW
RECHECK_FRACTION = 0.10
L2_FLUSH_BYTES = 32 * 1024 * 1024
TIMER_MISMATCH_HI = 1.5
CLOCK_SAMPLE_MS = 100
CLOCK_DROP_FRACTION = 0.9
COOLDOWN_S = 10.0
# clocks_event_reasons bits that mean throttling we don't accept silently
BAD_THROTTLE_BITS = 0x8 | 0x20 | 0x40 | 0x80   # HW slowdown, SW thermal, HW thermal, HW power brake

# --- plausibility (§5 stage 8) ---
# The positive controls' expected speedup ranges (tests/suites.py) were measured on the MX450. On any other
# card the GPU self-test still checks verdicts, flags and the speed limit, but only reports the speedups.
SPEEDUP_RANGES_CALIBRATED = False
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
