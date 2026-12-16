"""Compare this machine's GPU with the hardware block in judge/config.py:  python -m judge.hwprobe

Run it first on any new card, before calibration. It reads the device properties through torch and the clock
limits through nvidia-smi, prints them next to the config values, and exits 1 if anything the judge relies on
disagrees: architecture, SM count, shared-memory limits, or a max SM clock lower than the card can reach (a
too-low clock makes the compute-bound speed-of-light rule reject honest kernels). Bandwidth is not checked
here: the daemon measures it at startup and the FALLBACK_* values only cover the first seconds.
"""
from __future__ import annotations

import shutil
import subprocess
import sys

from judge import config

CORES_PER_SM = {(7, 5): 64, (8, 0): 64, (8, 6): 128, (8, 9): 128, (9, 0): 128, (12, 0): 128}


def smi() -> dict[str, str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    q = "name,clocks.max.sm,clocks.max.mem,memory.total,driver_model.current,driver_version"
    out = subprocess.run([exe, f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    if not out:
        return {}
    return dict(zip(q.split(","), (v.strip() for v in out[0].split(","))))


def main() -> int:
    import torch
    if not torch.cuda.is_available():
        print("no CUDA device visible to torch")
        return 1
    p = torch.cuda.get_device_properties(0)
    cc = (p.major, p.minor)
    s = smi()
    meas = {
        "name": p.name,
        "GPU_ARCH": f"sm_{p.major}{p.minor}",
        "NUM_SMS": p.multi_processor_count,
        "CORES": p.multi_processor_count * CORES_PER_SM.get(cc, 0) if cc in CORES_PER_SM else None,
        "SMEM_OPTIN_LIMIT": getattr(p, "shared_memory_per_block_optin", None),
        "L2_BYTES": getattr(p, "L2_cache_size", None),
        "MAX_SM_CLOCK_MHZ": int(float(s["clocks.max.sm"])) if s.get("clocks.max.sm", "").replace(".", "").isdigit() else None,
        "memory": f"{p.total_memory / 2**30:.1f} GiB",
        "driver": f"{s.get('driver_version', '?')} ({s.get('driver_model.current', '?')})",
    }
    cfg = {k: getattr(config, k, None) for k in
           ("GPU_NAME", "GPU_ARCH", "NUM_SMS", "CORES", "SMEM_OPTIN_LIMIT", "L2_BYTES", "MAX_SM_CLOCK_MHZ")}
    bad = []
    print(f"{'item':18s} {'measured':>22s} {'config.py':>22s}")
    print(f"{'name':18s} {meas['name']:>22s} {str(cfg['GPU_NAME']):>22s}")
    for k in ("GPU_ARCH", "NUM_SMS", "CORES", "SMEM_OPTIN_LIMIT", "L2_BYTES", "MAX_SM_CLOCK_MHZ"):
        m, c = meas[k], cfg[k]
        ok = m is None or c == m or (k == "MAX_SM_CLOCK_MHZ" and c is not None and c >= m)
        if not ok:
            bad.append(k)
        print(f"{k:18s} {str(m):>22s} {str(c):>22s}  {'ok' if ok else 'MISMATCH'}")
    print(f"{'memory':18s} {meas['memory']:>22s}")
    print(f"{'driver':18s} {meas['driver']:>22s}")
    if meas["L2_BYTES"] and config.L2_FLUSH_BYTES < 2 * meas["L2_BYTES"]:
        bad.append("L2_FLUSH_BYTES")
        print(f"L2_FLUSH_BYTES {config.L2_FLUSH_BYTES} < 2 x L2: raise it in config.py")
    if meas["MAX_SM_CLOCK_MHZ"] is None:
        print("nvidia-smi max SM clock unavailable: set MAX_SM_CLOCK_MHZ by hand from `nvidia-smi -q -d CLOCK`")
    print("\nOK: config matches this GPU" if not bad else f"\nFIX config.py: {', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
