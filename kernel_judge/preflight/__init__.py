"""CPU-only preflight (§5 stages 2-3): field validation, static checks, NVRTC compile.

Runs in worker processes outside the GPU queue; never creates a CUDA context.
"""
from __future__ import annotations

import hashlib
import time

from kernel_judge import config, gpu, plugins, settings
from kernel_judge.preflight import nvrtc, source_rules
from kernel_judge.tasks.base import available_tasks, load_task

MODES = ("quick", "full")
_STR_FIELDS = {"run_id": 128, "agent_id": 128, "parent_id": 64, "idea": 1000}


def source_sha(cand: dict) -> str:
    h = hashlib.sha256()
    for key in ("task", "cuda_source", "launcher"):
        h.update(str(cand.get(key, "")).encode() + b"\0")
    h.update(repr(cand.get("kernel_names")).encode() + repr(cand.get("nvrtc_options")).encode())
    return h.hexdigest()


_NULLISH = {"", "null", "none", "nil", "undefined"}


def normalize(cand: dict) -> dict:
    """Clean optional fields agents commonly send as strings: parent_id "null"/"" -> None, etc."""
    cand = dict(cand)
    for f in ("parent_id", "idea", "run_id", "agent_id"):
        v = cand.get(f)
        if isinstance(v, str):
            v = v.strip()
            cand[f] = None if v.lower() in _NULLISH else v
    if cand.get("nvrtc_options") is None:
        cand["nvrtc_options"] = []
    return cand


def validate_fields(cand: dict) -> list[str]:
    errs = []
    if not isinstance(cand, dict):
        return ["candidate must be a JSON object"]
    if cand.get("task") not in available_tasks():
        errs.append(f"unknown task {cand.get('task')!r}; available: {available_tasks()}")
    if cand.get("mode", "full") not in MODES:
        errs.append(f"mode must be one of {MODES}")
    for f, n in _STR_FIELDS.items():
        v = cand.get(f)
        if v is not None and (not isinstance(v, str) or len(v) > n):
            errs.append(f"{f} must be a string of at most {n} characters")
    for f in ("cuda_source", "launcher"):
        if not isinstance(cand.get(f), str):
            errs.append(f"{f} must be a string")
    return errs


def start_worker(s: settings.Settings, g: gpu.Gpu):
    """Give a worker process the judge's settings and GPU."""
    settings.use(s)
    gpu.use(g)


def warm() -> bool:
    """Import everything and load NVRTC once, so the first real submission doesn't pay for it."""
    for t in available_tasks():
        load_task(t)
    nvrtc.version()
    return True


def run(cand: dict) -> dict:
    """Returns {ok, category?, detail?, compile_s, cubin?, lowered_names?, nvrtc_log}."""
    t0 = time.perf_counter()
    errs = validate_fields(cand)
    if errs:
        return {"ok": False, "category": "STATIC", "detail": "; ".join(errs), "preflight_s": time.perf_counter() - t0}
    task = load_task(cand["task"])
    errs = source_rules.check_all(cand, task)
    if errs:
        return {"ok": False, "category": "STATIC", "detail": "\n".join(errs[:20]),
                "preflight_s": time.perf_counter() - t0}
    t1 = time.perf_counter()
    r = plugins.compiler().compile(cand["cuda_source"], cand["kernel_names"], cand.get("nvrtc_options") or [])
    compile_s = time.perf_counter() - t1
    log = r.log[: config.NVRTC_LOG_LIMIT]
    if not r.ok:
        return {"ok": False, "category": "BUILD", "detail": f"{r.error}\n{log}".strip(), "nvrtc_log": log,
                "compile_s": compile_s, "preflight_s": time.perf_counter() - t0}
    return {"ok": True, "cubin": r.cubin, "lowered_names": r.lowered_names, "nvrtc_log": log,
            "compile_s": compile_s, "preflight_s": time.perf_counter() - t0}
