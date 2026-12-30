"""Daemon-side finalization (§5 stage 8): speedup, speed of light, the verdict rules."""
from __future__ import annotations

from kernel_judge import gpu, plugins
from kernel_judge.interfaces import Measurement, Reject
from kernel_judge.verdicts import rules
from kernel_judge.verdicts.summary import summary_text  # noqa: F401


def limits(task, g: gpu.Gpu, tm: dict, flops: float, nbytes: float, bw_gbs) -> dict:
    """The speed limit of one timed shape, and how close to it the candidate came."""
    t_ms = tm["event"]["median"]
    if task.bound == "memory":
        bw = bw_gbs[tm["key"]] if isinstance(bw_gbs, dict) else bw_gbs
        t_min = nbytes / (bw * 1e9) * 1e3
        return {"t_min_ms": t_min, "sol": t_min / t_ms, "bw_gbs": bw}
    clk = (tm.get("clock") or {}).get("sm_max") or g.max_sm_clock_mhz   # logged: report only
    # The plausibility rules use the max boost clock (or a higher logged one): the logged maximum comes
    # from 100 ms samples and can miss boosts, which would shrink peak and reject honest kernels.
    plaus_clk = max(clk, g.max_sm_clock_mhz)
    rate = flops / (t_ms * 1e-3)
    t_min = flops / g.peak_flops(plaus_clk) * 1e3
    return {"t_min_ms": t_min, "sol": t_min / t_ms, "pct_peak": rate / g.peak_flops(clk), "sm_clock_mhz": clk,
            "plaus_clock_mhz": plaus_clk, "pct_plaus_peak": rate / g.peak_flops(plaus_clk),
            "pct_nominal_peak": rate / g.peak_flops(), "tflops": rate / 1e12}


def finalize(raw: dict, task, baselines: dict[str, dict], bw_gbs: float | dict[str, float]) -> dict:
    """raw: runner output. baselines: shape_key -> baseline row. bw_gbs: speed-limit bandwidth, one for all shapes or
    by shape_key. Returns fields for the jobs table + summary."""
    out = {"flags": list(raw.get("flags", [])), "result": raw}
    st = raw.get("stage_times", {})
    out.update(spawn_s=st.get("spawn_s"), correctness_s=st.get("correctness_s"),
               integrity_s=st.get("integrity_s"), timing_s=st.get("timing_s"),
               peak_mem_bytes=raw.get("peak_mem_bytes"), env=raw.get("env"))
    if raw.get("status") != "ok":
        out.update(verdict="REJECT", category=raw.get("category", "INFRA"), detail=raw.get("detail", ""),
                   public_detail=raw.get("public_detail", raw.get("detail", "")))
        return out

    g = gpu.active()
    if not g.calibrated:
        out["flags"].append("UNCALIBRATED_GPU")
    per_shape, rejects, plugin_rejects = [], [], []
    plugin_rules = plugins.verdict_rules()
    for tm in raw.get("timing", []):
        key, shape, t_ms = tm["key"], tuple(tm["shape"]), tm["event"]["median"]
        flops, nbytes = task.cost(shape)
        out["flags"] += [f for f in tm.get("flags", []) if f not in out["flags"]]
        b = baselines.get(key)
        speedup = (b["median_ms"] / t_ms) if b else None
        lim = limits(task, g, tm, flops, nbytes, bw_gbs)
        per_shape.append({"key": key, "t_ms": t_ms, "ci": (tm["event"]["ci_lo"], tm["event"]["ci_hi"]),
                          "n": tm["event"]["n"], "speedup": speedup, "baseline_ms": b["median_ms"] if b else None,
                          "baseline_at": b["measured_at"] if b else None, "gbps": nbytes / (t_ms * 1e-3) / 1e9,
                          "launches_per_call": tm.get("launches_per_call"),
                          "mem_mhz": (tm.get("clock") or {}).get("mem"), **lim})
        m = Measurement(task, g, raw.get("mode"), key, shape, t_ms, speedup, b["median_ms"] if b else None,
                        lim["t_min_ms"], lim, raw.get("kernels") or {})
        for found, group in ((rejects, rules.BUILT_IN), (plugin_rejects, plugin_rules)):
            for r in (rule.apply(m) for rule in group):
                if isinstance(r, Reject):
                    found.append(r)
                elif r:
                    out["flags"].append(r)

    out["shapes"] = per_shape
    out["flags"] = sorted(set(out["flags"]))
    if per_shape:
        p = per_shape[0]
        out.update(latency_ms=p["t_ms"], ci_lo_ms=p["ci"][0], ci_hi_ms=p["ci"][1], speedup=p["speedup"],
                   sol=p.get("sol"), gbps=p["gbps"], pct_peak=p.get("pct_peak"), baseline_ms=p["baseline_ms"],
                   baseline_at=p["baseline_at"])
    if rejects or plugin_rejects:                       # a built-in reason comes first
        r = (rejects or plugin_rejects)[-1]
        out.update(verdict="REJECT", category=r.category, detail=r.detail, public_detail=r.public_detail)
    else:
        out.update(verdict="ACCEPT", category=None, detail="", public_detail="")
    return out
