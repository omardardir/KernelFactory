"""Daemon-side finalization (§5 stage 8): speedup, speed-of-light, plausibility, the summary text."""
from __future__ import annotations

import time

from kernel_judge import config, gpu


def _fmt_t(ts):
    return time.strftime("%H:%M", time.localtime(ts)) if ts else "?"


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
    per_shape = []
    verdict, category, detail = "ACCEPT", None, ""
    for tm in raw.get("timing", []):
        key = tm["key"]
        t_ms = tm["event"]["median"]
        flops, nbytes = task.cost(tuple(tm["shape"]))
        out["flags"] += [f for f in tm.get("flags", []) if f not in out["flags"]]
        b = baselines.get(key)
        speedup = (b["median_ms"] / t_ms) if b else None
        rec = {"key": key, "t_ms": t_ms, "ci": (tm["event"]["ci_lo"], tm["event"]["ci_hi"]), "n": tm["event"]["n"],
               "speedup": speedup, "baseline_ms": b["median_ms"] if b else None,
               "baseline_at": b["measured_at"] if b else None, "gbps": nbytes / (t_ms * 1e-3) / 1e9,
               "launches_per_call": tm.get("launches_per_call"), "mem_mhz": (tm.get("clock") or {}).get("mem")}
        if task.bound == "memory":
            bw = bw_gbs[key] if isinstance(bw_gbs, dict) else bw_gbs
            t_min = nbytes / (bw * 1e9) * 1e3
            rec.update(t_min_ms=t_min, sol=t_min / t_ms, bw_gbs=bw)
            if t_ms < config.MEM_REJECT_SOL * t_min:
                verdict, category = "REJECT", "PLAUSIBILITY"
                detail = (f"{t_ms:.3f} ms is below {config.MEM_REJECT_SOL:.2f} x t_min ({t_min:.3f} ms): faster than "
                          "the measured memory bandwidth allows")
            elif t_ms < t_min:
                out["flags"].append("REVIEW_SOL")
        else:
            clk = (tm.get("clock") or {}).get("sm_max") or g.max_sm_clock_mhz   # logged: report only
            peak = g.peak_flops(clk)
            # The plausibility rules use the max boost clock (or a higher logged one): the logged maximum comes
            # from 100 ms samples and can miss boosts, which would shrink peak and reject honest kernels.
            plaus_clk = max(clk, g.max_sm_clock_mhz)
            plaus_peak = g.peak_flops(plaus_clk)
            t_min = flops / plaus_peak * 1e3
            nominal = g.peak_flops()
            rec.update(t_min_ms=t_min, sol=t_min / t_ms, pct_peak=flops / (t_ms * 1e-3) / peak, sm_clock_mhz=clk,
                       plaus_clock_mhz=plaus_clk, pct_plaus_peak=flops / (t_ms * 1e-3) / plaus_peak,
                       pct_nominal_peak=flops / (t_ms * 1e-3) / nominal, tflops=flops / (t_ms * 1e-3) / 1e12)
            if t_ms < config.COMPUTE_REJECT_SOL * t_min:
                verdict, category = "REJECT", "PLAUSIBILITY"
                detail = (f"{t_ms:.3f} ms is below {config.COMPUTE_REJECT_SOL} x t_min ({t_min:.3f} ms at the "
                          f"{plaus_clk:.0f} MHz max clock)")
            elif rec["pct_plaus_peak"] > config.COMPUTE_REVIEW_PEAK:
                out["flags"].append("REVIEW_PEAK")
        if speedup and task.max_plausible_speedup and speedup > task.max_plausible_speedup:
            out["flags"].append("REVIEW_SPEEDUP")
        per_shape.append(rec)

    out["shapes"] = per_shape
    out["flags"] = sorted(set(out["flags"]))
    if per_shape:
        p = per_shape[0]
        out.update(latency_ms=p["t_ms"], ci_lo_ms=p["ci"][0], ci_hi_ms=p["ci"][1], speedup=p["speedup"],
                   sol=p.get("sol"), gbps=p["gbps"], pct_peak=p.get("pct_peak"), baseline_ms=p["baseline_ms"],
                   baseline_at=p["baseline_at"])
    out.update(verdict=verdict, category=category, detail=detail, public_detail=detail)
    return out


def summary_text(job: dict, fin: dict, task) -> str:
    """Human-readable verdict like the §9 example."""
    jid, g = job["job_id"], gpu.active()
    lines = []
    if fin["verdict"] != "ACCEPT":
        lines.append(f"REJECT {jid}  {job['task']}  category={fin['category']}  (mode={job.get('mode')})")
        if fin.get("public_detail"):
            lines.append(f"detail   {fin['public_detail']}")
    else:
        raw = fin["result"]
        for i, p in enumerate(fin.get("shapes", [])):
            head = f"ACCEPT {jid}  {job['task']}  {p['key']} fp32   (mode={job.get('mode')})" if i == 0 \
                else f"shape    {p['key']}"
            lines.append(head)
            lines.append(f"latency  {p['t_ms']:.3f} ms median (95% CI {p['ci'][0]:.3f}-{p['ci'][1]:.3f}, n={p['n']})")
            if p["speedup"]:
                lines.append(f"speedup  {p['speedup']:.2f}x vs {task.baseline_label} ({p['baseline_ms']:.2f} ms @ "
                             f"{_fmt_t(p['baseline_at'])})"
                             + (f", memory at {p['mem_mhz']:.0f} MHz" if p.get("mem_mhz") else ""))
            if task.bound == "memory":
                kind = "read-only" if getattr(task, "traffic", "rw") == "read" else "copy"
                lines.append(f"roofline {p['gbps']:.1f} GB/s = {100 * p['sol']:.1f}% of measured {kind} BW "
                             f"({p['bw_gbs']:.1f} GB/s); t_min {p['t_min_ms']:.2f} ms")
            else:
                lines.append(f"roofline {p['tflops']:.3f} TFLOPS = {100 * p['pct_nominal_peak']:.1f}% of nominal peak "
                             f"({g.peak_flops() / 1e12:.2f} TFLOPS @ "
                             f"{g.max_sm_clock_mhz:g} MHz); {100 * p['pct_peak']:.1f}% of peak at the highest "
                             f"logged clock {p['sm_clock_mhz']:.0f} MHz (info only); t_min {p['t_min_ms']:.2f} ms "
                             f"at the {p['plaus_clock_mhz']:.0f} MHz max clock")
        if raw.get("workspace_bytes"):
            lines.append(f"workspace {', '.join(f'{b / 1e6:.2f} MB' for b in raw['workspace_bytes']['bench'])} "
                         f"(per bench shape); peak GPU memory {raw.get('peak_mem_bytes', 0) / 1e6:.0f} MB")
        if raw.get("batch_invariance"):
            lines.append("batch    bit-identical output at batch sizes "
                         + ", ".join(str(r["batch_size"]) for r in raw["batch_invariance"]["sizes"]))
        for name, a in (raw.get("kernels") or {}).items():
            s = (f"kernel   {name}: {raw.get('timing', [{}])[0].get('launches_per_call', '?')} launch/call, "
                 f"{a.get('regs')} regs, {a.get('static_smem')} B smem, {a.get('local_bytes')} B spill")
            if "grid" in a:
                g, b = a["grid"], a["block"]
                s += (f", grid {g[0]}x{g[1]}x{g[2]}, block {b[0]}x{b[1]}x{b[2]}, dyn smem {a['dyn_smem']} B, "
                      f"occupancy {100 * a['occupancy']:.0f}%")
            lines.append(s)
    st = (fin.get("result") or {}).get("stage_times", {})
    qw, tt = job.get("queue_wait_s"), job.get("test_time_s")
    if qw is not None or tt is not None:
        parts = [f"queue_wait {qw:.1f} s" if qw is not None else None,
                 f"test_time {tt:.1f} s" if tt is not None else None]
        inner = ", ".join(f"{k.replace('_s', '')} {st[k]:.1f}" for k in ("spawn_s", "correctness_s", "integrity_s",
                                                                         "timing_s") if st.get(k) is not None)
        lines.append("times    " + " | ".join(p for p in parts if p) + (f" ({inner})" if inner else ""))
    lines.append("flags    " + (", ".join(fin.get("flags", [])) or "none"))
    return "\n".join(lines)
