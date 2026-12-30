"""The verdict as text, for people and agents."""
from __future__ import annotations

import time

from kernel_judge import gpu


def _fmt_t(ts):
    return time.strftime("%H:%M", time.localtime(ts)) if ts else "?"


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
