"""M5 calibration:  kernel-judge calibrate [--rounds 10]

Runs `rounds` interleaved rounds of: eager baseline (+ bandwidth probe), G1, G2, G4 in full mode, and G4 in
quick mode. Every job is a fresh runner process through the normal judge path and is recorded in the DB
under run_id calib-<timestamp>. Then it checks the M5 criteria and the config.py thresholds:

  - 95% CI half-width < 1% of the median for every full-mode timing
  - run-to-run spread of the medians (does the judge give the same answer twice?)
  - clock behaviour (CLOCK_UNSTABLE / RETIMED rates, SM clock range)
  - highest observed fraction of the speed limit vs the REVIEW (1.0) and REJECT (0.9 x t_min) rules
  - speedups vs the task's REVIEW cap
  - quick vs full agreement, per-job overhead

Writes data/calibration/<run_id>.json and .md. Needs the GPU to itself: stop the daemon first.
"""
from __future__ import annotations

import argparse
import json
import math
import time

from kernel_judge import config, gpu, integrity, jobs, settings
from kernel_judge.controls.candidates import GOOD
from kernel_judge.interfaces import Store
from kernel_judge.judge import Judge
from kernel_judge.stats import median
from kernel_judge.tasks.base import load_task

SERIES = [("G1_naive_fused", "full"), ("G2_vllm_act_and_mul", "full"), ("G4_float4_streaming", "full"),
          ("G4_float4_streaming", "quick")]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _cv(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return None
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) / m


def run_baseline_job(store: Store, run_id: str, task: str) -> dict:
    now = time.time()
    job_id = store.new_job({"kind": "baseline", "task": task, "mode": "baseline", "run_id": run_id,
                            "agent_id": "calibration", "submitted_at": now, "enqueued_at": now,
                            "status": "queued", "judge_manifest_sha": integrity.manifest_sha()})
    raw = jobs.execute_baseline(store, job_id, task)
    j = store.job(job_id)
    b = raw.get("baselines", [{}])[0]
    ev = b.get("event", {})
    return {"job_id": job_id, "ok": raw.get("status") == "ok", "median_ms": ev.get("median"),
            "ci_half_pct": _half_pct(ev), "bandwidth": raw.get("bandwidth"), "clock": b.get("clock"),
            "test_time_s": j["test_time_s"], "spawn_s": j["spawn_s"]}


def _half_pct(ev: dict):
    if not ev or not ev.get("median"):
        return None
    return 100 * (ev["ci_hi"] - ev["ci_lo"]) / 2 / ev["median"]


def run_candidate_job(judge: Judge, run_id: str, name: str, mode: str) -> dict:
    cand = dict(GOOD[name][0], run_id=run_id, agent_id="calibration", mode=mode, idea=f"calibration {name}")
    j = judge.run(cand).job
    raw = json.loads(j["result"]) if isinstance(j.get("result"), str) else (j.get("result") or {})
    tm = (raw.get("timing") or [{}])[0]
    st = raw.get("stage_times", {})
    return {"job_id": j["job_id"], "verdict": j["verdict"], "category": j["category"],
            "median_ms": j["latency_ms"], "ci_half_pct": _half_pct(tm.get("event", {})), "sol": j["sol"],
            "speedup": j["speedup"], "flags": json.loads(j["flags"]) if j.get("flags") else [],
            "clock": tm.get("clock"), "test_time_s": j["test_time_s"], "spawn_s": st.get("spawn_s"),
            "correctness_s": st.get("correctness_s"), "integrity_s": st.get("integrity_s"),
            "timing_s": st.get("timing_s"), "wall_over_event": (tm.get("wall", {}).get("median") or 0)
            / (tm.get("event", {}).get("median") or 1)}


def summarize_series(rows: list[dict]) -> dict:
    meds = [r["median_ms"] for r in rows]
    flags = {}
    for r in rows:
        for f in r.get("flags", []):
            flags[f] = flags.get(f, 0) + 1
    sm = [r["clock"].get("sm_median") for r in rows if r.get("clock")]
    return {"n": len(rows), "verdicts": sorted({r.get("verdict", "ACCEPT" if r.get("ok") else "FAIL") for r in rows}),
            "median_of_medians_ms": median([m for m in meds if m]) if any(meds) else None,
            "min_ms": min((m for m in meds if m), default=None), "max_ms": max((m for m in meds if m), default=None),
            "run_to_run_cv_pct": (100 * _cv(meds)) if _cv(meds) is not None else None,
            "ci_half_pct_mean": _mean([r["ci_half_pct"] for r in rows]),
            "ci_half_pct_max": max((r["ci_half_pct"] for r in rows if r["ci_half_pct"] is not None), default=None),
            "sol_min": min((r["sol"] for r in rows if r.get("sol")), default=None),
            "sol_max": max((r["sol"] for r in rows if r.get("sol")), default=None),
            "speedup_max": max((r["speedup"] for r in rows if r.get("speedup")), default=None),
            "flags": flags, "sm_clock_median_range": [min(sm), max(sm)] if sm else None,
            "test_time_s_mean": _mean([r["test_time_s"] for r in rows]),
            "spawn_s_mean": _mean([r["spawn_s"] for r in rows]),
            "correctness_s_mean": _mean([r.get("correctness_s") for r in rows]),
            "integrity_s_mean": _mean([r.get("integrity_s") for r in rows]),
            "timing_s_mean": _mean([r.get("timing_s") for r in rows])}


def checks(report: dict, task) -> list[dict]:
    S = report["series"]
    out = []

    def add(name, ok, value, rule):
        out.append({"check": name, "pass": bool(ok), "value": value, "rule": rule})

    full = [k for k in S if k.endswith(":full")] + ["eager"]
    worst_ci = max(S[k]["ci_half_pct_max"] for k in full if S[k]["ci_half_pct_max"] is not None)
    add("CI half-width (full mode + eager)", worst_ci < 1.0, f"worst {worst_ci:.3f}% of median", "< 1% (M5)")
    worst_cv = max((S[k]["run_to_run_cv_pct"] for k in full if S[k]["run_to_run_cv_pct"] is not None), default=None)
    if worst_cv is not None:
        add("run-to-run spread of medians", worst_cv < 1.0, f"worst CV {worst_cv:.3f}%",
            "< 1% (fresh process each run)")
    sol_max = max(S[k]["sol_max"] for k in S if k != "eager" and S[k]["sol_max"])
    add("no positive control above the speed limit (full mode)",
        max(S[k]["sol_max"] for k in S if k.endswith(":full")) <= 1.0,
        f"max full-mode SoL {max(S[k]['sol_max'] for k in S if k.endswith(':full')):.4f}", "<= 1.0 (else REVIEW_SOL fires)")
    add("REJECT threshold leaves margin", sol_max < 1 / config.MEM_REJECT_SOL - 0.05,
        f"max SoL any mode {sol_max:.4f}; reject above {1 / config.MEM_REJECT_SOL:.3f}",
        f"max SoL < 1/{config.MEM_REJECT_SOL} - 0.05")
    sp = max(S[k]["speedup_max"] for k in S if k != "eager" and S[k]["speedup_max"])
    if task.max_plausible_speedup:
        add("speedups below the REVIEW cap", sp < task.max_plausible_speedup, f"max {sp:.3f}x",
            f"< {task.max_plausible_speedup}x")
    unstable = sum(S[k]["flags"].get("CLOCK_UNSTABLE", 0) for k in S if k.endswith(":full"))
    nfull = sum(S[k]["n"] for k in S if k.endswith(":full"))
    add("clock stable in full mode", unstable == 0, f"{unstable}/{nfull} runs CLOCK_UNSTABLE", "0")
    q, f = S.get("G4_float4_streaming:quick"), S.get("G4_float4_streaming:full")
    if q and f and q["median_of_medians_ms"] and f["median_of_medians_ms"]:
        gap = 100 * (q["median_of_medians_ms"] / f["median_of_medians_ms"] - 1)
        add("quick agrees with full", abs(gap) < 2.0, f"quick/full - 1 = {gap:+.2f}%", "|gap| < 2%")
    rej = [k for k in S if k != "eager" and S[k]["verdicts"] != ["ACCEPT"]]
    add("every positive control accepted", not rej, rej or "all ACCEPT", "all ACCEPT")
    return out


def to_markdown(rep: dict) -> str:
    L = [f"# Calibration {rep['run_id']}", "",
         f"{rep['gpu']['name']}, GPU profile {rep['gpu']['profile'] or 'none'}.", "",
         f"{rep['rounds']} interleaved rounds, {time.strftime('%Y-%m-%d %H:%M', time.localtime(rep['started']))}, "
         f"{rep['elapsed_s'] / 60:.1f} min. Every job ran in a fresh process through the normal judge path.", "",
         "## Checks", "", "| Check | Result | Value | Rule |", "|---|---|---|---|"]
    for c in rep["checks"]:
        L.append(f"| {c['check']} | {'PASS' if c['pass'] else '**FAIL**'} | {c['value']} | {c['rule']} |")
    L += ["", "## Series", "",
          "| Series | n | median of medians (ms) | min-max (ms) | run-to-run CV | CI half-width mean / max "
          "| SoL min-max | max speedup | flags | test time (s) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in rep["series"].items():
        def f(v, fmt):
            return format(v, fmt) if v is not None else "-"
        L.append(f"| {k} | {s['n']} | {f(s['median_of_medians_ms'], '.3f')} | {f(s['min_ms'], '.3f')}-"
                 f"{f(s['max_ms'], '.3f')} | {f(s['run_to_run_cv_pct'], '.3f')}% | {f(s['ci_half_pct_mean'], '.3f')}% / "
                 f"{f(s['ci_half_pct_max'], '.3f')}% | {f(s['sol_min'], '.4f')}-{f(s['sol_max'], '.4f')} | "
                 f"{f(s['speedup_max'], '.3f')} | {s['flags'] or '-'} | {f(s['test_time_s_mean'], '.1f')} |")
    bw = rep["bandwidth"]
    L += ["", "## Bandwidth probe (speed-limit denominator)", "",
          f"- torch copy_: {bw['torch_copy_gbs']['mean']:.2f} GB/s (CV {bw['torch_copy_gbs']['cv_pct']:.3f}%)",
          f"- float4 streaming copy: {bw['stream_copy_gbs']['mean']:.2f} GB/s (CV {bw['stream_copy_gbs']['cv_pct']:.3f}%)",
          f"- float4 c = a + b (2 reads : 1 write): {bw['add2_gbs']['mean']:.2f} GB/s (CV {bw['add2_gbs']['cv_pct']:.3f}%)",
          f"- used for t_min: {bw['used_gbs']['mean']:.2f} GB/s", "",
          "## Per-job overhead (full mode, mean seconds)", "",
          "| Series | spawn | correctness | integrity | timing | test time |", "|---|---|---|---|---|---|"]
    for k, s in rep["series"].items():
        if k == "eager":
            continue
        L.append(f"| {k} | {s['spawn_s_mean']:.1f} | {s['correctness_s_mean']:.1f} | {s['integrity_s_mean']:.1f} | "
                 f"{s['timing_s_mean']:.1f} | {s['test_time_s_mean']:.1f} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--task", default="swiglu")
    a = ap.parse_args(argv)
    task = load_task(a.task)
    judge = Judge()
    run_id = time.strftime("calib-%Y%m%d-%H%M%S")
    t0 = time.time()
    rows = {"eager": []}
    for name, mode in SERIES:
        rows[f"{name}:{mode}"] = []
    for r in range(a.rounds):
        b = run_baseline_job(judge.store, run_id, a.task)
        rows["eager"].append(b)
        line = [f"round {r + 1}/{a.rounds}: eager {b['median_ms']:.3f} ms, BW {b['bandwidth']['gbs']:.2f} GB/s"]
        for name, mode in SERIES:
            x = run_candidate_job(judge, run_id, name, mode)
            rows[f"{name}:{mode}"].append(x)
            line.append(f"{name.split('_')[0]}/{mode} {x['verdict']} {x['median_ms'] or 0:.3f} ms sol {x['sol'] or 0:.3f}")
        print(" | ".join(line), flush=True)
    series = {k: summarize_series(v) for k, v in rows.items()}
    bws = [b["bandwidth"] for b in rows["eager"] if b.get("bandwidth")]

    def bwstat(key):
        xs = [x.get(key) for x in bws if x.get(key)]
        return {"mean": _mean(xs), "cv_pct": 100 * (_cv(xs) or 0), "values": xs}

    rep = {"run_id": run_id, "gpu": gpu.active().to_dict(), "rounds": a.rounds, "started": t0, "elapsed_s": time.time() - t0,
           "series": series, "rows": rows,
           "bandwidth": {"torch_copy_gbs": bwstat("torch_copy_gbs"), "stream_copy_gbs": bwstat("stream_copy_gbs"), "add2_gbs": bwstat("add2_gbs"),
                         "used_gbs": bwstat("gbs")},
           "config": {"MEM_REJECT_SOL": config.MEM_REJECT_SOL, "TRIALS_FULL": config.TRIALS_FULL,
                      "TRIALS_QUICK": config.TRIALS_QUICK, "WARMUP": config.WARMUP,
                      "CLOCK_DROP_FRACTION": config.CLOCK_DROP_FRACTION,
                      "max_plausible_speedup": task.max_plausible_speedup}}
    rep["checks"] = checks(rep, task)
    out = settings.data_dir() / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run_id}.json").write_text(json.dumps(rep, indent=1, default=str))
    md = to_markdown(rep)
    (out / f"{run_id}.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"wrote {out / (run_id + '.md')}")
    return 0 if all(x["pass"] for x in rep["checks"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
