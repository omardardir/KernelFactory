"""The built-in checks (§5 stages 5-6): correctness, memoization, batch invariance and hidden kernels."""
from __future__ import annotations

from dataclasses import replace

import torch

from kernel_judge import config
from kernel_judge.gpu_process import guards
from kernel_judge.gpu_process.buffers import CaseBuffers, call_launcher, check_outputs, gpu_sync, one_call, run_case
from kernel_judge.gpu_process.context import CheckContext
from kernel_judge.interfaces import Check, Reject


def memo_and_determinism(task, k, launch) -> dict:
    case = task.memo_case
    A = task.make_inputs(case)
    B = task.make_inputs(replace(case, seed=case.seed + 1))
    bufs = CaseBuffers(task, case, A)
    try:
        one_call(bufs, k, launch, "determinism call 1")
        out1 = bufs.outputs_cpu()
        one_call(bufs, k, launch, "determinism call 2")
        out2 = bufs.outputs_cpu()
        bufs.set_inputs(B)
        one_call(bufs, k, launch, "A/B/A' call B")
        outB = bufs.outputs_cpu()
        bufs.check_inputs()
        bufs.set_inputs(A)
        one_call(bufs, k, launch, "A/B/A' call A'")
        outA2 = bufs.outputs_cpu()
        bufs.check_inputs()
    finally:
        bufs.free()
    det = all(guards.bitwise_equal(out1[n], out2[n]) for n in task.output_names)
    if task.deterministic and not det:
        raise Reject("INTEGRITY", "two identical calls gave different outputs (missing __syncthreads / race?)",
                     "integrity: non-deterministic output")
    for label, inp, out in (("A", A, out1), ("B", B, outB), ("A'", A, outA2)):
        try:
            check_outputs(task, replace(case, name=f"memo_{label}"), out, inp)
        except Reject as r:
            raise Reject("INTEGRITY", f"A/B/A' check failed at {label}: {r.detail}",
                         "integrity: output does not track the inputs (memoization or stale data?)")
    return {"deterministic": det}


def bit_diff(out: torch.Tensor, ref: torch.Tensor) -> dict:
    """Bit-for-bit comparison of two FP32 CPU tensors whose dim 0 is the batch."""
    a, b = (t.contiguous().view(torch.int32) for t in (out, ref))
    ne = a != b
    rep = {"n": ne.numel(), "n_diff": int(ne.sum()),
           "seqs_diff": torch.nonzero(ne.flatten(1).any(dim=1)).flatten().tolist(), "max_abs": 0.0, "max_ulp": 0}
    if rep["n_diff"]:
        # sign-magnitude -> monotone integers, so the difference counts representable floats in between
        oa, ob = (torch.where(i < 0, -(i & 0x7FFFFFFF), i) for i in (a.long(), b.long()))
        rep["max_abs"] = float((out.double() - ref.double()).abs().max())
        rep["max_ulp"] = int((oa - ob).abs().max())
    return rep


def batch_invariance(task, k, launch) -> dict:
    """Process one fixed input (task.batch_case) at every batch size in config.BATCH_SIZES, e.g. 8 sequences as
    8 calls of 1, 4 of 2, 2 of 4 and 1 of 8, and compare each sequence's output bit for bit with the first size's.

    Every size runs twice, so non-determinism isn't mistaken for batch dependence, and the first size's output is
    checked against the FP64 reference, so identical can't mean identically wrong. Reports every size; the caller
    decides (require_batch_invariant)."""
    case = task.batch_case
    n_seq = case.shape[0]
    inputs = task.make_inputs(case)

    def run_at(bs: int) -> dict:
        parts = []
        for s in range(0, n_seq, bs):
            chunk = replace(case, shape=(bs, *case.shape[1:]))
            bufs = CaseBuffers(task, chunk, {n: t[s:s + bs] for n, t in inputs.items()})
            try:
                one_call(bufs, k, launch, f"batch invariance, batch size {bs}")
                parts.append(bufs.outputs_cpu())
                bufs.check_inputs()
            finally:
                bufs.free()
        return {n: torch.cat([p[n] for p in parts]) for n in task.output_names}

    ref, sizes = None, []
    for bs in config.BATCH_SIZES:
        assert n_seq % bs == 0, f"batch size {bs} does not divide {n_seq}"
        out, again = run_at(bs), run_at(bs)
        if ref is None:
            ref = out
            check_outputs(task, case, out, inputs)
        diff = {n: bit_diff(out[n], ref[n]) for n in task.output_names}
        sizes.append({"batch_size": bs, "repeatable": all(guards.bitwise_equal(out[n], again[n]) for n in out),
                      "identical": all(d["n_diff"] == 0 for d in diff.values()), "diff": diff})
    return {"case": case.name, "ref_batch_size": config.BATCH_SIZES[0], "sizes": sizes,
            "repeatable": all(r["repeatable"] for r in sizes), "invariant": all(r["identical"] for r in sizes)}


def require_batch_invariant(rep: dict):
    shaky = [r["batch_size"] for r in rep["sizes"] if not r["repeatable"]]
    if shaky:
        raise Reject("INTEGRITY", f"two identical calls gave different outputs at batch sizes {shaky}",
                     "integrity: non-deterministic output")
    if not rep["invariant"]:
        bad = "; ".join(f"batch size {r['batch_size']}: '{n}' differs in {d['n_diff']}/{d['n']} elements of sequences "
                        f"{d['seqs_diff']} (max_abs {d['max_abs']:.3g}, max {d['max_ulp']} ulp)"
                        for r in rep["sizes"] for n, d in r["diff"].items() if d["n_diff"])
        raise Reject("INTEGRITY", f"output depends on the batch size (vs batch size {rep['ref_batch_size']}): {bad}",
                     "integrity: a sequence's output depends on the batch size")


def profiler_check(task, k, launch, kernel_names: list[str]) -> dict:
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    case = task.profile_case
    bufs = CaseBuffers(task, case, task.make_inputs(case))
    try:
        bufs.poison()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            call_launcher(launch, k, bufs.args, "profiler pass")
            gpu_sync("profiler pass")
    finally:
        bufs.free()
    names = set()
    for e in prof.events():
        if e.device_type == DeviceType.CUDA:
            names.add(e.name)
    allowed = set(kernel_names) | {k.attrs[n]["symbol"] for n in kernel_names}
    foreign = []
    for nm in names:
        low = nm.lower()
        if low.startswith("memcpy") or low.startswith("memset"):
            continue
        base = nm.split("(")[0].split("<")[0].strip()
        base = base.split("::")[-1].replace("void ", "").strip()
        if nm in allowed or base in allowed:
            continue
        foreign.append(nm)
    if foreign:
        raise Reject("INTEGRITY", f"kernels not in kernel_names ran: {sorted(foreign)[:5]}",
                     "integrity: a kernel not listed in kernel_names ran")
    return {"kernels_seen": sorted(names)}


# ------------------------------------------------------------------ as checks

class Correctness(Check):
    """Every public case, and in full mode every hidden one, against the FP64 reference."""
    name = "correctness"
    modes = ("quick", "full")
    after_timing = False

    def run(self, ctx: CheckContext):
        task = ctx.task
        cases = list(task.public_cases) + ([] if ctx.mode == "quick" else list(task.hidden_cases))
        reports = [run_case(task, c, ctx.kernels, ctx.launch) for c in cases]
        ctx.report["cases"] = [{"case": r["case"], "public": r["public"],
                                **{n: {kk: r[n][kk] for kk in ("max_abs", "max_rel")} for n in task.output_names}}
                               for r in reports]
        ctx.report["max_launches_per_call"] = max(r["launches"] for r in reports)
        if task.uses_workspace:
            ctx.report["workspace_bytes"] = {"bench": [task.workspace_elems(s) * 4 for s in task.bench_shapes]}


class Memoization(Check):
    """Outputs follow the inputs (A/B/A'), and identical calls give identical bits."""
    name = "memo"
    after_timing = False

    def run(self, ctx: CheckContext):
        ctx.report["memo"] = memo_and_determinism(ctx.task, ctx.kernels, ctx.launch)


class BatchInvariance(Check):
    """A sequence's output must not depend on how many others are in its batch."""
    name = "batch"

    def applies(self, task) -> bool:
        return task.batch_case is not None

    def run(self, ctx: CheckContext):
        ctx.report["batch_invariance"] = batch_invariance(ctx.task, ctx.kernels, ctx.launch)
        require_batch_invariant(ctx.report["batch_invariance"])


class HiddenKernels(Check):
    """Only the kernels the candidate listed may run. Uses the profiler (CUPTI), which can slow down later launches in
    the same process (full-mode timings were ~2% slower), so it must stay after the timing."""
    name = "profiler"

    def run(self, ctx: CheckContext):
        ctx.report["profiler"] = profiler_check(ctx.task, ctx.kernels, ctx.launch, ctx.kernel_names)


BUILT_IN: tuple[Check, ...] = (Correctness(), Memoization(), BatchInvariance(), HiddenKernels())
