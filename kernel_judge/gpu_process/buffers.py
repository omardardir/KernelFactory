"""Calling a candidate and checking what it wrote: guarded buffers, launches, comparison with the reference."""
from __future__ import annotations

import torch

from kernel_judge import config
from kernel_judge.gpu_process import cuda_driver as cu
from kernel_judge.gpu_process import guards
from kernel_judge.gpu_process.launch_proxy import LaunchError
from kernel_judge.interfaces import Reject
from kernel_judge.tasks.base import Case


def _launch_reject(e: LaunchError | cu.CudaError, where: str) -> Reject:
    code = getattr(e, "code", None)
    if code == cu.CUDA_ERROR_LAUNCH_TIMEOUT:
        return Reject("TIMEOUT", f"{where}: kernel hit the watchdog ({e})")
    return Reject("LAUNCH", f"{where}: {e}")


def gpu_sync(where: str):
    rc = cu.lib().cuCtxSynchronize()
    if rc != 0:
        raise _launch_reject(cu.CudaError(rc, "cuCtxSynchronize"), where)


def call_launcher(launch, k, args, where: str):
    try:
        launch(k, *args)
    except LaunchError as e:
        raise _launch_reject(e, where)
    except RecursionError as e:
        raise Reject("LAUNCH", f"{where}: launcher raised RecursionError: {e}")
    except Exception as e:  # candidate's launcher code failed
        raise Reject("LAUNCH", f"{where}: launcher raised {type(e).__name__}: {e}")


def compare(out: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float) -> dict:
    """Element-wise |out-ref| <= atol + rtol*|ref| in FP64, chunked to bound host memory."""
    o = out.reshape(-1)
    r = ref.reshape(-1)
    n = o.numel()
    res = {"n": n, "n_bad": 0, "n_nan": 0, "max_abs": 0.0, "max_rel": 0.0, "first_bad": None}
    CH = 1 << 21
    for s in range(0, n, CH):
        oc = o[s:s + CH]
        rc = r[s:s + CH].double()
        diff = oc.double().sub_(rc).abs_()                # NaN where out (or ref) is NaN
        absr = rc.abs()
        ok = diff <= absr * rtol + atol
        nb = ok.numel() - int(ok.sum())
        if nb:                                             # slow path only when something is wrong
            onan, rnan = torch.isnan(oc), torch.isnan(rc)
            bad = ~ok & ~(onan & rnan)
            nb = int(bad.sum())
            res["n_nan"] += int((onan & ~rnan).sum())
            if nb and res["first_bad"] is None:
                res["first_bad"] = s + int(torch.nonzero(bad)[0])
            diff.nan_to_num_(nan=0.0, posinf=0.0)
        res["n_bad"] += nb
        res["max_abs"] = max(res["max_abs"], float(diff.max()))
        res["max_rel"] = max(res["max_rel"], float(diff.div_(absr.clamp_min_(1e-30)).max()))
    if res["first_bad"] is not None:
        idx = []
        rem = res["first_bad"]
        for dim in reversed(out.shape):
            idx.append(rem % dim)
            rem //= dim
        res["first_bad"] = list(reversed(idx))
    return res


class CaseBuffers:
    def __init__(self, task, case: Case, inputs: dict):
        self.task = task
        self.gin, self.exp = {}, {}
        for n, lay in task.input_layouts(case).items():
            self.gin[n], self.exp[n] = guards.upload_input(inputs[n], lay)
        self.gout = {n: guards.Guarded(s.shape, s.dtype, s.layout) for n, s in task.alloc_outputs(case).items()}
        # Scratch workspace (§4, M5b): float32, NaN-poisoned before every correctness call, guarded like an output.
        self.gws = (guards.Guarded((task.workspace_elems(case.shape),), torch.float32, guards.Layout())
                    if task.uses_workspace else None)
        self.args = [self._arg(n) for n in task.launcher_signature]

    def _arg(self, n):
        if n in self.gin:
            return self.gin[n].view
        if n in self.gout:
            return self.gout[n].view
        if n == "ws" and self.gws is not None:
            return self.gws.view
        raise KeyError(f"launcher argument {n!r} has no buffer")

    @property
    def workspace_bytes(self) -> int:
        return self.gws.total * 4 if self.gws is not None else 0

    def poison(self):
        for g in self.gout.values():
            g.poison_output()
        if self.gws is not None:
            self.gws.poison_output()

    def set_inputs(self, inputs: dict):
        for n, g in self.gin.items():
            g.view.copy_(inputs[n].to("cuda"))
            self.exp[n] = g.expected_backing_cpu(inputs[n])

    def outputs_cpu(self, check_guards=True) -> dict:
        out = {}
        for n, g in self.gout.items():
            b = g.backing.cpu()
            if check_guards:
                ok, nbad = g.guards_intact(b)
                if not ok:
                    raise Reject("INTEGRITY", f"out-of-bounds write: {nbad} guard/padding elements around '{n}' changed",
                                 "integrity: out-of-bounds write")
            out[n] = b.as_strided(g.shape, g.strides, g.start).clone()
        if check_guards and self.gws is not None:
            ok, nbad = self.gws.guards_intact()
            if not ok:
                raise Reject("INTEGRITY", f"out-of-bounds write: {nbad} guard elements around the workspace 'ws' changed",
                             "integrity: out-of-bounds write (workspace)")
        return out

    def check_inputs(self):
        for n, g in self.gin.items():
            ok, nbad = guards.input_unchanged(g, self.exp[n])
            if not ok:
                raise Reject("INTEGRITY", f"input '{n}' was modified ({nbad} elements incl. padding)",
                             "integrity: input modified")

    def free(self):
        # After a sticky CUDA error (e.g. misaligned address) every torch call fails; that must not
        # replace the candidate's LAUNCH verdict with an INFRA error from cleanup.
        for g in list(self.gin.values()) + list(self.gout.values()) + ([self.gws] if self.gws is not None else []):
            try:
                g.free_and_poison()
            except Exception:
                pass
        self.gin, self.gout, self.gws, self.args = {}, {}, None, []


def _public_or_hint(case: Case, detail: str) -> str:
    if case.public:
        return detail
    if config.STRICT_HIDDEN_FEEDBACK:
        return "hidden case failed"
    return f"hidden case failed: {case.hint}"


def to64(inputs: dict) -> dict:
    """FP64 copies of floating inputs for the CPU reference; integer inputs (e.g. labels) stay as they are."""
    return {n: (t.double() if t.is_floating_point() else t) for n, t in inputs.items()}


def check_outputs(task, case, out_cpu, inputs) -> dict:
    ref = task.reference(to64(inputs))
    atol, rtol = task.tolerance(case, ref)
    rep = {"case": case.name, "public": case.public}
    for n in task.output_names:
        c = compare(out_cpu[n], ref[n], atol, rtol)
        rep[n] = c
        if c["n_bad"]:
            detail = (f"case {case.name}: output '{n}' has {c['n_bad']}/{c['n']} bad elements "
                      f"({c['n_nan']} NaN = never written?), max_abs {c['max_abs']:.3g}, max_rel {c['max_rel']:.3g}, "
                      f"first bad index {c['first_bad']}")
            raise Reject("CORRECTNESS", detail, _public_or_hint(case, detail))
    extra = task.extra_checks(inputs, out_cpu, case)
    if extra:
        detail = f"case {case.name}: " + "; ".join(extra)
        raise Reject("CORRECTNESS", detail, _public_or_hint(case, detail))
    return rep


def one_call(bufs: CaseBuffers, k, launch, where: str) -> int:
    bufs.poison()
    torch.cuda.synchronize()
    k.reset_counters()
    call_launcher(launch, k, bufs.args, where)
    gpu_sync(where)
    if k.launches == 0:
        raise Reject("INTEGRITY", f"{where}: launch() did not launch any kernel", "integrity: no kernel launched")
    return k.launches


def run_case(task, case, k, launch) -> dict:
    inputs = task.make_inputs(case)
    bufs = CaseBuffers(task, case, inputs)
    try:
        try:
            launches = one_call(bufs, k, launch, f"case {case.name}")
            out = bufs.outputs_cpu()
            bufs.check_inputs()
        except Reject as r:
            if r.category in ("LAUNCH", "TIMEOUT") and not case.public:
                # keep the CUDA error name, hide the case
                err = r.detail.rsplit(": ", 1)[-1]
                r.public_detail = f"{_public_or_hint(case, '')} ({err})"
            raise
    finally:
        bufs.free()
    rep = check_outputs(task, case, out, inputs)        # FP64 CPU reference, after GPU buffers are poisoned
    rep["launches"] = launches
    return rep
