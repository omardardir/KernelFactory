"""SwiGLU (SiLU-and-mul), FP32. Judge calibration task (§6). HIDDEN: cases, seeds, tolerances."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from kernel_judge.gpu_process.guards import Layout
from kernel_judge.tasks.base import Case, OutSpec, Task, sample

_LAYOUT_HINT = {"aligned": "", "x_off1": "misaligned input", "x_stride": "padded input row stride",
                "out_off1": "misaligned output"}


def _c(i, shape, layout, dist, size_hint=""):
    T, d = shape
    hints = [h for h in (_LAYOUT_HINT[layout], size_hint) if h]
    if d % 4 or T * d < 4096:
        hints.append("tail/odd size")
    if dist in ("extreme", "normal+100", "normalx20", "lognormal"):
        hints.append("value range")
    return Case(name=f"h{i:02d}_{T}x{d}_{layout}_{dist}", shape=shape, layout=layout, dist=dist,
                seed=7100 + 37 * i, hint=", ".join(hints) or "general")


class SwiGLU(Task):
    name = "swiglu"
    launcher_signature = ("x", "out")
    input_names = ("x",)
    output_names = ("out",)
    atol = 1e-4
    rtol = 1e-4
    deterministic = True
    bound = "memory"
    launcher_constants = {}

    public_cases = [
        Case("p0_4096x8192", (4096, 8192), "aligned", "normal", seed=11, public=True),
        Case("p1_4x128", (4, 128), "aligned", "normal", seed=12, public=True),
    ]
    hidden_cases = [
        _c(1, (1, 8192), "aligned", "normal"),
        _c(2, (1, 8192), "x_off1", "uniform"),
        _c(3, (3, 5), "aligned", "normal"),
        _c(4, (3, 5), "x_stride", "laplace"),
        _c(5, (3, 5), "out_off1", "extreme"),
        _c(6, (17, 4097), "aligned", "normal"),
        _c(7, (17, 4097), "x_off1", "lognormal"),
        _c(8, (17, 4097), "x_stride", "normal+100"),
        _c(9, (17, 4097), "out_off1", "normalx20"),
        _c(10, (257, 11008), "aligned", "uniform"),
        _c(11, (257, 11008), "x_off1", "normal"),
        _c(12, (257, 11008), "x_stride", "extreme"),
        _c(13, (257, 11008), "out_off1", "laplace"),
        _c(14, (2, 1), "aligned", "normal"),
        _c(15, (2, 1), "x_off1", "extreme"),
        _c(16, (2, 1), "x_stride", "uniform"),
        _c(17, (2, 1), "out_off1", "normal"),
        _c(18, (4096, 8192), "x_off1", "normal", "full size"),
        _c(19, (4096, 8192), "out_off1", "uniform", "full size"),
        _c(20, (1023, 8192), "x_stride", "laplace"),
        _c(21, (64, 256), "aligned", "normal+100"),
        _c(22, (64, 256), "aligned", "normalx20"),
        _c(23, (64, 256), "x_stride", "lognormal"),
        _c(24, (5, 1000), "out_off1", "extreme"),
    ]
    bench_shapes = [(4096, 8192)]
    shape_labels = ("T", "d")
    memo_case = Case("memo_257x11008", (257, 11008), "aligned", "normal", seed=9001)
    profile_case = Case("prof_64x256", (64, 256), "aligned", "normal", seed=9002)

    def make_inputs(self, case):
        T, d = case.shape
        g = torch.Generator().manual_seed(case.seed)
        return {"x": sample(case.dist, (T, 2 * d), g)}

    def input_layouts(self, case):
        return {"x": Layout(offset=1 if case.layout == "x_off1" else 0,
                            row_pad=3 if case.layout == "x_stride" else 0)}

    def alloc_outputs(self, case):
        T, d = case.shape
        return {"out": OutSpec((T, d), torch.float32, Layout(offset=1 if case.layout == "out_off1" else 0))}

    def reference(self, inputs64):
        x = inputs64["x"]
        d = x.shape[1] // 2
        a, b = x[:, :d], x[:, d:]
        return {"out": a / (1.0 + torch.exp(-a)) * b}

    def baseline(self, inputs, outputs):
        x = inputs["x"]
        d = x.shape[1] // 2
        torch.mul(F.silu(x[:, :d]), x[:, d:], out=outputs["out"])

    def cost(self, shape):
        T, d = shape
        return 5.0 * T * d, 12.0 * T * d


TASK = SwiGLU()
