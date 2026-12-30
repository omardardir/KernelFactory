"""Row-wise softmax, long rows, FP32 (§6, M8). Uses the scratch workspace (§4, M5b). HIDDEN: cases, seeds."""
from __future__ import annotations

import torch

from kernel_judge.gpu_process.guards import Layout
from kernel_judge.tasks.base import Case, OutSpec, Task, sample

_LAYOUTS = {"aligned": {}, "x_off1": {"x": Layout(offset=1)}, "x_stride": {"x": Layout(row_pad=3)},
            "out_off1": {"out": Layout(offset=1)}}
_LAYOUT_HINT = {"aligned": "", "x_off1": "misaligned input", "x_stride": "padded input row stride",
                "out_off1": "misaligned output"}
ROW_SUM_TOL = 1e-5


def _c(i, shape, layout="aligned", dist="normal", variant="", extra=""):
    R, C = shape
    hints = [h for h in (_LAYOUT_HINT[layout], extra) if h]
    if C % 4 or R * C < 4096:
        hints.append("tail/odd size")
    if variant == "masked":
        hints.append("-inf entries (masking)")
    if dist in ("normal+100", "normalx20", "lognormal"):
        hints.append("value range")
    return Case(name=f"h{i:02d}_{R}x{C}_{layout}_{dist}{'_' + variant if variant else ''}", shape=shape,
                layout=layout, dist=dist, seed=5100 + 29 * i, hint=", ".join(hints) or "general", variant=variant)


def ws_elems(R: int, C: int) -> int:
    return 2 * R * max(1, -(-C // 32)) + 1024


class Softmax(Task):
    name = "softmax"
    launcher_signature = ("x", "out", "ws")
    input_names = ("x",)
    output_names = ("out",)
    # At C = 32768 every output is below ~1e-4, so atol = 1e-4 would pass an all-zeros kernel (§6).
    atol = 1e-7
    rtol = 1e-4
    deterministic = True
    bound = "memory"
    launcher_constants = {}

    public_cases = [
        Case("p0_1024x32768", (1024, 32768), "aligned", "normal", seed=41, public=True),
        Case("p1_4x100", (4, 100), "aligned", "normal", seed=42, public=True),
    ]
    hidden_cases = [
        _c(1, (8, 1000), "aligned", "normal"),
        _c(2, (4, 50257), "x_off1", "normal"),
        _c(3, (3, 1), "aligned", "normal", extra="C=1"),
        _c(4, (1, 32768), "out_off1", "uniform", extra="R=1"),
        _c(5, (8192, 4096), "aligned", "normal", extra="full size (short rows)"),
        _c(6, (64, 4096), "aligned", "normal", "masked"),
        _c(7, (16, 32768), "x_stride", "laplace", "masked"),
        _c(8, (32, 2048), "aligned", "normal+100"),
        _c(9, (32, 2048), "out_off1", "laplace"),
        _c(10, (32, 2048), "x_off1", "lognormal"),
        _c(11, (128, 1000), "aligned", "normalx20"),
        _c(12, (5, 65536), "aligned", "normal", extra="row larger than 64K elements"),
        _c(13, (1024, 32768), "x_stride", "uniform", extra="full size"),
        _c(14, (7, 31), "aligned", "normal", "masked"),
        _c(15, (300, 3000), "out_off1", "normalx20", "masked"),
        _c(16, (2, 100000), "x_off1", "normal+100"),
    ]
    bench_shapes = [(1024, 32768)]
    shape_labels = ("R", "C")
    memo_case = Case("memo_256x8192", (256, 8192), "aligned", "normal", seed=9301)
    profile_case = Case("prof_8x1000", (8, 1000), "aligned", "normal", seed=9302)

    def workspace_bytes(self, shape):
        R, C = shape
        return 4 * ws_elems(R, C)

    def selftest_skip(self, case):
        return case.shape[1] == 1                  # C = 1: every output is exactly 1

    def make_inputs(self, case):
        R, C = case.shape
        g = torch.Generator().manual_seed(case.seed)
        x = sample(case.dist, (R, C), g)
        if case.variant == "masked":
            m = torch.rand((R, C), generator=g) < 0.3
            if R > 1:
                m[1, :] = True                      # one row with a single finite entry -> output exactly 1
            m[:, 0] = False                         # every row keeps >= 1 finite entry
            x = x.masked_fill(m, float("-inf"))
        return {"x": x}

    def input_layouts(self, case):
        return {"x": _LAYOUTS[case.layout].get("x", Layout())}

    def alloc_outputs(self, case):
        return {"out": OutSpec(tuple(case.shape), torch.float32, _LAYOUTS[case.layout].get("out", Layout()))}

    def reference(self, inputs64):
        return {"out": torch.softmax(inputs64["x"], dim=-1)}

    def baseline(self, inputs, outputs):
        return {"out": torch.softmax(inputs["x"], dim=-1)}

    def cost(self, shape):
        R, C = shape
        return 4.0 * R * C, 8.0 * R * C

    def extra_checks(self, inputs, outputs, case):
        s = outputs["out"].double().sum(-1)
        dev = float((s - 1).abs().max()) if s.numel() else 0.0
        if not dev <= ROW_SUM_TOL:                  # also catches NaN
            return [f"row sums deviate from 1 by up to {dev:.3g} (limit {ROW_SUM_TOL})"]
        return []


TASK = Softmax()
