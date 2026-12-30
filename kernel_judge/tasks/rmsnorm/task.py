"""RMSNorm, out-of-place, FP32 (§6, M9). HIDDEN: cases, seeds, tolerances."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from kernel_judge.gpu_process.guards import Layout
from kernel_judge.tasks.base import Case, OutSpec, Task, sample

EPS = 1e-6
_LAYOUTS = {"aligned": {}, "x_off1": {"x": Layout(offset=1)}, "x_stride": {"x": Layout(row_pad=3)},
            "out_off1": {"out": Layout(offset=1)}, "w_off1": {"w": Layout(offset=1)},
            "all_off1": {"x": Layout(offset=1), "w": Layout(offset=1), "out": Layout(offset=1)}}
_LAYOUT_HINT = {"aligned": "", "x_off1": "misaligned input", "x_stride": "padded input row stride",
                "out_off1": "misaligned output", "w_off1": "misaligned weight", "all_off1": "misaligned pointers"}
_SCALE = {"": 1.0, "x1e3": 1e3, "x1e-3": 1e-3}


def _c(i, shape, layout="aligned", dist="normal", variant="", extra=""):
    R, H = shape
    hints = [h for h in (_LAYOUT_HINT[layout], extra) if h]
    if H % 4 or R * H < 4096:
        hints.append("tail/odd size")
    if variant:
        hints.append("row scale (eps placement)" if variant == "x1e-3" else "row scale")
    if dist in ("normal+100", "normalx20", "lognormal"):
        hints.append("value range")
    return Case(name=f"h{i:02d}_{R}x{H}_{layout}_{dist}{'_' + variant if variant else ''}", shape=shape,
                layout=layout, dist=dist, seed=4100 + 23 * i, hint=", ".join(hints) or "general", variant=variant)


class RMSNorm(Task):
    name = "rmsnorm"
    launcher_signature = ("x", "w", "out")
    input_names = ("x", "w")
    output_names = ("out",)
    atol = 1e-4
    rtol = 1e-4
    deterministic = True
    bound = "memory"
    baseline_label = "F.rms_norm"
    launcher_constants = {"EPS": EPS}

    public_cases = [
        Case("p0_8192x4096", (8192, 4096), "aligned", "normal", seed=51, public=True),
        Case("p1_4x128", (4, 128), "aligned", "normal", seed=52, public=True),
    ]
    hidden_cases = [
        _c(1, (5, 5120), "aligned", "normal"),
        _c(2, (3, 4097), "x_off1", "uniform"),
        _c(3, (1, 64), "aligned", "normal", extra="R=1"),
        _c(4, (17, 32768), "x_stride", "normal", extra="long rows"),
        _c(5, (64, 4096), "aligned", "normal", "x1e-3"),
        _c(6, (64, 4096), "out_off1", "normal", "x1e3"),
        _c(7, (33, 5120), "w_off1", "laplace", "x1e-3"),
        _c(8, (257, 4097), "all_off1", "normal"),
        _c(9, (1023, 4096), "x_stride", "lognormal", extra="odd row count"),
        _c(10, (8192, 4096), "x_off1", "uniform", extra="full size"),
        _c(11, (7, 1), "aligned", "normal", extra="H=1"),
        _c(12, (100, 1000), "aligned", "normal+100"),
        _c(13, (100, 1000), "out_off1", "normalx20", "x1e-3"),
        _c(14, (2, 100000), "aligned", "normal", extra="very long rows"),
    ]
    bench_shapes = [(8192, 4096)]
    shape_labels = ("R", "H")
    memo_case = Case("memo_512x4096", (512, 4096), "aligned", "normal", seed=9401)
    profile_case = Case("prof_16x1000", (16, 1000), "aligned", "normal", seed=9402)

    def make_inputs(self, case):
        R, H = case.shape
        g = torch.Generator().manual_seed(case.seed)
        x = sample(case.dist, (R, H), g) * _SCALE[case.variant]
        w = torch.randn(H, generator=g) * 0.5 + 1.0          # random weight, never all ones
        return {"x": x, "w": w}

    def input_layouts(self, case):
        lay = _LAYOUTS[case.layout]
        return {"x": lay.get("x", Layout()), "w": lay.get("w", Layout())}

    def alloc_outputs(self, case):
        return {"out": OutSpec(tuple(case.shape), torch.float32, _LAYOUTS[case.layout].get("out", Layout()))}

    def reference(self, inputs64):
        x, w = inputs64["x"], inputs64["w"]
        return {"out": x / torch.sqrt((x * x).mean(-1, keepdim=True) + EPS) * w}

    def baseline(self, inputs, outputs):
        x = inputs["x"]
        return {"out": F.rms_norm(x, (x.shape[-1],), inputs["w"], EPS)}

    def cost(self, shape):
        R, H = shape
        return 4.0 * R * H, 4.0 * (2 * R * H + H)


TASK = RMSNorm()
