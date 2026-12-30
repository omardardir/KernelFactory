"""An example task that lives outside the judge: a GELU with a residual connection, fused into one kernel.

PyTorch runs it as two operations with a temporary tensor between them, so a fused kernel moves less memory.
Kernel authors must not see this file: it holds the hidden cases.
"""
import torch

from kernel_judge import Case, Layout, OutSpec, Task, sample


class ResidualGelu(Task):
    """`out[i] = x[i] + gelu(y[i])` for 1-D tensors of any length `n >= 1`.

    `gelu(v) = 0.5 * v * (1 + erf(v / sqrt(2)))`, the exact form and not the tanh approximation. All tensors are
    contiguous, but their pointers are only guaranteed to be 4-byte aligned."""     # shown to kernel authors

    name = "residual_gelu"
    launcher_signature = ("x", "y", "out")     # launch(k, x, y, out)
    input_names = ("x", "y")
    output_names = ("out",)
    shape_labels = ("n",)
    baseline_label = "eager PyTorch"

    # |out - ref| <= atol + rtol * |ref|, against the FP64 reference below
    atol = 1e-5
    rtol = 1e-5

    public_cases = [Case("p0", (1 << 20,), seed=1, public=True), Case("p1", (4096,), seed=2, public=True)]
    # When a hidden case fails, kernel authors see only its hint.
    hidden_cases = [
        Case("h0", (1001,), seed=3, hint="odd length"),
        Case("h1", (7,), seed=4, hint="very short input"),
        Case("h2", (1 << 20,), dist="normalx20", seed=5, hint="value range"),
        Case("h3", (65537,), layout="offset", dist="laplace", seed=6, hint="misaligned pointers"),
    ]
    bench_shapes = [(1 << 24,)]                # timed; aim for a baseline of 5 to 15 ms

    def make_inputs(self, case):
        gen = torch.Generator().manual_seed(case.seed)
        return {n: sample(case.dist, case.shape, gen) for n in self.input_names}

    def input_layouts(self, case):
        return {n: Layout(offset=1 if case.layout == "offset" else 0) for n in self.input_names}

    def alloc_outputs(self, case):
        return {"out": OutSpec(case.shape)}

    def reference(self, inputs64):             # the same inputs in FP64, on the CPU
        return {"out": inputs64["x"] + torch.nn.functional.gelu(inputs64["y"])}

    def baseline(self, inputs, outputs):       # what kernels are compared with; timed
        torch.add(inputs["x"], torch.nn.functional.gelu(inputs["y"]), out=outputs["out"])

    def cost(self, shape):                     # (FLOPs, bytes) no kernel can avoid: read x and y, write out
        n = shape[0]
        return 20 * n, 12 * n


TASK = ResidualGelu()
