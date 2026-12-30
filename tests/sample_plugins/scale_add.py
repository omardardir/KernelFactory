"""A task that lives outside the package, as a user would write it."""
import torch
from helper import SCALE

from kernel_judge import Case, OutSpec, Task, sample


class ScaleAdd(Task):
    """out[i] = 3 * x[i] + 1 for a 1-D tensor `x` of any length."""
    name = "scale_add"
    launcher_signature = ("x", "out")
    input_names = ("x",)
    output_names = ("out",)
    shape_labels = ("n",)
    public_cases = [Case("p0", (1000,), seed=1, public=True)]
    hidden_cases = [Case("h0", (4097,), seed=2, hint="tail"), Case("h1", (1 << 20,), dist="laplace", seed=3)]
    bench_shapes = [(1 << 26,)]

    def make_inputs(self, case):
        return {"x": sample(case.dist, case.shape, torch.Generator().manual_seed(case.seed))}

    def alloc_outputs(self, case):
        return {"out": OutSpec(case.shape)}

    def reference(self, inputs64):
        return {"out": SCALE * inputs64["x"] + 1}

    def baseline(self, inputs, outputs):
        torch.add(torch.mul(inputs["x"], SCALE, out=outputs["out"]), 1, out=outputs["out"])

    def cost(self, shape):
        return 2 * shape[0], 8 * shape[0]              # FLOPs, bytes


TASK = ScaleAdd()
