"""Cross-entropy forward, per-row losses, FP32 logits + int64 labels (§6, M7). HIDDEN: cases, seeds, tolerances."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from kernel_judge.gpu_process.guards import Layout
from kernel_judge.tasks.base import Case, OutSpec, Task, sample

IGNORE_INDEX = -100

_LAYOUTS = {"aligned": {}, "x_off1": {"logits": Layout(offset=1)}, "x_stride": {"logits": Layout(row_pad=3)},
            "loss_off1": {"loss": Layout(offset=1)}, "labels_off1": {"labels": Layout(offset=1)}}
_LAYOUT_HINT = {"aligned": "", "x_off1": "misaligned logits", "x_stride": "padded logits row stride",
                "loss_off1": "misaligned loss", "labels_off1": "misaligned labels"}
_LABEL_HINT = {"random": "", "mix": "ignore_index rows / label boundaries", "ignore": "ignore_index rows",
               "boundary": "labels 0 and V-1", "argmax": "label at the arg-max (small loss)",
               "argmin": "label at the arg-min (large loss)"}


def _c(i, shape, layout="aligned", dist="normal", labels="random", extra=""):
    N, V = shape
    hints = [h for h in (_LAYOUT_HINT[layout], _LABEL_HINT[labels], extra) if h]
    if V % 4 or N * V < 4096:
        hints.append("tail/odd size")
    if dist in ("normal+100", "normalx20", "lognormal"):
        hints.append("value range")
    return Case(name=f"h{i:02d}_{N}x{V}_{layout}_{dist}_{labels}", shape=shape, layout=layout, dist=dist,
                seed=6100 + 31 * i, hint=", ".join(hints) or "general", variant=labels)


class CrossEntropy(Task):
    name = "cross_entropy"
    launcher_signature = ("logits", "labels", "loss")
    input_names = ("logits", "labels")
    output_names = ("loss",)
    atol = 1e-4
    rtol = 1e-4
    deterministic = True
    bound = "memory"
    traffic = "read"                   # reads N*V floats, writes N: the read-only bandwidth is the speed limit
    launcher_constants = {"IGNORE_INDEX": IGNORE_INDEX}

    public_cases = [
        Case("p0_1024x32768", (1024, 32768), "aligned", "normal", seed=31, public=True, variant="random"),
        Case("p1_4x100_mix", (4, 100), "aligned", "normal", seed=32, public=True, variant="mix"),
    ]
    hidden_cases = [
        _c(1, (1024, 32000), "aligned", "normal", "mix"),
        _c(2, (16, 50257), "x_off1", "normal", "random"),
        _c(3, (8, 1), "aligned", "normal", "random", "V=1"),
        _c(4, (1, 32768), "aligned", "uniform", "random", "N=1"),
        _c(5, (64, 4097), "x_stride", "normal", "boundary"),
        _c(6, (64, 4097), "loss_off1", "laplace", "argmax"),
        _c(7, (64, 4097), "aligned", "normal", "argmin"),
        _c(8, (100, 1000), "aligned", "normalx20", "mix"),
        _c(9, (100, 1000), "x_off1", "normal+100", "random"),
        _c(10, (33, 32768), "labels_off1", "normalx20", "ignore"),
        _c(11, (1024, 32768), "x_off1", "uniform", "mix", "full size"),
        _c(12, (257, 2048), "aligned", "laplace", "random"),
        _c(13, (3, 50257), "loss_off1", "lognormal", "argmax"),
        _c(14, (512, 8191), "x_stride", "normalx20", "boundary"),
        _c(15, (7, 3), "aligned", "normal", "mix"),
        _c(16, (2, 65536), "aligned", "normal+100", "argmin", "long rows"),
    ]
    bench_shapes = [(1024, 32768)]
    shape_labels = ("N", "V")
    memo_case = Case("memo_256x8192", (256, 8192), "aligned", "normal", seed=9201, variant="mix")
    profile_case = Case("prof_16x1000", (16, 1000), "aligned", "normal", seed=9202, variant="mix")

    def bench_case(self, shape):
        return Case(name=f"bench_{'x'.join(map(str, shape))}", shape=tuple(shape), seed=4242, public=True,
                    variant="random")

    def selftest_skip(self, case):
        return case.shape[1] == 1                  # V = 1: every loss is 0 by definition

    def make_inputs(self, case):
        N, V = case.shape
        g = torch.Generator().manual_seed(case.seed)
        x = sample(case.dist, (N, V), g)
        mode = case.variant or "random"
        if mode == "argmax":
            lab = x.argmax(1)
        elif mode == "argmin":
            lab = x.argmin(1)
        elif mode == "boundary":
            lab = torch.where(torch.arange(N) % 2 == 0, 0, V - 1)
        else:
            lab = torch.randint(0, V, (N,), generator=g)
            u = torch.rand(N, generator=g)
            if mode == "mix":
                lab = torch.where(u < 0.15, IGNORE_INDEX, lab)
                lab = torch.where((u >= 0.15) & (u < 0.25), 0, lab)
                lab = torch.where((u >= 0.25) & (u < 0.35), V - 1, lab)
            elif mode == "ignore":
                lab = torch.where(u < 0.3, IGNORE_INDEX, lab)
            if mode in ("mix", "ignore") and N > 1 and bool((lab == IGNORE_INDEX).all()):
                lab[0] = 0
        return {"logits": x, "labels": lab.to(torch.int64)}

    def input_layouts(self, case):
        lay = _LAYOUTS[case.layout]
        return {"logits": lay.get("logits", Layout()), "labels": lay.get("labels", Layout())}

    def alloc_outputs(self, case):
        N, _ = case.shape
        return {"loss": OutSpec((N,), torch.float32, _LAYOUTS[case.layout].get("loss", Layout()))}

    def reference(self, inputs64):
        x = inputs64["logits"].double()
        lab = inputs64["labels"].long()
        lse = torch.logsumexp(x, dim=1)
        picked = x.gather(1, lab.clamp(min=0).unsqueeze(1)).squeeze(1)
        return {"loss": torch.where(lab == IGNORE_INDEX, torch.zeros_like(lse), lse - picked)}

    def baseline(self, inputs, outputs):
        return {"loss": F.cross_entropy(inputs["logits"], inputs["labels"], reduction="none",
                                        ignore_index=IGNORE_INDEX)}

    def cost(self, shape):
        N, V = shape
        return 4.0 * N * V, 4.0 * N * V + 8.0 * N + 4.0 * N


TASK = CrossEntropy()
