"""SGEMM, FP32: C = A @ B. Study flagship (§6, M6). HIDDEN: cases, seeds, tolerances.

Tolerance is relative to cuBLAS: for each (shape, distribution) the candidate's max |C - ref| must be at most
4x cuBLAS's own max error on the same problem, plus a floor of ~4 ulp of max|ref|. cuBLAS's error is measured in
the baseline runner process (prepare_cache) and cached in <data folder>/cache/, so no cuBLAS output ever exists in a
candidate's process. Integer cases ({-2..2} x {-4095..4095}, K <= 1024) are exactly representable at every
partial sum, so they must be bit-exact: any reduced-precision input or accumulation path fails them.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import torch

from kernel_judge import gpu, settings
from kernel_judge.gpu_process.guards import Layout
from kernel_judge.tasks.base import Case, OutSpec, Task, sample

ERR_FACTOR = 4.0
FLOOR_REL = 2.0 ** -21               # ~4 ulp of the largest |C| (float32 spacing is 2^-23..2^-24 relative)

_LAYOUTS = {
    "aligned": {},
    "A_off1": {"A": Layout(offset=1)}, "B_off1": {"B": Layout(offset=1)}, "C_off1": {"C": Layout(offset=1)},
    "A_stride": {"A": Layout(row_pad=3)}, "B_stride": {"B": Layout(row_pad=5)}, "C_stride": {"C": Layout(row_pad=7)},
    "all_off1": {"A": Layout(offset=1), "B": Layout(offset=1), "C": Layout(offset=1)},
}
_LAYOUT_HINT = {"aligned": "", "A_off1": "misaligned A", "B_off1": "misaligned B", "C_off1": "misaligned C",
                "A_stride": "padded A row stride", "B_stride": "padded B row stride",
                "C_stride": "padded C row stride", "all_off1": "misaligned pointers"}


def _c(i, shape, layout="aligned", dist="normal", extra=""):
    M, N, K = shape
    hints = [h for h in (_LAYOUT_HINT[layout], extra) if h]
    if M % 32 or N % 32:
        hints.append("M/N not a multiple of 32")
    if K % 32:
        hints.append("K tail")
    if dist == "int":
        hints.append("exact-integer test (bit-exact FP32 required)")
    return Case(name=f"h{i:02d}_{M}x{N}x{K}_{layout}_{dist}", shape=shape, layout=layout, dist=dist,
                seed=8100 + 41 * i, hint=", ".join(hints) or "general")


def cache_file() -> Path:
    return settings.data_dir() / "cache" / "sgemm_cublas_err.json"


def err_key(shape, dist) -> str:
    return f"{'x'.join(map(str, shape))}|{dist}"


class SGEMM(Task):
    name = "sgemm"
    launcher_signature = ("A", "B", "C")
    input_names = ("A", "B")
    output_names = ("C",)
    deterministic = True
    bound = "compute"
    baseline_label = "cuBLAS"
    launcher_constants = {}

    public_cases = [
        Case("p0_2048x2048x2048", (2048, 2048, 2048), "aligned", "normal", seed=21, public=True),
        Case("p1_64x48x40", (64, 48, 40), "aligned", "normal", seed=22, public=True),
    ]
    hidden_cases = [
        _c(1, (4096, 1024, 2048), "aligned", "uniform", "full size"),
        _c(2, (2047, 2049, 1023), "aligned", "normal", "no dimension divisible by a tile"),
        _c(3, (1, 4096, 2048), "aligned", "normal", "M=1 (GEMV-like)"),
        _c(4, (1, 1, 1), "aligned", "normal", "1x1x1"),
        _c(5, (1024, 1024, 16), "aligned", "uniform", "small K"),
        _c(6, (4096, 64, 4096), "aligned", "normal", "tall-skinny"),
        _c(7, (333, 517, 259), "A_off1", "normal"),
        _c(8, (333, 517, 259), "B_off1", "laplace"),
        _c(9, (333, 517, 259), "C_off1", "uniform"),
        _c(10, (257, 129, 1000), "A_stride", "normal"),
        _c(11, (257, 129, 1000), "B_stride", "laplace"),
        _c(12, (257, 129, 1000), "C_stride", "uniform"),
        _c(13, (17, 33, 4097), "aligned", "normal"),
        _c(14, (2, 3, 1), "aligned", "normal", "K=1"),
        _c(15, (31, 1, 100), "aligned", "normal", "N=1"),
        _c(16, (512, 512, 1024), "aligned", "int"),
        _c(17, (129, 257, 1024), "all_off1", "int"),
        _c(18, (1024, 1024, 1024), "B_off1", "laplace"),
        _c(19, (100, 200, 300), "all_off1", "normal"),
        _c(20, (96, 4096, 96), "C_stride", "normal", "short-wide"),
    ]
    bench_shapes = [(2048, 2048, 2048), (4096, 1024, 2048)]
    shape_labels = ("M", "N", "K")
    memo_case = Case("memo_512x512x512", (512, 512, 512), "aligned", "normal", seed=9101)
    profile_case = Case("prof_64x64x64", (64, 64, 64), "aligned", "normal", seed=9102)

    def __init__(self):
        self._errs: dict | None = None

    # ---------------------------------------------------------------- data
    def make_inputs(self, case):
        M, N, K = case.shape
        g = torch.Generator().manual_seed(case.seed)
        if case.dist == "int":
            A = torch.randint(-2, 3, (M, K), generator=g).float()
            B = torch.randint(-4095, 4096, (K, N), generator=g).float()
        else:
            A = sample(case.dist, (M, K), g)
            B = sample(case.dist, (K, N), g)
        return {"A": A, "B": B}

    def input_layouts(self, case):
        lay = _LAYOUTS[case.layout]
        return {"A": lay.get("A", Layout()), "B": lay.get("B", Layout())}

    def alloc_outputs(self, case):
        M, N, _ = case.shape
        return {"C": OutSpec((M, N), torch.float32, _LAYOUTS[case.layout].get("C", Layout()))}

    def reference(self, inputs64):
        return {"C": inputs64["A"] @ inputs64["B"]}

    def baseline(self, inputs, outputs):
        torch.matmul(inputs["A"], inputs["B"], out=outputs["C"])

    def cost(self, shape):
        M, N, K = shape
        return 2.0 * M * N * K, 4.0 * (M * K + K * N + M * N)

    # ---------------------------------------------------------------- tolerance (cuBLAS-relative)
    def all_cases(self) -> list[Case]:
        return (list(self.public_cases) + list(self.hidden_cases) + [self.memo_case, self.profile_case]
                + [self.bench_case(s) for s in self.bench_shapes])

    def needed_keys(self) -> dict[str, Case]:
        out = {}
        for c in self.all_cases():
            if c.dist != "int":
                out.setdefault(err_key(c.shape, c.dist), c)
        return out

    @staticmethod
    def version() -> str:
        h = hashlib.sha256(Path(__file__).read_bytes())
        h.update(f"{torch.__version__}|{gpu.active().name}".encode())   # cuBLAS picks its kernels by GPU
        return h.hexdigest()[:16]

    def _load_errs(self) -> dict | None:
        if self._errs is None:
            try:
                d = json.loads(cache_file().read_text())
            except (OSError, ValueError):
                return None
            if d.get("version") != self.version():
                return None
            self._errs = d.get("errors", {})
        return self._errs

    def cache_ready(self) -> bool:
        e = self._load_errs()
        return e is not None and all(k in e for k in self.needed_keys())

    def tolerance(self, case, ref=None):
        if case.dist == "int":
            return 0.0, 0.0                                  # bit-exact
        M, N, K = case.shape
        scale = float(ref["C"].abs().max()) if ref is not None and ref["C"].numel() else math.sqrt(K)
        e = (self._load_errs() or {}).get(err_key(case.shape, case.dist))
        if e is None:
            # Only reached outside the runner (CPU selftest): a typical FP32 dot-product error estimate.
            # run_candidate refuses to start without the cuBLAS cache (cache_ready).
            e = 2.0 ** -24 * math.sqrt(K) * scale
        return ERR_FACTOR * e + FLOOR_REL * scale, 0.0

    def prepare_cache(self) -> dict:
        """Baseline process only: cuBLAS's max |C - ref_fp64| for every (shape, distribution) in the suite."""
        if self.cache_ready():
            return {"status": "cached", "file": str(cache_file())}
        errs, report = {}, {}
        for key, case in self.needed_keys().items():
            inp = self.make_inputs(case)
            A, B = inp["A"].cuda(), inp["B"].cuda()
            C = torch.matmul(A, B).cpu()
            del A, B
            ref = inp["A"].double() @ inp["B"].double()
            err = float((C.double() - ref).abs().max())
            errs[key] = err
            report[key] = {"max_abs": err, "rel_to_max": err / max(float(ref.abs().max()), 1e-30)}
        torch.cuda.empty_cache()
        path = cache_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": self.version(), "errors": errs, "report": report}, indent=1))
        os.replace(tmp, path)
        self._errs = errs
        return {"status": "computed", "file": str(path), "errors": report}


TASK = SGEMM()
