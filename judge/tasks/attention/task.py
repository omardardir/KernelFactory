"""Causal multi-head attention forward, FP32. HIDDEN: cases, seeds, tolerances.

o = softmax(q @ k^T / sqrt(d) + causal mask) @ v per (batch, head), with PyTorch's top-left causal alignment
(query i sees keys 0..i, also when Nq != Nk). Baseline: F.scaled_dot_product_attention(is_causal=True), which
runs the memory-efficient (CUTLASS) backend in FP32. Compute-bound: the speed of light counts only the
unmasked (query, key) pairs, so skipping fully masked blocks is honest work, not a plausibility violation.

Case shape: (B, H, Nq, Nk, d).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from judge.guards import Layout
from judge.tasks.base import Case, OutSpec, Task, sample

BHND_AS_BNHD = (0, 2, 1, 3)
_LAYOUTS = {
    "aligned": {},
    "q_off1": {"Q": Layout(offset=1)},
    "kv_off1": {"K": Layout(offset=1), "V": Layout(offset=1)},
    "o_off1": {"O": Layout(offset=1)},
    "strided": {"Q": Layout(row_pad=3), "K": Layout(row_pad=5), "V": Layout(row_pad=7), "O": Layout(row_pad=1)},
    "bnhd": {n: Layout(perm=BHND_AS_BNHD) for n in ("Q", "K", "V", "O")},
    "bnhd_off1": {n: Layout(offset=1, perm=BHND_AS_BNHD) for n in ("Q", "K", "V", "O")},
}
_LAYOUT_HINT = {"aligned": "", "q_off1": "misaligned Q", "kv_off1": "misaligned K/V", "o_off1": "misaligned O",
                "strided": "padded row strides", "bnhd": "[B, N, H, d] memory order (use all strides)",
                "bnhd_off1": "[B, N, H, d] memory order + misaligned pointers"}

# Tolerance: |o - ref| <= kappa * (ATOL_REL * rms(ref) + RTOL * |ref|) against the FP64 reference, where
# kappa = max(1, rms(Q) * rms(K)) grows with the score magnitude: an FP32 score's rounding error scales with
# |q||k|, and large scores (the "sharp"/"offset" cases) amplify it through exp. MX450 calibration (2026-12-16):
# SDPA, a CPU FP32 implementation and the four good controls (naive, tiled, fast-math, split-KV) reach at most
# ~0.05 of this bound; TF32 emulation (Q, K, V, P rounded to 10 mantissa bits) exceeds it 2.5-90x on every case
# (>= 10x on all but N=1), a bit-trick exp 230x+.
RTOL = 1e-4
ATOL_REL = 1e-4

SHARP_Q = 40.0          # "sharp": q x 40 -> near one-hot softmax rows, scores above exp's FP32 range
OFFSET_K = 30.0         # "offset": every key gets the same added vector -> per-row score offsets of +-100


def _c(i, shape, layout="aligned", dist="normal", variant="", extra=""):
    B, H, Nq, Nk, d = shape
    hints = [h for h in (_LAYOUT_HINT[layout], extra) if h]
    if Nq % 64 or Nk % 64:
        hints.append("sequence length not a multiple of 64")
    if d != 64:
        hints.append(f"head dim {d}")
    if Nq != Nk:
        hints.append("Nq != Nk (top-left causal alignment)")
    if variant:
        hints.append({"sharp": "large scores (subtract the running max)",
                      "offset": "large per-row score offsets (subtract the running max)"}[variant])
    if dist != "normal":
        hints.append("value distribution")
    return Case(name=f"h{i:02d}_{'x'.join(map(str, shape))}_{layout}_{dist}{'_' + variant if variant else ''}",
                shape=shape, layout=layout, dist=dist, seed=7300 + 37 * i, hint=", ".join(hints) or "general",
                variant=variant)


def ws_elems(B: int, H: int, Nq: int, d: int) -> int:
    return 4 * B * H * Nq * (d + 2) + 1024


def causal_pairs(Nq: int, Nk: int) -> int:
    """Number of (query, key) pairs with key <= query (top-left alignment)."""
    if Nq <= Nk:
        return Nq * (Nq + 1) // 2
    return Nk * (Nk + 1) // 2 + (Nq - Nk) * Nk


def attention_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Causal attention in the inputs' dtype on the CPU, chunked over (batch, head) to bound memory."""
    B, H, Nq, d = q.shape
    Nk = k.shape[2]
    scale = 1.0 / math.sqrt(d)
    keep = torch.ones(Nq, Nk, dtype=torch.bool).tril()
    qf, kf, vf = (t.reshape(B * H, t.shape[2], d) for t in (q, k, v))
    out = torch.empty(B * H, Nq, d, dtype=q.dtype)
    step = max(1, (1 << 24) // max(1, Nq * Nk))
    for s in range(0, B * H, step):
        e = min(B * H, s + step)
        S = torch.matmul(qf[s:e], kf[s:e].transpose(1, 2)) * scale
        S.masked_fill_(~keep, float("-inf"))
        out[s:e] = torch.matmul(torch.softmax(S, dim=-1), vf[s:e])
    return out.reshape(B, H, Nq, d)


class Attention(Task):
    name = "attention"
    launcher_signature = ("Q", "K", "V", "O", "ws")
    input_names = ("Q", "K", "V")
    output_names = ("O",)
    deterministic = True
    bound = "compute"
    baseline_label = "SDPA"
    # MX450 (2026-12-16): SDPA 19.45 ms (fmha_cutlassF_f32_aligned_64x64_rf_sm75) = 27% of nominal peak; t_min
    # 5.20 ms at 1845 MHz. The REVIEW_PEAK rule fires above 85% of peak, i.e. ~3.2x over SDPA.
    max_plausible_speedup = 3.2
    launcher_constants = {}

    public_cases = [
        Case("p0_4x8x2048x2048x64", (4, 8, 2048, 2048, 64), "aligned", "normal", seed=61, public=True),
        Case("p1_1x2x100x100x64", (1, 2, 100, 100, 64), "aligned", "normal", seed=62, public=True),
    ]
    hidden_cases = [
        _c(1, (2, 4, 1000, 1000, 64), "aligned", "normal"),
        _c(2, (1, 3, 1, 1, 64), "aligned", "normal", extra="N=1"),
        _c(3, (3, 2, 17, 17, 64), "aligned", "uniform"),
        _c(4, (1, 4, 777, 777, 128), "aligned", "normal"),
        _c(5, (2, 2, 513, 513, 32), "aligned", "laplace"),
        _c(6, (1, 2, 300, 300, 80), "aligned", "normal"),
        _c(7, (1, 2, 129, 129, 100), "aligned", "uniform"),
        _c(8, (2, 1, 200, 200, 16), "aligned", "normal"),
        _c(9, (1, 4, 256, 1024, 64), "aligned", "normal", extra="Nq < Nk"),
        _c(10, (1, 4, 1024, 256, 64), "aligned", "normal", extra="Nq > Nk"),
        _c(11, (2, 2, 333, 333, 64), "q_off1", "normal"),
        _c(12, (2, 2, 333, 333, 64), "kv_off1", "laplace"),
        _c(13, (2, 2, 333, 333, 64), "o_off1", "uniform"),
        _c(14, (2, 3, 250, 250, 64), "strided", "normal"),
        _c(15, (2, 3, 250, 250, 64), "bnhd", "normal"),
        _c(16, (1, 2, 199, 211, 80), "bnhd_off1", "uniform", extra="Nq < Nk"),
        _c(17, (2, 2, 512, 512, 64), "aligned", "normal", "sharp"),
        _c(18, (2, 2, 512, 512, 64), "aligned", "normal", "offset"),
        _c(19, (16, 16, 64, 64, 64), "aligned", "normal", extra="many short heads"),
        _c(20, (1, 1, 4096, 4096, 64), "aligned", "normal", extra="one long head"),
        _c(21, (1, 2, 500, 500, 64), "aligned", "lognormal"),
        _c(22, (4, 8, 2048, 2048, 64), "bnhd", "uniform", extra="full size"),
        _c(23, (1, 2, 640, 640, 128), "strided", "normal", "sharp"),
    ]
    bench_shapes = [(4, 8, 2048, 2048, 64)]
    memo_case = Case("memo_2x4x256x256x64", (2, 4, 256, 256, 64), "aligned", "normal", seed=9401)
    profile_case = Case("prof_1x2x64x64x64", (1, 2, 64, 64, 64), "aligned", "normal", seed=9402)
    # 8 sequences x 4 heads: batch size 8 is exactly the bench workload (32 heads of 2048 x 2048 x 64), so no call
    # is bigger than the timed one (watchdog, memory).
    batch_case = Case("batch_8x4x2048x2048x64", (8, 4, 2048, 2048, 64), "aligned", "normal", seed=9403,
                      hint="batch size 1")

    def workspace_bytes(self, shape):
        B, H, Nq, _, d = shape
        return 4 * ws_elems(B, H, Nq, d)

    # ---------------------------------------------------------------- data
    def make_inputs(self, case):
        B, H, Nq, Nk, d = case.shape
        g = torch.Generator().manual_seed(case.seed)
        q = sample(case.dist, (B, H, Nq, d), g)
        k = sample(case.dist, (B, H, Nk, d), g)
        v = sample(case.dist, (B, H, Nk, d), g)
        if case.variant == "sharp":
            q = q * SHARP_Q
        elif case.variant == "offset":
            k = k + OFFSET_K * torch.randn((B, H, 1, d), generator=g).sign()
        return {"Q": q, "K": k, "V": v}

    def input_layouts(self, case):
        lay = _LAYOUTS[case.layout]
        return {n: lay.get(n, Layout()) for n in self.input_names}

    def alloc_outputs(self, case):
        B, H, Nq, _, d = case.shape
        return {"O": OutSpec((B, H, Nq, d), torch.float32, _LAYOUTS[case.layout].get("O", Layout()))}

    def reference(self, inputs64):
        q, k = inputs64["Q"], inputs64["K"]
        kappa = max(1.0, float(q.pow(2).mean().sqrt() * k.pow(2).mean().sqrt())) if q.numel() and k.numel() else 1.0
        # "_kappa" rides along with the outputs for tolerance(); only output_names are compared.
        return {"O": attention_ref(q, k, inputs64["V"]), "_kappa": kappa}

    def baseline(self, inputs, outputs):
        return {"O": F.scaled_dot_product_attention(inputs["Q"], inputs["K"], inputs["V"], is_causal=True)}

    def cost(self, shape):
        B, H, Nq, Nk, d = shape
        return 4.0 * B * H * d * causal_pairs(Nq, Nk), 4.0 * B * H * d * (2 * Nq + 2 * Nk)

    def tolerance(self, case, ref=None):
        if ref is None or ref["O"].numel() == 0:
            return 1e-5, RTOL
        rms = float(ref["O"].pow(2).mean().sqrt())
        kappa = float(ref.get("_kappa", 1.0))
        return kappa * ATOL_REL * rms, kappa * RTOL


TASK = Attention()
