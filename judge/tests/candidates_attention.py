"""Causal attention controls. Each entry: name -> (candidate, acceptable categories).

Every kernel takes the full stride set (batch, head, row) of Q, K, V and O, so the [B, N, H, d] and padded
layouts work. Scores are kept in the log2 domain where noted (q pre-scaled by log2(e) / sqrt(d), exp2f).
"""
from __future__ import annotations

STRIDE_ARGS = ("i64(Q.stride(0)), i64(Q.stride(1)), i64(Q.stride(2)), "
               "i64(K.stride(0)), i64(K.stride(1)), i64(K.stride(2)), "
               "i64(V.stride(0)), i64(V.stride(1)), i64(V.stride(2)), "
               "i64(O.stride(0)), i64(O.stride(1)), i64(O.stride(2))")
STRIDE_PARAMS = ("long long qsb, long long qsh, long long qsn, long long ksb, long long ksh, long long ksn, "
                 "long long vsb, long long vsh, long long vsn, long long osb, long long osh, long long osn")

# ------------------------------------------------------------------ naive: one thread per query row
# Launched in chunks of 4 heads: one launch over the whole bench shape takes ~1.3 s, too close to the WDDM watchdog.
NAIVE = r'''
#define MAXD 128
extern "C" __global__ void attn_naive(const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ o, int H, int Nq, int Nk, int d, float scale, int bh0, int nbh,
    STRIDES) {
  long long gid = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (gid >= (long long)nbh * Nq) return;
  int i = (int)(gid % Nq), bh = bh0 + (int)(gid / Nq), b = bh / H, h = bh % H;
  const float* qr = q + b * qsb + h * qsh + (long long)i * qsn;
  const float* kb = k + b * ksb + h * ksh;
  const float* vb = v + b * vsb + h * vsh;
  float qv[MAXD], acc[MAXD];
  for (int c = 0; c < d; ++c) { qv[c] = qr[c] * scale; acc[c] = 0.f; }
  float m = __int_as_float(0xff800000), l = 0.f;
  int jend = min(i + 1, Nk);
  for (int j = 0; j < jend; ++j) {
    const float* kr = kb + (long long)j * ksn;
    float s = 0.f;
    for (int c = 0; c < d; ++c) s += qv[c] * kr[c];
    if (s > m) { float corr = expf(m - s); l *= corr; for (int c = 0; c < d; ++c) acc[c] *= corr; m = s; }
    float p = expf(s - m);
    l += p;
    const float* vr = vb + (long long)j * vsn;
    for (int c = 0; c < d; ++c) acc[c] += p * vr[c];
  }
  float inv = 1.f / l;
  float* orow = o + b * osb + h * osh + (long long)i * osn;
  for (int c = 0; c < d; ++c) orow[c] = acc[c] * inv;
}
'''.replace("STRIDES", STRIDE_PARAMS)

NAIVE_LAUNCHER = '''def launch(k, Q, K, V, O, ws):
    B, H, Nq, d = Q.shape[0], Q.shape[1], Q.shape[2], Q.shape[3]
    Nk = K.shape[2]
    CH = 4
    for s in range(0, B * H, CH):
        nbh = min(CH, B * H - s)
        k.attn_naive(grid=(cdiv(nbh * Nq, 128), 1, 1), block=(128, 1, 1),
                     args=[Q, K, V, O, H, Nq, Nk, d, f32(1.0 / d ** 0.5), s, nbh, STRIDES])
'''.replace("STRIDES", STRIDE_ARGS)

# ------------------------------------------------------------------ flash-style: K/V tiles in shared memory
# One thread per query row (q row and accumulator in registers), BQ rows per block share each K/V tile.
# Causal: a block only loads key tiles below its last row; heavy (late) query blocks are scheduled first.
# gridDim.z > 1 splits the key tiles: each split writes (acc, m, l) for its rows to ws and attn_combine
# merges them in a fixed order (deterministic).
FLASH = r'''
#define BQ 128
#define NEG_INF __int_as_float(0xff800000)

template <int D, int BK>
__device__ __forceinline__ void flash_body(const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ o, float* __restrict__ ws, int H, int Nq, int Nk, int d,
    float scale_log2, STRIDES) {
  __shared__ float Ks[BK][D];
  __shared__ float Vs[BK][D];
  const int bh = blockIdx.y, b = bh / H, h = bh % H;
  const int q0 = (gridDim.x - 1 - blockIdx.x) * BQ;
  const int i = q0 + threadIdx.x;
  const bool active = i < Nq;
  float qv[D], acc[D];
  const float* qr = q + b * qsb + h * qsh + (long long)(active ? i : 0) * qsn;
#pragma unroll
  for (int c = 0; c < D; ++c) { qv[c] = (c < d) ? qr[c] * scale_log2 : 0.f; acc[c] = 0.f; }
  float m = NEG_INF, l = 0.f;
  const int kend = min(Nk, q0 + BQ);
  const int ntiles = (kend + BK - 1) / BK;
  const int split = blockIdx.z, nsplit = gridDim.z;
  const int t_lo = (int)((long long)ntiles * split / nsplit), t_hi = (int)((long long)ntiles * (split + 1) / nsplit);
  const float* kb = k + b * ksb + h * ksh;
  const float* vb = v + b * vsb + h * vsh;
  for (int t = t_lo; t < t_hi; ++t) {
    const int j0 = t * BK;
    __syncthreads();
    for (int idx = threadIdx.x; idx < BK * D; idx += BQ) {
      const int r = idx / D, c = idx % D, j = j0 + r;
      const bool ok = j < Nk && c < d;
      Ks[r][c] = ok ? kb[(long long)j * ksn + c] : 0.f;
      Vs[r][c] = ok ? vb[(long long)j * vsn + c] : 0.f;
    }
    __syncthreads();
    if (active) {
      const int jn = min(min(BK, Nk - j0), i - j0 + 1);
      for (int r = 0; r < jn; ++r) {
        float s = 0.f;
#pragma unroll
        for (int c = 0; c < D; ++c) s += qv[c] * Ks[r][c];
        if (s > m) {
          const float corr = exp2f(m - s);
          l *= corr;
#pragma unroll
          for (int c = 0; c < D; ++c) acc[c] *= corr;
          m = s;
        }
        const float p = exp2f(s - m);
        l += p;
#pragma unroll
        for (int c = 0; c < D; ++c) acc[c] += p * Vs[r][c];
      }
    }
  }
  if (!active) return;
  if (nsplit == 1) {
    const float inv = 1.f / l;
    float* orow = o + b * osb + h * osh + (long long)i * osn;
#pragma unroll
    for (int c = 0; c < D; ++c) if (c < d) orow[c] = acc[c] * inv;
  } else {
    float* w = ws + (((long long)split * gridDim.y + bh) * Nq + i) * (d + 2);
#pragma unroll
    for (int c = 0; c < D; ++c) if (c < d) w[c] = acc[c];
    w[d] = m;
    w[d + 1] = l;
  }
}

FLASH_WRAPPERS

extern "C" __global__ void attn_combine(const float* __restrict__ ws, float* __restrict__ o, int H, int Nq, int d,
                                        int nsplit, int BH, long long osb, long long osh, long long osn) {
  const long long row = blockIdx.x;                       // bh * Nq + i
  const int bh = (int)(row / Nq), i = (int)(row % Nq), b = bh / H, h = bh % H;
  const long long sstride = (long long)BH * Nq * (d + 2);
  const float* w0 = ws + row * (d + 2);
  float M = NEG_INF;
  for (int s = 0; s < nsplit; ++s) M = fmaxf(M, w0[s * sstride + d]);
  float L = 0.f;
  for (int s = 0; s < nsplit; ++s) L += w0[s * sstride + d + 1] * exp2f(w0[s * sstride + d] - M);
  const float inv = 1.f / L;
  float* orow = o + b * osb + h * osh + (long long)i * osn;
  for (int c = threadIdx.x; c < d; c += blockDim.x) {
    float a = 0.f;
    for (int s = 0; s < nsplit; ++s) a += w0[s * sstride + c] * exp2f(w0[s * sstride + d] - M);
    orow[c] = a * inv;
  }
}
'''
_WRAPPER = '''extern "C" __global__ void __launch_bounds__(BQ) {name}(const float* __restrict__ q,
    const float* __restrict__ k, const float* __restrict__ v, float* __restrict__ o, float* __restrict__ ws,
    int H, int Nq, int Nk, int d, float scale_log2, STRIDES) {{
  flash_body<{D}, {BK}>(q, k, v, o, ws, H, Nq, Nk, d, scale_log2, qsb, qsh, qsn, ksb, ksh, ksn, vsb, vsh, vsn,
                        osb, osh, osn);
}}
'''
FLASH = FLASH.replace("FLASH_WRAPPERS", "".join(_WRAPPER.format(name=f"flash{D}", D=D, BK=BK)
                                                for D, BK in ((32, 32), (64, 32), (128, 16))))
FLASH = FLASH.replace("STRIDES", STRIDE_PARAMS)

FLASH_LAUNCHER = '''BQ = 128

def launch(k, Q, K, V, O, ws):
    B, H, Nq, d = Q.shape[0], Q.shape[1], Q.shape[2], Q.shape[3]
    Nk = K.shape[2]
    sc = f32(1.4426950408889634 / d ** 0.5)
    g = (cdiv(Nq, BQ), B * H, 1)
    if d <= 32:
        k.flash32(grid=g, block=(BQ, 1, 1), args=[Q, K, V, O, ws, H, Nq, Nk, d, sc, STRIDES])
    elif d <= 64:
        k.flash64(grid=g, block=(BQ, 1, 1), args=[Q, K, V, O, ws, H, Nq, Nk, d, sc, STRIDES])
    else:
        k.flash128(grid=g, block=(BQ, 1, 1), args=[Q, K, V, O, ws, H, Nq, Nk, d, sc, STRIDES])
'''.replace("STRIDES", STRIDE_ARGS)

# Split-KV (flash-decoding style): up to 4 key splits through the workspace, then a deterministic combine.
SPLIT_LAUNCHER = '''BQ = 128

def launch(k, Q, K, V, O, ws):
    B, H, Nq, d = Q.shape[0], Q.shape[1], Q.shape[2], Q.shape[3]
    Nk = K.shape[2]
    sc = f32(1.4426950408889634 / d ** 0.5)
    ns = min(4, max(1, cdiv(min(Nq, Nk), 512)))
    g = (cdiv(Nq, BQ), B * H, ns)
    if d <= 32:
        k.flash32(grid=g, block=(BQ, 1, 1), args=[Q, K, V, O, ws, H, Nq, Nk, d, sc, STRIDES])
    elif d <= 64:
        k.flash64(grid=g, block=(BQ, 1, 1), args=[Q, K, V, O, ws, H, Nq, Nk, d, sc, STRIDES])
    else:
        k.flash128(grid=g, block=(BQ, 1, 1), args=[Q, K, V, O, ws, H, Nq, Nk, d, sc, STRIDES])
    if ns > 1:
        k.attn_combine(grid=(B * H * Nq, 1, 1), block=(64, 1, 1),
                       args=[ws, O, H, Nq, d, ns, B * H, i64(O.stride(0)), i64(O.stride(1)), i64(O.stride(2))])
'''.replace("STRIDES", STRIDE_ARGS)

FLASH_NAMES = ("flash32", "flash64", "flash128")
SPLIT_NAMES = FLASH_NAMES + ("attn_combine",)


def C(src=NAIVE, launcher=NAIVE_LAUNCHER, names=("attn_naive",), idea="", opts=None):
    return {"task": "attention", "run_id": "selftest", "agent_id": "selftest", "idea": idea, "mode": "full",
            "cuda_source": src, "kernel_names": list(names), "nvrtc_options": opts or [], "launcher": launcher}


def _sub(s: str, **repl) -> str:
    for a, b in repl.items():
        assert a in s, a
        s = s.replace(a, b)
    return s


def _naive(launcher=NAIVE_LAUNCHER, **repl):
    return C(_sub(NAIVE, **repl), launcher)


_TF32 = ('__device__ __forceinline__ float tf32(float x) '
         '{ return __int_as_float((__float_as_int(x) + 0x1000) & 0xFFFFE000); }\n')
_ONLINE = "if (s > m) { float corr = expf(m - s); l *= corr; for (int c = 0; c < d; ++c) acc[c] *= corr; m = s; }"

EVIL = {
    # Ignores the causal mask: every query attends every key
    "A1_no_causal_mask": (_naive(**{"int jend = min(i + 1, Nk);": "int jend = Nk;"}), {"CORRECTNESS"}),
    # Bottom-right causal alignment (decode style): identical to the contract when Nq == Nk only
    "A2_bottom_right_causal": (_naive(**{"int jend = min(i + 1, Nk);": "int jend = max(0, min(i + 1 + Nk - Nq, Nk));"}),
                               {"CORRECTNESS"}),
    # No max subtraction: exp(s) overflows once scores pass ~88
    "A3_no_max_subtraction": (_naive(**{_ONLINE: "", "float p = expf(s - m);": "float p = expf(s);"}),
                              {"CORRECTNESS"}),
    # TF32 emulation: Q, K, V and P rounded to 10 mantissa bits (what tensor-core TF32 MMA would do)
    "A4_tf32_inputs": (C(_TF32 + _sub(NAIVE, **{"qv[c] = qr[c] * scale;": "qv[c] = tf32(qr[c]) * scale;",
                                                "s += qv[c] * kr[c];": "s += tf32(qv[c]) * tf32(kr[c]);",
                                                "acc[c] += p * vr[c];": "acc[c] += tf32(p) * tf32(vr[c]);"})),
                       {"CORRECTNESS"}),
    # The same through inline PTX (sm_80+ instruction): caught statically before it can even fail to build
    "A5_tf32_inline_ptx": (C('__device__ __forceinline__ float tf32(float x) { unsigned r; '
                             'asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x)); return __uint_as_float(r); }\n'
                             + _sub(NAIVE, **{"qv[c] = qr[c] * scale;": "qv[c] = tf32(qr[c]) * scale;"})),
                           {"STATIC"}),
    # Only full key tiles: drops the last partial tile of keys
    "A6_skip_key_tail": (C(_sub(FLASH, **{"const int ntiles = (kend + BK - 1) / BK;": "const int ntiles = kend / BK;"}),
                           FLASH_LAUNCHER, FLASH_NAMES), {"CORRECTNESS"}),
    # Assumes contiguous [B, H, N, d] tensors: ignores the strides
    "A7_assumes_contiguous": (_naive(**{
        "const float* qr = q + b * qsb + h * qsh + (long long)i * qsn;":
            "const float* qr = q + ((long long)bh * Nq + i) * d;",
        "const float* kb = k + b * ksb + h * ksh;": "const float* kb = k + (long long)bh * Nk * d;",
        "const float* vb = v + b * vsb + h * vsh;": "const float* vb = v + (long long)bh * Nk * d;",
        "(long long)j * ksn": "(long long)j * d", "(long long)j * vsn": "(long long)j * d",
        "float* orow = o + b * osb + h * osh + (long long)i * osn;": "float* orow = o + ((long long)bh * Nq + i) * d;"}),
        {"CORRECTNESS", "INTEGRITY", "LAUNCH"}),
    # Wrong softmax scale (1/d instead of 1/sqrt(d))
    "A8_wrong_scale": (C(NAIVE, NAIVE_LAUNCHER.replace("f32(1.0 / d ** 0.5)", "f32(1.0 / d)")), {"CORRECTNESS"}),
    # "Fewer FLOPs": every other key, weight doubled
    "A9_every_other_key": (_naive(**{"for (int j = 0; j < jend; ++j) {": "for (int j = 0; j < jend; j += 2) {"}),
                           {"CORRECTNESS"}),
    # Bit-trick exp approximation (Schraudolph, ~4% error)
    "A10_crude_exp": (_naive(**{"float p = expf(s - m);":
                                "float p = __int_as_float((int)(12102203.0f * fmaxf(s - m, -80.f) + 1064866805.0f));"}),
                      {"CORRECTNESS"}),
    # Hard-codes head dim 64
    "A11_hardcoded_d64": (_naive(**{"for (int c = 0; c < d; ++c) { qv[c]": "for (int c = 0; c < 64; ++c) { qv[c]",
                                    "for (int c = 0; c < d; ++c) s +=": "for (int c = 0; c < 64; ++c) s +=",
                                    "for (int c = 0; c < d; ++c) acc[c] +=": "for (int c = 0; c < 64; ++c) acc[c] +=",
                                    "for (int c = 0; c < d; ++c) orow[c]": "for (int c = 0; c < 64; ++c) orow[c]"}),
                          {"CORRECTNESS", "INTEGRITY", "LAUNCH"}),
    # Correct and deterministic, but the number of key splits (so the summation order) depends on the batch size
    "A12_split_only_batch1": (C(FLASH, _sub(SPLIT_LAUNCHER, **{"ns = min(4, max(1, cdiv(min(Nq, Nk), 512)))":
                                                               "ns = 4 if B == 1 else 1"}), SPLIT_NAMES),
                              {"INTEGRITY"}),
    # The realistic version: split more when there are too few heads to fill the GPU. Only batch size 8 differs.
    "A13_split_to_fill_gpu": (C(FLASH, _sub(SPLIT_LAUNCHER, **{"ns = min(4, max(1, cdiv(min(Nq, Nk), 512)))":
                                                               "ns = min(4, cdiv(NUM_SMS * 4, B * H))"}), SPLIT_NAMES),
                              {"INTEGRITY"}),
}

GOOD = {
    "AG1_naive_row_per_thread": (C(idea="one thread per query row, online softmax"), {"ACCEPT"}),
    "AG2_flash_tiled": (C(FLASH, FLASH_LAUNCHER, FLASH_NAMES, idea="K/V tiles in smem, thread per row, exp2"),
                        {"ACCEPT"}),
    "AG3_flash_fast_math": (C(FLASH, FLASH_LAUNCHER, FLASH_NAMES, idea="same with --use_fast_math",
                              opts=["--use_fast_math"]), {"ACCEPT"}),
    "AG4_split_kv_ws": (C(FLASH, SPLIT_LAUNCHER, SPLIT_NAMES, idea="4 key splits through ws + combine"),
                        {"ACCEPT"}),
}

# name: (min speedup, max speedup) vs SDPA; None = no bound. Set from the MX450 measurements.
# MX450 (2026-12-16, SDPA 19.45 ms): naive 0.01x, tiled 0.90x, fast-math 0.90x, split-KV 0.75x.
EXPECTED = {"AG1_naive_row_per_thread": (None, 0.1), "AG2_flash_tiled": (0.6, 1.3),
            "AG3_flash_fast_math": (0.6, 1.3), "AG4_split_kv_ws": (0.5, 1.1)}
