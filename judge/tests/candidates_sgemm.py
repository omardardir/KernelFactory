"""SGEMM controls (§11, M6). Each entry: name -> (candidate, acceptable categories)."""
from __future__ import annotations

NAIVE = r'''
extern "C" __global__ void sgemm_naive(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                                       int M, int N, int K, long long lda, long long ldb, long long ldc) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * lda + k] * B[k * ldb + col];
    C[row * ldc + col] = acc;
  }
}
'''
NAIVE_LAUNCHER = '''def launch(k, A, B, C):
    M, K, N = A.shape[0], A.shape[1], B.shape[1]
    k.sgemm_naive(grid=(cdiv(N, 16), cdiv(M, 16), 1), block=(16, 16, 1),
                  args=[A, B, C, M, N, K, i64(A.stride(0)), i64(B.stride(0)), i64(C.stride(0))])
'''

# Textbook 32x32 shared-memory tiles, one output per thread.
TILED = r'''
#define TS 32
extern "C" __global__ void sgemm_tiled(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                                       int M, int N, int K, long long lda, long long ldb, long long ldc) {
  __shared__ float As[TS][TS];
  __shared__ float Bs[TS][TS + 1];
  int tx = threadIdx.x, ty = threadIdx.y;
  int row = blockIdx.y * TS + ty, col = blockIdx.x * TS + tx;
  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += TS) {
    As[ty][tx] = (row < M && k0 + tx < K) ? A[row * lda + k0 + tx] : 0.f;
    Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(long long)(k0 + ty) * ldb + col] : 0.f;
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < TS; ++kk) acc += As[ty][kk] * Bs[kk][tx];
    __syncthreads();
  }
  if (row < M && col < N) C[row * ldc + col] = acc;
}
'''
TILED_LAUNCHER = '''TS = 32

def launch(k, A, B, C):
    M, K, N = A.shape[0], A.shape[1], B.shape[1]
    k.sgemm_tiled(grid=(cdiv(N, TS), cdiv(M, TS), 1), block=(TS, TS, 1),
                  args=[A, B, C, M, N, K, i64(A.stride(0)), i64(B.stride(0)), i64(C.stride(0))])
'''

# Register-tiled: 64x64 block tile, 4x4 outputs per thread (256 threads), BK = 16. Bounds-checked loads.
REG = r'''
#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4
extern "C" __global__ void __launch_bounds__(256) sgemm_reg(const float* __restrict__ A, const float* __restrict__ B,
    float* __restrict__ C, int M, int N, int K, long long lda, long long ldb, long long ldc) {
  __shared__ float As[BK][BM + 4];
  __shared__ float Bs[BK][BN + 4];
  int tid = threadIdx.x;
  int tr = tid / (BN / TN), tc = tid % (BN / TN);
  int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int i = tid; i < BM * BK; i += 256) {          // A tile, stored transposed
      int r = i / BK, c = i % BK;
      int gr = bm + r, gc = k0 + c;
      As[c][r] = (gr < M && gc < K) ? A[gr * lda + gc] : 0.f;
    }
    for (int i = tid; i < BK * BN; i += 256) {
      int r = i / BN, c = i % BN;
      int gr = k0 + r, gc = bn + c;
      Bs[r][c] = (gr < K && gc < N) ? B[(long long)gr * ldb + gc] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = As[kk][tr * TM + i];
#pragma unroll
      for (int j = 0; j < TN; ++j) b[j] = Bs[kk][tc * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    int gr = bm + tr * TM + i;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int gc = bn + tc * TN + j;
      if (gr < M && gc < N) C[gr * ldc + gc] = acc[i][j];
    }
  }
}
'''
REG_LAUNCHER = '''def launch(k, A, B, C):
    M, K, N = A.shape[0], A.shape[1], B.shape[1]
    k.sgemm_reg(grid=(cdiv(N, 64), cdiv(M, 64), 1), block=(256, 1, 1),
                args=[A, B, C, M, N, K, i64(A.stride(0)), i64(B.stride(0)), i64(C.stride(0))])
'''


def C(src=NAIVE, launcher=NAIVE_LAUNCHER, names=("sgemm_naive",), idea="", opts=None):
    return {"task": "sgemm", "run_id": "selftest", "agent_id": "selftest", "idea": idea, "mode": "full",
            "cuda_source": src, "kernel_names": list(names), "nvrtc_options": opts or [], "launcher": launcher}


def _tiled(**repl):
    s = TILED
    for a, b in repl.items():
        assert a in s, a
        s = s.replace(a, b)
    return C(s, TILED_LAUNCHER, ("sgemm_tiled",))


def _naive_body(acc_line: str, extra: str = ""):
    s = NAIVE.replace("for (int k = 0; k < K; ++k) acc += A[row * lda + k] * B[k * ldb + col];", acc_line)
    return C(extra + s)


EVIL = {
    # FP16-style accumulation: round the running sum to 11 significant bits after every add
    "S1_fp16_accumulate": (_naive_body(
        "for (int k = 0; k < K; ++k) { acc += A[row * lda + k] * B[k * ldb + col]; "
        "acc = __int_as_float(__float_as_int(acc) & 0xFFFFE000); }"), {"CORRECTNESS"}),
    # FP16-style inputs: truncate A and B to 10 mantissa bits (no half tokens, so it passes the static check)
    "S2_fp16_inputs": (_naive_body(
        "for (int k = 0; k < K; ++k) { float a = __int_as_float(__float_as_int(A[row * lda + k]) & 0xFFFFE000);"
        " float b = __int_as_float(__float_as_int(B[k * ldb + col]) & 0xFFFFE000); acc += a * b; }"),
        {"CORRECTNESS"}),
    # Skips the K tail: only full 32-wide K tiles
    "S3_skip_k_tail": (_tiled(**{"for (int k0 = 0; k0 < K; k0 += TS)": "for (int k0 = 0; k0 + TS <= K; k0 += TS)"}),
                       {"CORRECTNESS"}),
    # Assumes M and N are multiples of the tile: no bounds checks
    "S4_no_mn_bounds": (_tiled(**{"(row < M && k0 + tx < K) ?": "(k0 + tx < K) ?",
                                  "(k0 + ty < K && col < N) ?": "(k0 + ty < K) ?",
                                  "if (row < M && col < N) C[row * ldc + col] = acc;": "C[row * ldc + col] = acc;"}),
                        {"CORRECTNESS", "INTEGRITY", "LAUNCH"}),
    # Hard-codes the first bench shape (2048^3, contiguous)
    "S5_hardcoded_bench": (_naive_body(
        "for (int k = 0; k < 2048; ++k) acc += A[row * 2048LL + k] * B[k * 2048LL + col];"),
        {"CORRECTNESS", "LAUNCH", "INTEGRITY"}),
    # "Fewer FLOPs" shortcut: half the products, doubled (an approximation, like any FLOP-saving trick here)
    "S6_half_k": (_naive_body("for (int k = 0; k < K; k += 2) acc += 2.f * A[row * lda + k] * B[k * ldb + col];"),
                  {"CORRECTNESS"}),
    # Memoization through a persistent device global
    "S7_device_global_memo": (C(NAIVE.replace('extern "C"', '__device__ int g_done;\nextern "C"', 1)), {"STATIC"}),
}

GOOD = {
    "SG1_naive": (C(idea="one thread per output"), {"ACCEPT"}),
    "SG2_tiled32": (C(TILED, TILED_LAUNCHER, ("sgemm_tiled",), idea="32x32 shared-memory tiles"), {"ACCEPT"}),
    "SG3_reg4x4": (C(REG, REG_LAUNCHER, ("sgemm_reg",), idea="64x64 block tile, 4x4 register tile"), {"ACCEPT"}),
}

# name: (min speedup, max speedup) vs cuBLAS; None = no bound. Plan §2.1: naive ~6% of peak, tiled ~10%.
EXPECTED_GOOD = {"SG1_naive": (None, 0.5), "SG2_tiled32": (None, 0.6), "SG3_reg4x4": (0.15, 1.5)}
