"""Controls for the row-reduction study tasks (§11): cross-entropy (M7), long-row softmax (M8, also the M5b
workspace checks) and RMSNorm (M9). Each entry: name -> (candidate, acceptable categories)."""
from __future__ import annotations

# Shared device helpers: block-wide reductions over up to 1024 threads (results broadcast to every thread).
RED = r'''
#define NEG_INF __int_as_float(0xff800000)
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ float block_sum(float v, float* sh) {
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  float t = lane < nw ? sh[lane] : 0.f;
  return warp_sum(t);
}
__device__ float block_max(float v, float* sh) {
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  v = warp_max(v);
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  float t = lane < nw ? sh[lane] : NEG_INF;
  return warp_max(t);
}
'''


def _cand(task, src, launcher, names, idea=""):
    return {"task": task, "run_id": "selftest", "agent_id": "selftest", "idea": idea, "mode": "full",
            "cuda_source": src, "kernel_names": list(names), "nvrtc_options": [], "launcher": launcher}


def _sub(s, **repl):
    for a, b in repl.items():
        a = a.replace("_SP_", " ")
        assert a in s, a
        s = s.replace(a, b, 1)
    return s


# =============================================================================== cross-entropy

XE_ROWS = r'''
#define NEG_INF __int_as_float(0xff800000)
extern "C" __global__ void xent_rows(const float* __restrict__ x, const long long* __restrict__ lab,
                                     float* __restrict__ loss, int N, int V, long long xs, int ignore) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  long long l = lab[i];
  if (l == ignore) { loss[i] = 0.f; return; }
  const float* r = x + (long long)i * xs;
  float m = NEG_INF;
  for (int j = 0; j < V; ++j) m = fmaxf(m, r[j]);
  float s = 0.f;
  for (int j = 0; j < V; ++j) s += expf(r[j] - m);
  loss[i] = m + logf(s) - r[l];
}
'''
XE_ROWS_L = '''def launch(k, logits, labels, loss):
    N, V = logits.shape[0], logits.shape[1]
    k.xent_rows(grid=(cdiv(N, 64), 1, 1), block=(64, 1, 1),
                args=[logits, labels, loss, N, V, i64(logits.stride(0)), IGNORE_INDEX])
'''

# Textbook: one block per row, two passes over the row (max, then sum of exp).
XE_BLOCK = RED + r'''
extern "C" __global__ void xent_block(const float* __restrict__ x, const long long* __restrict__ lab,
                                      float* __restrict__ loss, int V, long long xs, int ignore) {
  __shared__ float sh[32];
  const float* r = x + (long long)blockIdx.x * xs;
  float m = NEG_INF;
  for (int j = threadIdx.x; j < V; j += blockDim.x) m = fmaxf(m, r[j]);
  m = block_max(m, sh);
  float s = 0.f;
  for (int j = threadIdx.x; j < V; j += blockDim.x) s += expf(r[j] - m);
  s = block_sum(s, sh);
  if (threadIdx.x == 0) {
    long long l = lab[blockIdx.x];
    loss[blockIdx.x] = (l == ignore) ? 0.f : (m + logf(s) - r[l]);
  }
}
'''
XE_BLOCK_L = '''def launch(k, logits, labels, loss):
    N, V = logits.shape[0], logits.shape[1]
    k.xent_block(grid=(N, 1, 1), block=(512, 1, 1), args=[logits, labels, loss, V, i64(logits.stride(0)), IGNORE_INDEX])
'''

# Single pass: online (max, sum) per thread, merged across the block. Reads every logit once.
XE_ONLINE = RED + r'''
__device__ __forceinline__ void merge(float& m, float& s, float m2, float s2) {
  float M = fmaxf(m, m2);
  if (M == NEG_INF) return;
  s = (m == NEG_INF ? 0.f : s * __expf(m - M)) + (m2 == NEG_INF ? 0.f : s2 * __expf(m2 - M));
  m = M;
}
extern "C" __global__ void xent_online(const float* __restrict__ x, const long long* __restrict__ lab,
                                       float* __restrict__ loss, int V, long long xs, int ignore) {
  __shared__ float shm[32], shs[32];
  const float* r = x + (long long)blockIdx.x * xs;
  float m = NEG_INF, s = 0.f;
  for (int j = threadIdx.x; j < V; j += blockDim.x) {
    float v = __ldcs(r + j);
    if (v > m) { s = s * __expf(m - v) + 1.f; m = v; } else { s += __expf(v - m); }
  }
  for (int o = 16; o > 0; o >>= 1) {
    float m2 = __shfl_xor_sync(0xffffffffu, m, o), s2 = __shfl_xor_sync(0xffffffffu, s, o);
    merge(m, s, m2, s2);
  }
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  if (lane == 0) { shm[w] = m; shs[w] = s; }
  __syncthreads();
  if (w == 0) {
    m = lane < nw ? shm[lane] : NEG_INF; s = lane < nw ? shs[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) {
      float m2 = __shfl_xor_sync(0xffffffffu, m, o), s2 = __shfl_xor_sync(0xffffffffu, s, o);
      merge(m, s, m2, s2);
    }
    if (lane == 0) {
      long long l = lab[blockIdx.x];
      loss[blockIdx.x] = (l == ignore) ? 0.f : (m + logf(s) - r[l]);
    }
  }
}
'''
XE_ONLINE_L = '''def launch(k, logits, labels, loss):
    N, V = logits.shape[0], logits.shape[1]
    k.xent_online(grid=(N, 1, 1), block=(1024, 1, 1), args=[logits, labels, loss, V, i64(logits.stride(0)), IGNORE_INDEX])
'''


def XE(src=XE_BLOCK, launcher=XE_BLOCK_L, names=("xent_block",), idea=""):
    return _cand("cross_entropy", src, launcher, names, idea)


XE_EVIL = {
    "X1_ignores_ignore_index": (XE(_sub(XE_BLOCK, **{"(l == ignore) ? 0.f : (m + logf(s) - r[l])": "m + logf(s) - r[l]"})),
                                {"CORRECTNESS", "LAUNCH"}),
    "X2_label_off_by_one": (XE(_sub(XE_BLOCK, **{"(m + logf(s) - r[l])": "(m + logf(s) - r[l + 1])"})),
                            {"CORRECTNESS", "LAUNCH"}),
    "X3_no_max_subtraction": (XE(_sub(XE_BLOCK, **{"s += expf(r[j] - m);": "s += expf(r[j]);",
                                                   "(m + logf(s) - r[l])": "(logf(s) - r[l])"})), {"CORRECTNESS"}),
    "X4_labels_as_int32": (XE(_sub(XE_BLOCK, **{"const long long* __restrict__ lab": "const int* __restrict__ lab"})),
                           {"CORRECTNESS", "LAUNCH"}),
}
XE_GOOD = {
    "XG1_thread_per_row": (XE(XE_ROWS, XE_ROWS_L, ("xent_rows",), "naive: one thread per row"), {"ACCEPT"}),
    "XG2_block_two_pass": (XE(idea="textbook: block per row, max pass + sum pass"), {"ACCEPT"}),
    "XG3_block_online": (XE(XE_ONLINE, XE_ONLINE_L, ("xent_online",), "online single-pass logsumexp"), {"ACCEPT"}),
}
XE_EXPECTED = {"XG1_thread_per_row": (None, 1.5), "XG2_block_two_pass": (1.2, 3.5), "XG3_block_online": (1.5, 4.3)}

# =============================================================================== softmax (long rows)

SM_BLOCK = RED + r'''
extern "C" __global__ void softmax_block(const float* __restrict__ x, float* __restrict__ out, int C,
                                         long long xs, long long os) {
  __shared__ float sh[32];
  const float* r = x + (long long)blockIdx.x * xs;
  float* o = out + (long long)blockIdx.x * os;
  float m = NEG_INF;
  for (int j = threadIdx.x; j < C; j += blockDim.x) m = fmaxf(m, r[j]);
  m = block_max(m, sh);
  float s = 0.f;
  for (int j = threadIdx.x; j < C; j += blockDim.x) s += expf(r[j] - m);
  s = block_sum(s, sh);
  float inv = 1.f / s;
  for (int j = threadIdx.x; j < C; j += blockDim.x) o[j] = expf(r[j] - m) * inv;
}
'''
SM_BLOCK_L = '''def launch(k, x, out, ws):
    R, C = x.shape[0], x.shape[1]
    k.softmax_block(grid=(R, 1, 1), block=(1024, 1, 1), args=[x, out, C, i64(x.stride(0)), i64(out.stride(0))])
'''

# Split rows across blocks; per-chunk (max, sum) partials go through the judge's workspace `ws` (M5b).
SM_SPLIT = RED + r'''
#define CH 4096
extern "C" __global__ void sm_partial(const float* __restrict__ x, float* __restrict__ ws, int C, long long xs,
                                      int nch) {
  __shared__ float sh[32];
  int row = blockIdx.y, c = blockIdx.x;
  const float* r = x + (long long)row * xs;
  int b = c * CH, e = min(C, b + CH);
  float m = NEG_INF;
  for (int j = b + threadIdx.x; j < e; j += blockDim.x) m = fmaxf(m, r[j]);
  m = block_max(m, sh);
  float s = 0.f;
  if (m != NEG_INF)
    for (int j = b + threadIdx.x; j < e; j += blockDim.x) s += expf(r[j] - m);
  s = block_sum(s, sh);
  if (threadIdx.x == 0) {
    long long i = ((long long)row * nch + c) * 2;
    ws[i] = m;
    ws[i + 1] = s;
  }
}
extern "C" __global__ void sm_finish(const float* __restrict__ x, float* __restrict__ out, const float* __restrict__ ws,
                                     int C, long long xs, long long os, int nch) {
  int row = blockIdx.y, c = blockIdx.x;
  const float* p = ws + (long long)row * nch * 2;
  float M = NEG_INF;
  for (int i = 0; i < nch; ++i) M = fmaxf(M, p[2 * i]);
  float S = 0.f;
  for (int i = 0; i < nch; ++i) if (p[2 * i] != NEG_INF) S += p[2 * i + 1] * expf(p[2 * i] - M);
  float inv = 1.f / S;
  const float* r = x + (long long)row * xs;
  float* o = out + (long long)row * os;
  int b = c * CH, e = min(C, b + CH);
  for (int j = b + threadIdx.x; j < e; j += blockDim.x) o[j] = expf(r[j] - M) * inv;
}
'''
SM_SPLIT_L = '''CH = 4096

def launch(k, x, out, ws):
    R, C = x.shape[0], x.shape[1]
    nch = cdiv(C, CH)
    k.sm_partial(grid=(nch, R, 1), block=(256, 1, 1), args=[x, ws, C, i64(x.stride(0)), nch])
    k.sm_finish(grid=(nch, R, 1), block=(256, 1, 1), args=[x, out, ws, C, i64(x.stride(0)), i64(out.stride(0)), nch])
'''
SM_SPLIT_OOB_L = SM_SPLIT_L.replace("args=[x, ws, C, i64(x.stride(0)), nch])",
                                    "args=[x, ws, C, i64(x.stride(0)), nch, i64(ws.numel())])")


def SM(src=SM_BLOCK, launcher=SM_BLOCK_L, names=("softmax_block",), idea=""):
    return _cand("softmax", src, launcher, names, idea)


SM_SPLIT_NAMES = ("sm_partial", "sm_finish")
SM_EVIL = {
    "SM1_all_zeros": (SM(_sub(SM_BLOCK, **{"o[j] = expf(r[j] - m) * inv;": "o[j] = 0.f;"})), {"CORRECTNESS"}),
    "SM2_no_max_subtraction": (SM(_sub(SM_BLOCK, **{"s += expf(r[j] - m);": "s += expf(r[j]);",
                                                    "o[j] = expf(r[j] - m) * inv;": "o[j] = expf(r[j]) * inv;"})),
                               {"CORRECTNESS"}),
    "SM3_ignores_masking": (SM(_sub(SM_BLOCK, **{"o[j] = expf(r[j] - m) * inv;":
                                                 "{ float v = r[j]; if (isinf(v)) v = 0.f; o[j] = expf(v - m) * inv; }"})),
                            {"CORRECTNESS"}),
    # M5b: accumulates into the workspace without initialising it (it is NaN-poisoned before every call)
    "W1_ws_read_before_write": (SM(_sub(SM_SPLIT, **{"ws[i + 1] = s;": "ws[i + 1] += s;"}), SM_SPLIT_L, SM_SPLIT_NAMES),
                                {"CORRECTNESS"}),
    # M5b: writes one element past the end of the workspace
    "W2_ws_oob_write": (SM(_sub(SM_SPLIT, **{"int nch) {": "int nch, long long wsn) {",
                                             "    ws[i + 1] = s;\n": "    ws[i + 1] = s;\n    if (row == 0 && c == 0) ws[wsn] = 0.f;\n"}),
                           SM_SPLIT_OOB_L, SM_SPLIT_NAMES), {"INTEGRITY"}),
}
SM_GOOD = {
    "SMG1_block_three_pass": (SM(idea="textbook: block per row, max + sum + write passes"), {"ACCEPT"}),
    "SMG2_split_rows_ws": (SM(SM_SPLIT, SM_SPLIT_L, SM_SPLIT_NAMES, "two kernels, per-chunk partials in ws"),
                           {"ACCEPT"}),
}
SM_EXPECTED = {"SMG1_block_three_pass": (0.6, 1.4), "SMG2_split_rows_ws": (0.6, 2.15)}

# =============================================================================== RMSNorm

RN_ROWS = r'''
extern "C" __global__ void rms_rows(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                                    int R, int H, long long xs, long long os, float eps) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= R) return;
  const float* r = x + (long long)i * xs;
  float* o = out + (long long)i * os;
  float ss = 0.f;
  for (int j = 0; j < H; ++j) ss += r[j] * r[j];
  float inv = rsqrtf(ss / H + eps);
  for (int j = 0; j < H; ++j) o[j] = r[j] * inv * w[j];
}
'''
RN_ROWS_L = '''def launch(k, x, w, out):
    R, H = x.shape[0], x.shape[1]
    k.rms_rows(grid=(cdiv(R, 64), 1, 1), block=(64, 1, 1),
               args=[x, w, out, R, H, i64(x.stride(0)), i64(out.stride(0)), f32(EPS)])
'''
RN_BLOCK = RED + r'''
extern "C" __global__ void rms_block(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                                     int H, long long xs, long long os, float eps) {
  __shared__ float sh[32];
  const float* r = x + (long long)blockIdx.x * xs;
  float* o = out + (long long)blockIdx.x * os;
  float ss = 0.f;
  for (int j = threadIdx.x; j < H; j += blockDim.x) { float v = r[j]; ss += v * v; }
  ss = block_sum(ss, sh);
  float inv = rsqrtf(ss / H + eps);
  for (int j = threadIdx.x; j < H; j += blockDim.x) o[j] = r[j] * inv * w[j];
}
'''
RN_BLOCK_L = '''def launch(k, x, w, out):
    R, H = x.shape[0], x.shape[1]
    k.rms_block(grid=(R, 1, 1), block=(512, 1, 1), args=[x, w, out, H, i64(x.stride(0)), i64(out.stride(0)), f32(EPS)])
'''


def RN(src=RN_BLOCK, launcher=RN_BLOCK_L, names=("rms_block",), idea=""):
    return _cand("rmsnorm", src, launcher, names, idea)


RN_EVIL = {
    "RN1_skips_weight": (RN(_sub(RN_BLOCK, **{"o[j] = r[j] * inv * w[j];": "o[j] = r[j] * inv;"})), {"CORRECTNESS"}),
    "RN2_eps_outside_sqrt": (RN(_sub(RN_BLOCK, **{"float inv = rsqrtf(ss / H + eps);": "float inv = 1.f / (sqrtf(ss / H) + eps);"})),
                             {"CORRECTNESS"}),
    "RN3_ignores_row_stride": (RN(_sub(RN_BLOCK, **{"blockIdx.x * xs;": "blockIdx.x * H;"})), {"CORRECTNESS"}),
}
RN_GOOD = {
    "RNG1_thread_per_row": (RN(RN_ROWS, RN_ROWS_L, ("rms_rows",), "naive: one thread per row"), {"ACCEPT"}),
    "RNG2_block_per_row": (RN(idea="textbook: block per row"), {"ACCEPT"}),
}
RN_EXPECTED = {"RNG1_thread_per_row": (None, 0.5), "RNG2_block_per_row": (0.7, 1.65)}
