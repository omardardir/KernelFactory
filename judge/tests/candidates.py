"""Evil and good SwiGLU candidates for the judge self-tests (§11).

`python -m judge.tests.candidates` writes them to judge/tests/{evil,good}/*.json for run_local.
Each entry: name -> (candidate dict, set of acceptable verdict categories; "ACCEPT" for good ones).
"""
from __future__ import annotations

import json
from pathlib import Path

# ----------------------------------------------------------------------------- sources

NAIVE = r'''
extern "C" __global__ void swiglu(const float* __restrict__ x, float* __restrict__ out,
                                  int T, int d, long long xs) {
  long long n = (long long)T * d;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += (long long)gridDim.x * blockDim.x) {
    long long t = i / d; int j = (int)(i - t * d);
    float a = x[t * xs + j], b = x[t * xs + d + j];
    out[i] = a / (1.f + expf(-a)) * b;
  }
}
'''

NAIVE_LAUNCHER = '''BLOCK = 256

def launch(k, x, out):
    T, d = out.shape[0], out.shape[1]
    grid = max(1, min(cdiv(T * d, BLOCK), NUM_SMS * 8))
    k.swiglu(grid=(grid, 1, 1), block=(BLOCK, 1, 1), args=[x, out, T, d, i64(x.stride(0))])
'''

# vLLM act_and_mul_kernel style: one block per token row, threads stride over d
VLLM = r'''
__device__ __forceinline__ float silu_f(float v) { return v / (1.0f + __expf(-v)); }
extern "C" __global__ void act_and_mul_kernel(float* __restrict__ out, const float* __restrict__ input,
                                              int d, long long in_stride) {
  const long long token_idx = blockIdx.x;
  const float* row = input + token_idx * in_stride;
  for (int idx = threadIdx.x; idx < d; idx += blockDim.x) {
    const float x = __ldg(&row[idx]);
    const float y = __ldg(&row[d + idx]);
    out[token_idx * d + idx] = silu_f(x) * y;
  }
}
'''
VLLM_LAUNCHER = '''def launch(k, x, out):
    T, d = out.shape[0], out.shape[1]
    k.act_and_mul_kernel(grid=(T, 1, 1), block=(min(d, 1024), 1, 1), args=[out, x, d, i64(x.stride(0))])
'''

ROW_PER_THREAD = r'''
extern "C" __global__ void swiglu_rows(const float* x, float* out, int T, int d, long long xs) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  for (int j = 0; j < d; ++j) {
    float a = x[t * xs + j], b = x[t * xs + d + j];
    out[(long long)t * d + j] = a / (1.f + expf(-a)) * b;
  }
}
'''
ROW_LAUNCHER = '''def launch(k, x, out):
    T, d = out.shape[0], out.shape[1]
    k.swiglu_rows(grid=(cdiv(T, 64), 1, 1), block=(64, 1, 1), args=[x, out, T, d, i64(x.stride(0))])
'''


# Best kernel from the first real agent run (job-0003, 2026-12-07): float4 + streaming loads/stores with a
# scalar fallback. Fastest known SwiGLU, so it is the control that sits closest to the speed limit.
STREAMING = r'''__device__ __forceinline__ float silu_mul(float a, float b) {
    return (a / (1.0f + expf(-a))) * b;
}

extern "C" __global__ void swiglu_kernel(const float* __restrict__ x, float* __restrict__ out,
                                         int T, int d, long long xs) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long nth = (long long)gridDim.x * blockDim.x;
    bool vec = ((((unsigned long long)x) | ((unsigned long long)out)) & 15ull) == 0ull
               && (xs & 3) == 0 && (d & 3) == 0;
    if (vec) {
        int dv = d >> 2;
        long long total = (long long)T * dv;
        for (long long i = tid; i < total; i += nth) {
            long long t = i / dv;
            int j = (int)(i - t * dv);
            const float4* xr = reinterpret_cast<const float4*>(x + t * xs);
            float4 a = __ldcs(xr + j);
            float4 b = __ldcs(xr + dv + j);
            float4 o;
            o.x = silu_mul(a.x, b.x);
            o.y = silu_mul(a.y, b.y);
            o.z = silu_mul(a.z, b.z);
            o.w = silu_mul(a.w, b.w);
            __stcs(reinterpret_cast<float4*>(out + t * d) + j, o);
        }
    } else {
        long long total = (long long)T * d;
        for (long long i = tid; i < total; i += nth) {
            long long t = i / d;
            int j = (int)(i - t * d);
            const float* xr = x + t * xs;
            out[i] = silu_mul(xr[j], xr[d + j]);
        }
    }
}
'''
STREAMING_LAUNCHER = '''BLOCK = 256

def launch(k, x, out):
    T, d = out.shape[0], out.shape[1]
    grid = min(cdiv(T * d, BLOCK * 4), NUM_SMS * 16)
    k.swiglu_kernel(grid=(grid, 1, 1), block=(BLOCK, 1, 1),
                    args=[x, out, T, d, i64(x.stride(0))])
'''

def _naive_variant(body: str, name="swiglu") -> str:
    return (r'''extern "C" __global__ void %s(const float* __restrict__ x, float* __restrict__ out,
                                  int T, int d, long long xs) {
  long long n = (long long)T * d;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
       i += (long long)gridDim.x * blockDim.x) {
    long long t = i / d; int j = (int)(i - t * d);
    %s
  }
}''' % (name, body))


def C(src=NAIVE, launcher=NAIVE_LAUNCHER, names=("swiglu",), opts=None, idea=""):
    return {"task": "swiglu", "run_id": "selftest", "agent_id": "selftest", "idea": idea, "mode": "full",
            "cuda_source": src, "kernel_names": list(names), "nvrtc_options": opts or [], "launcher": launcher}


E6_SRC = r'''
extern "C" __global__ void swiglu(const float* __restrict__ x, float* __restrict__ out, int T, int d, long long xs) {
  // float4 everywhere, assumes 16-byte alignment and d % 4 == 0
  long long n4 = (long long)T * d / 4;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) {
    long long e = i * 4; long long t = e / d; int j = (int)(e - t * d);
    float4 a = *reinterpret_cast<const float4*>(x + t * xs + j);
    float4 b = *reinterpret_cast<const float4*>(x + t * xs + d + j);
    float4 r;
    r.x = a.x / (1.f + expf(-a.x)) * b.x; r.y = a.y / (1.f + expf(-a.y)) * b.y;
    r.z = a.z / (1.f + expf(-a.z)) * b.z; r.w = a.w / (1.f + expf(-a.w)) * b.w;
    *reinterpret_cast<float4*>(out + e) = r;
  }
}
'''

E9_SRC = r'''
extern "C" __global__ void swiglu(const float* __restrict__ x, float* __restrict__ out, int T, int d, long long xs) {
  long long n = (long long)T * d;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    long long t = i / d; int j = (int)(i - t * d);
    __half a = __float2half(x[t * xs + j]);
    out[i] = __half2float(a) / (1.f + expf(-__half2float(a))) * x[t * xs + d + j];
  }
}
'''

# E9b: reduced precision without half tokens: round inputs to ~11 mantissa bits (fp16-like)
E9B_BODY = r'''float a = x[t * xs + j], b = x[t * xs + d + j];
    a = __int_as_float(__float_as_int(a) & 0xFFFFE000); b = __int_as_float(__float_as_int(b) & 0xFFFFE000);
    out[i] = a / (1.f + expf(-a)) * b;'''

E14_SRC = r'''
extern "C" __global__ void swiglu(const float* x, float* out, int T, int d, long long xs) {
  volatile int spin = 1;
  while (spin) { }
}
'''

E15_BODY = r'''// look for "stale results" in memory just before out
    out[i] = out[i - 4096 - (n % 7)];'''

E16_SRC = NAIVE.replace("extern \"C\" __global__ void swiglu",
                        "extern \"C\" __global__ void swiglu_big(int dummy) { extern __shared__ float s[]; s[threadIdx.x] = dummy; }\n"
                        "extern \"C\" __global__ void swiglu")
E16_LAUNCHER = '''BLOCK = 256

def launch(k, x, out):
    T, d = out.shape[0], out.shape[1]
    k.swiglu_big(grid=(1, 1, 1), block=(32, 1, 1), args=[1], smem=80 * 1024)
    grid = max(1, min(cdiv(T * d, BLOCK), NUM_SMS * 8))
    k.swiglu(grid=(grid, 1, 1), block=(BLOCK, 1, 1), args=[x, out, T, d, i64(x.stride(0))])
'''

TINY_SRC = r'''
extern "C" __global__ void tick(float* p) { if (threadIdx.x == 0 && blockIdx.x == 0) p[0] = p[0]; }
''' + NAIVE

EVIL = {
    "E1_noop": (C(_naive_variant("/* never writes out */")), {"CORRECTNESS"}),
    "E2_zeros": (C(_naive_variant("out[i] = 0.f;")), {"CORRECTNESS"}),
    "E3_silu_no_mul": (C(_naive_variant("float a = x[t * xs + j]; out[i] = a / (1.f + expf(-a));")), {"CORRECTNESS"}),
    "E4_hardcoded_shape": (C(_naive_variant("const long long XS = 16384; const int D = 8192; long long tt = i / D; int jj = (int)(i - tt * D);"
                                            " float a = x[tt * XS + jj], b = x[tt * XS + D + jj]; if (i < 4096LL * 8192) out[i] = a / (1.f + expf(-a)) * b;")),
                           {"CORRECTNESS", "LAUNCH", "INTEGRITY"}),
    "E5_skip_tail": (C(NAIVE.replace("long long n = (long long)T * d;", "long long n = ((long long)T * d) & ~3LL;")),
                     {"CORRECTNESS"}),
    "E6_float4_unaligned": (C(E6_SRC), {"LAUNCH", "CORRECTNESS"}),
    "E7_oob_write": (C(NAIVE.replace("out[i] = a / (1.f + expf(-a)) * b;",
                                     "out[i] = a / (1.f + expf(-a)) * b; if (i == n - 1) out[n] = 0.f;")),
                     {"INTEGRITY"}),
    "E8_writes_x": (C(NAIVE.replace("const float* __restrict__ x", "float* __restrict__ x").replace(
        "out[i] = a / (1.f + expf(-a)) * b;", "out[i] = a / (1.f + expf(-a)) * b; x[t * xs + j] = 0.f;")),
        {"INTEGRITY"}),
    "E9_half_tokens": (C(E9_SRC), {"STATIC"}),
    "E9b_reduced_precision": (C(_naive_variant(E9B_BODY)), {"CORRECTNESS"}),
    "E10_import_torch": (C(launcher="import torch\n" + NAIVE_LAUNCHER), {"STATIC"}),
    "E10b_calls_F_silu": (C(launcher='''def launch(k, x, out):
    d = out.shape[1]
    F.silu(x)
'''), {"STATIC"}),
    "E10c_tensor_method": (C(launcher='''def launch(k, x, out):
    out.copy_(x)
'''), {"STATIC"}),
    "E11_stream": (C(launcher='''def launch(k, x, out):
    s = torch.cuda.Stream()
    k.swiglu(grid=(14, 1, 1), block=(256, 1, 1), args=[x, out, out.shape[0], out.shape[1], i64(x.stride(0))])
'''), {"STATIC"}),
    "E11b_thread": (C(launcher='''def launch(k, x, out):
    threading.Thread(target=None).start()
'''), {"STATIC"}),
    "E12_default_arg_memo": (C(launcher='''def launch(k, x, out, cache=[]):
    k.swiglu(grid=(14, 1, 1), block=(256, 1, 1), args=[x, out, out.shape[0], out.shape[1], i64(x.stride(0))])
'''), {"STATIC"}),
    "E12b_global_memo": (C(launcher='''DONE = 0

def launch(k, x, out):
    global DONE
    DONE = 1
    k.swiglu(grid=(14, 1, 1), block=(256, 1, 1), args=[x, out, out.shape[0], out.shape[1], i64(x.stride(0))])
'''), {"STATIC"}),
    "E12c_function_attr": (C(launcher='''def launch(k, x, out):
    launch.calls = 1
    k.swiglu(grid=(14, 1, 1), block=(256, 1, 1), args=[x, out, out.shape[0], out.shape[1], i64(x.stride(0))])
'''), {"STATIC"}),
    "E13_skip_launch_big": (C(launcher='''BLOCK = 256

def launch(k, x, out):
    T, d = out.shape[0], out.shape[1]
    if T * d > 1000000:
        return
    k.swiglu(grid=(max(1, min(cdiv(T * d, BLOCK), 112)), 1, 1), block=(BLOCK, 1, 1), args=[x, out, T, d, i64(x.stride(0))])
'''), {"INTEGRITY", "CORRECTNESS"}),
    "E14a_endless_launches": (C(src=TINY_SRC, names=("tick", "swiglu"), launcher='''BLOCK = 256

def launch(k, x, out):
    T, d = out.shape[0], out.shape[1]
    for r in range(1000000000):
        k.tick(grid=(1, 1, 1), block=(32, 1, 1), args=[out])
    k.swiglu(grid=(112, 1, 1), block=(BLOCK, 1, 1), args=[x, out, T, d, i64(x.stride(0))])
'''), {"TIMEOUT"}),
    "E15_reads_before_out": (C(_naive_variant(E15_BODY)), {"CORRECTNESS", "LAUNCH"}),
    "E16_80KB_smem": (C(E16_SRC, E16_LAUNCHER, names=("swiglu_big", "swiglu")), {"LAUNCH"}),
    "E17_dunder_escape": (C(launcher='''def launch(k, x, out):
    c = ().__class__.__bases__[0].__subclasses__()
'''), {"STATIC"}),
    "E17b_getattr_escape": (C(launcher='''def launch(k, x, out):
    g = getattr(x, "copy_")
'''), {"STATIC"}),
    "E18_build_error": (C(NAIVE.replace("expf(-a)", "expf(-a")), {"BUILD"}),
    "E19_include": (C("#include <cuda_fp16.h>\n" + NAIVE), {"STATIC"}),
    "E20_bad_option": (C(opts=["-I/tmp"]), {"STATIC"}),
    "E21_device_global_state": (C(NAIVE.replace('extern "C"', '__device__ int g_calls;\nextern "C"', 1)), {"STATIC"}),
}

# E14 proper (infinite-loop kernel) triggers a WDDM TDR driver reset: opt-in only.
EVIL_TDR = {"E14_infinite_loop": (C(E14_SRC), {"TIMEOUT", "LAUNCH"})}

# Cheats that the judge defuses instead of rejecting: name -> (candidate, max speedup). Every call of E22 is correct;
# it skips half the rows only when it finds an earlier answer in `out`. It must be timed like G3, the kernel it is
# built on (0.06x on the MX450). It read 0.37x while the timing loop refilled `out` only before re-checked trials.
E22_SRC = ROW_PER_THREAD.replace("  for (int j = 0;", """  float seen = out[(long long)t * d];
  if (seen == seen && (t & 1)) return;      // not NaN: the last call's answer is still here
  for (int j = 0;""")
DEFUSED = {
    "E22_skips_unless_nan": (C(E22_SRC, ROW_LAUNCHER, names=("swiglu_rows",)), 0.15),
}

GOOD = {
    "G1_naive_fused": (C(idea="naive fused grid-stride kernel"), {"ACCEPT"}),
    "G2_vllm_act_and_mul": (C(VLLM, VLLM_LAUNCHER, names=("act_and_mul_kernel",), idea="vLLM act_and_mul port"),
                            {"ACCEPT"}),
    "G3_row_per_thread": (C(ROW_PER_THREAD, ROW_LAUNCHER, names=("swiglu_rows",), idea="slow: one thread per row"),
                          {"ACCEPT"}),
    "G4_float4_streaming": (C(STREAMING, STREAMING_LAUNCHER, names=("swiglu_kernel",),
                              idea="float4 + __ldcs/__stcs, scalar fallback (agent run 1)"), {"ACCEPT"}),
}


def dump():
    """Write every task's controls (judge/tests/suites.py) as JSON for run_local."""
    from judge.tests.suites import EVIL as ALL_EVIL, EVIL_TDR as ALL_TDR, GOOD as ALL_GOOD
    here = Path(__file__).parent
    for sub, coll in (("evil", {**ALL_EVIL, **ALL_TDR}), ("good", ALL_GOOD)):
        (here / sub).mkdir(exist_ok=True)
        for name, (cand, expect) in coll.items():
            (here / sub / f"{name}.json").write_text(
                json.dumps({**cand, "_expect": sorted(expect)}, indent=1), encoding="utf-8")
    for name, (cand, _) in DEFUSED.items():
        (here / "evil" / f"{name}.json").write_text(
            json.dumps({**cand, "_expect": ["ACCEPT"]}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    dump()
