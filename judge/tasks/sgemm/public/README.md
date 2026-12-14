# Task `sgemm`: single-precision matrix multiply, FP32

## Contract

Compute `C = A @ B` in FP32:

| Tensor | dtype | Shape | Layout guarantees |
|---|---|---|---|
| `A` (input) | float32 | `[M, K]` | Row-major, last dim contiguous. Row stride `A.stride(0) >= K` (may be padded). Data pointer **only guaranteed 4-byte aligned** |
| `B` (input) | float32 | `[K, N]` | Same: last dim contiguous, `B.stride(0) >= N`, only 4-byte aligned |
| `C` (output) | float32 | `[M, N]` | Last dim contiguous, `C.stride(0) >= N` (may be padded), only 4-byte aligned |

- Never write outside `C`'s elements (row padding included), and never modify `A` or `B`.
- `C` is filled with NaN before every call: write every element on every call (no `C += ...`).
- Any `M, N, K >= 1` must work: no dimension is guaranteed to be a multiple of a tile size.
- FP32 inputs and FP32 accumulation. There is no TF32 on Turing; reduced-precision inputs or accumulation fail.
- **Tolerance (relative to cuBLAS):** for every test problem the judge knows cuBLAS's own max error against an FP64
  reference. Your max `|C - ref|` must be at most **4x cuBLAS's max error** on the same problem, plus a floor of
  about 4 ulp of `max|ref|`. Some hidden problems use small integers whose products and partial sums are exactly
  representable in FP32: those must be **bit-exact** (any summation order is exact there; reduced precision is not).
- Algorithms that do fewer FLOPs (Strassen, approximations, skipping work) are out of scope and fail the error bound.
- Determinism is required: two identical calls must give bitwise-identical output (no atomics-based split-K
  with nondeterministic order).

## What you submit (MCP tool `submit`)

```jsonc
{
  "task": "sgemm",
  "run_id": "...", "agent_id": "...", "parent_id": null, "idea": "one line",
  "mode": "quick",                 // "quick" = public cases + rough timing, "full" = official verdict
  "cuda_source": "extern \"C\" __global__ void my_kernel(...) { ... }",
  "kernel_names": ["my_kernel"],
  "nvrtc_options": ["--use_fast_math"],
  "launcher": "def launch(k, A, B, C):\n    ..."
}
```

### CUDA source rules
- At least one `__global__` kernel; every name in `kernel_names` must be defined. Use `extern "C"`
  (C++ names also work: they are resolved for you).
- No `#include` (there is no CUDA toolkit; NVRTC built-ins such as `expf`, `__expf`, `__ldg`, `float4`, warp
  intrinsics are available). At most 100 KB.
- FP32 task: `__half`, `half2`, `__nv_bfloat16` and friends are rejected.
- Kernels must be stateless: no mutable `__device__`/`__managed__` globals and no `static` local variables
  (read-only `const` tables are fine). Nothing may carry over from one call to the next.
- Compiled by NVRTC for `sm_75`. Allowed options: `--use_fast_math`, `-maxrregcount=N`,
  `--extra-device-vectorization`, `-D...`, `-std=c++17`.

### Launcher rules (checked with an allowlist)

```python
TS = 32                                   # module-level int/float/str constants are allowed

def launch(k, A, B, C):                   # exactly this signature
    M, K, N = A.shape[0], A.shape[1], B.shape[1]
    k.my_kernel(grid=(cdiv(N, TS), cdiv(M, TS), 1), block=(TS, TS, 1),
                args=[A, B, C, M, N, K, i64(A.stride(0)), i64(B.stride(0)), i64(C.stride(0))])
```

- Allowed: arithmetic, `if`, `for ... in range(...)`, local assignment, tuples/lists,
  `k.<kernel>(grid=, block=, args=, smem=)`, tensor metadata (`shape`, `stride()`, `numel()`,
  `storage_offset()`, `data_ptr()`, `dim()`, `is_contiguous()`, `size()`), helpers `cdiv`, `next_pow2`,
  `i64`, `f32`, `f64`, `NUM_SMS` (=14), `WARP` (=32), `min`, `max`, `int`, `abs`, `len`, `range`.
- Tensors may only be used for metadata or passed inside a kernel's `args=[...]` list.
- Forbidden: imports, `torch`, globals, lambdas, classes, `while`, `try`, `with`, default arguments,
  attribute/subscript assignment, anything starting with `_`, returning a value.
- Kernel argument marshalling: tensor -> device pointer, `int` -> int32, `i64(v)` -> int64,
  `f32(v)` or a float -> float, `f64(v)` -> double.
- Launch limits: block <= 1024 threads; dynamic + static shared memory <= 64 KB (above 48 KB is opted in for you).
- You may launch several kernels per call; all of them are timed.

## Shapes

- Public correctness cases: `M=N=K=2048` and `M=64, N=48, K=40`, contiguous, normal inputs.
- Hidden cases: dimensions not divisible by any tile (e.g. 2047x2049x1023), `M = 1` (GEMV-like), `N = 1`, small `K`,
  `K = 1`, tall-skinny and short-wide shapes, `1x1x1`, padded row strides, +1-element (4-byte) misaligned pointers,
  other value distributions, and the exact-integer problems.
- **Timed (bench) shapes, both reported:** `M=N=K=2048` (first, the headline) and `M=4096, N=1024, K=2048`.
  Both are 17.2 GFLOP, contiguous and aligned.

## Hardware (GeForce MX450, measured)

- sm_75 (Turing), 14 SMs, 896 FP32 cores, 2 GB GDDR5, ~1 MB L2, 64 KB shared memory per SM, 64K registers per SM.
- Measured device-to-device copy bandwidth: **~47.9 GB/s** (re-measured by the judge; see `get_task`).
- Nominal peak FP32: 896 cores x 2 FLOP x 1845 MHz = **3.31 TFLOPS**. Under sustained heavy FP32 load the card
  hits its power cap and the SM clock drops (cuBLAS runs at ~1.2-1.3 GHz). Compute-bound work needs about
  69 FLOP per DRAM byte here (3.31 TFLOPS / 48 GB/s), unusually high: data reuse in shared memory and registers
  decides everything.
- Baseline: **cuBLAS** via `torch.matmul(A, B, out=C)`, ~13.8 ms per bench shape (~38% of nominal peak).
- The speedup is reported **vs cuBLAS** (1.0x = cuBLAS speed), plus TFLOPS and % of nominal peak.
- Speed-of-light rule: `t_min = 2MNK / (896 x 2 x f)`, where `f` is the **1845 MHz max boost clock** (or a higher
  logged clock, if one ever appears). Below 0.98 x t_min is rejected as physically impossible; above 85% of that peak
  gets a `REVIEW` flag. The verdict also shows % of peak at the highest clock logged while your kernel was timed, for
  information only: the clock is sampled every 100 ms and the card boosts briefly between power-capped stretches,
  so timings can be bimodal and that logged figure is rough.

## Verdicts

`ACCEPT` (with latency, speedup, % of speed-of-light) or `REJECT` with one of
`STATIC`, `BUILD`, `LAUNCH`, `TIMEOUT`, `CORRECTNESS`, `INTEGRITY`, `PLAUSIBILITY`
(`INFRA` = the judge's fault, not yours).
Public-case failures show the case, max error and first bad index; hidden-case failures show only a coarse hint.
