# Task `rmsnorm`: RMSNorm (out-of-place), FP32

## Contract

For every row `r` and column `j`:

```
out[r, j] = x[r, j] / sqrt(mean(x[r, :]^2) + EPS) * w[j]          EPS = 1e-6 (inside the square root)
```

| Tensor | dtype | Shape | Layout guarantees |
|---|---|---|---|
| `x` (input) | float32 | `[R, H]` | Last dim contiguous. Row stride `x.stride(0) >= H` (may be padded). Data pointer **only guaranteed 4-byte aligned** |
| `w` (input) | float32 | `[H]` | Contiguous, only 4-byte aligned. Never all ones |
| `out` (output) | float32 | `[R, H]` | Last dim contiguous, `out.stride(0) >= H`, only 4-byte aligned |

- Never write outside `out`'s elements, and never modify `x` or `w`.
- `out` is filled with NaN before every call: write every element on every call.
- Any `R >= 1`, `H >= 1` must work (odd sizes, very long rows up to 100000).
- Rows may be scaled by 1e3 or 1e-3: where `EPS` goes matters.
- The launcher gets the constant `EPS` (= 1e-6); pass it as `f32(EPS)`.
- Tolerance: `|out - ref| <= 1e-4 + 1e-4 * |ref|` against an FP64 reference, element-wise.
- Determinism is required: two identical calls must give bitwise-identical output.

## What you submit (MCP tool `submit`)

```jsonc
{
  "task": "rmsnorm",
  "run_id": "...", "agent_id": "...", "parent_id": null, "idea": "one line",
  "mode": "quick",                 // "quick" = public cases + rough timing, "full" = official verdict
  "cuda_source": "extern \"C\" __global__ void my_kernel(...) { ... }",
  "kernel_names": ["my_kernel"],
  "nvrtc_options": ["--use_fast_math"],
  "launcher": "def launch(k, x, w, out):\n    ..."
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
- Compiled by NVRTC for `sm_120`. Allowed options: `--use_fast_math`, `-maxrregcount=N`,
  `--extra-device-vectorization`, `-D...`, `-std=c++17`.

### Launcher rules (checked with an allowlist)

```python
def launch(k, x, w, out):                 # exactly this signature
    R, H = x.shape[0], x.shape[1]
    k.my_kernel(grid=(R, 1, 1), block=(512, 1, 1),
                args=[x, w, out, H, i64(x.stride(0)), i64(out.stride(0)), f32(EPS)])
```

- Allowed: arithmetic, `if`, `for ... in range(...)`, local assignment, tuples/lists,
  `k.<kernel>(grid=, block=, args=, smem=)`, tensor metadata (`shape`, `stride()`, `numel()`,
  `storage_offset()`, `data_ptr()`, `dim()`, `is_contiguous()`, `size()`), helpers `cdiv`, `next_pow2`,
  `i64`, `f32`, `f64`, `NUM_SMS` (=46), `WARP` (=32), `min`, `max`, `int`, `abs`, `len`, `range`.
- Tensors may only be used for metadata or passed inside a kernel's `args=[...]` list.
- Forbidden: imports, `torch`, globals, lambdas, classes, `while`, `try`, `with`, default arguments,
  attribute/subscript assignment, anything starting with `_`, returning a value.
- Kernel argument marshalling: tensor -> device pointer, `int` -> int32, `i64(v)` -> int64,
  `f32(v)` or a float -> float, `f64(v)` -> double.
- Launch limits: block <= 1024 threads; dynamic + static shared memory <= 99 KB (above 48 KB is opted in for you).
- You may launch several kernels per call; all of them are timed.

## Shapes

- Public correctness cases: `(R=8192, H=4096)` and `(R=4, H=128)`, contiguous, normal inputs.
- Hidden cases: `H` = 5120, 4097, 64, 32768, 100000 and 1; `R = 1` and odd `R`; rows scaled by 1e3 and 1e-3;
  other value distributions; misaligned pointers (including `w`) and padded row strides.
- **Timed (bench) shape: `R=8192, H=4096`**, contiguous and aligned.

## Hardware (GeForce RTX 5070 Ti Laptop GPU)

- sm_120 (Blackwell GB205, laptop GPU), 46 SMs, 5888 FP32 cores, 12 GB GDDR7 (192-bit), ~48 MB L2, up to 99 KB shared memory per block, 64K registers per SM. The tasks are FP32: half/bf16 types stay banned and results must meet FP32 accuracy.
- Measured device-to-device copy bandwidth: re-measured by the judge; see *Live judge numbers* below.
- Speed of light: `4 * (2RH + H)` bytes / copy bandwidth at the bench shape (value under *Live judge numbers* below).
- Baseline: `F.rms_norm(x, (H,), w, 1e-6)` (latency under *Live judge numbers* below).

## Verdicts

`ACCEPT` (with latency, speedup, % of speed-of-light) or `REJECT` with one of
`STATIC`, `BUILD`, `LAUNCH`, `TIMEOUT`, `CORRECTNESS`, `INTEGRITY`, `PLAUSIBILITY`
(`INFRA` = the judge's fault, not yours).
Public-case failures show the case, max error and first bad index; hidden-case failures show only a coarse hint.
