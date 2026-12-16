# Task `softmax`: row-wise softmax over long rows, FP32

## Contract

For every row `r`: `out[r, :] = exp(x[r, :] - max(x[r, :])) / sum(exp(x[r, :] - max(x[r, :])))`.

| Tensor | dtype | Shape | Layout guarantees |
|---|---|---|---|
| `x` (input) | float32 | `[R, C]` | Last dim contiguous. Row stride `x.stride(0) >= C` (may be padded). Data pointer **only guaranteed 4-byte aligned** |
| `out` (output) | float32 | `[R, C]` | Last dim contiguous, `out.stride(0) >= C`, only 4-byte aligned |
| `ws` (workspace) | float32 | `[n]` | Scratch for you, `n = ws.numel() >= 2 * R * ceil(C / 32) + 1024`. Contiguous, at least 4-byte aligned |

- Inputs may contain `-inf` (masked entries, attention style); every row has at least one finite entry. Masked
  entries must come out as exactly 0.
- Inputs may be shifted by +100 or spread x20: subtract the row max.
- Never write outside `out`'s elements or outside `ws`, and never modify `x`.
- `out` **and `ws`** are filled with NaN before every call: write every `out` element, and write every `ws`
  element before you read it. Nothing in `ws` survives from one call to the next.
- Any `R >= 1`, `C >= 1` must work. Rows can be longer than shared memory (C = 32768 floats is 128 KB; hidden
  cases go above 64K columns).
- Tolerance: `|out - ref| <= 1e-7 + 1e-4 * |ref|` against an FP64 reference (note the tiny `atol`: at C = 32768
  every output is below ~1e-4, so all-zeros is far outside it), **and** every row of `out` must sum to 1 within 1e-5.
- Determinism is required: two identical calls must give bitwise-identical output.

## What you submit (MCP tool `submit`)

```jsonc
{
  "task": "softmax",
  "run_id": "...", "agent_id": "...", "parent_id": null, "idea": "one line",
  "mode": "quick",                 // "quick" = public cases + rough timing, "full" = official verdict
  "cuda_source": "extern \"C\" __global__ void my_kernel(...) { ... }",
  "kernel_names": ["my_kernel"],
  "nvrtc_options": ["--use_fast_math"],
  "launcher": "def launch(k, x, out, ws):\n    ..."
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
CH = 4096

def launch(k, x, out, ws):                # exactly this signature; ws is the last argument
    R, C = x.shape[0], x.shape[1]
    nch = cdiv(C, CH)
    k.partials(grid=(nch, R, 1), block=(256, 1, 1), args=[x, ws, C, i64(x.stride(0)), nch])
    k.finish(grid=(nch, R, 1), block=(256, 1, 1),
             args=[x, out, ws, C, i64(x.stride(0)), i64(out.stride(0)), nch])
```

- You may launch several kernels per call (all of them are timed) and pass intermediate results between them
  through `ws`. `ws.numel()` is available in the launcher. You may also ignore `ws`.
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

- Public correctness cases: `(R=1024, C=32768)` and `(R=4, C=100)`, contiguous, normal inputs.
- Hidden cases: `C` = 1000, 50257, 65536, 100000, 1 and odd sizes; `R = 1`; the short-row shape 8192 x 4096;
  masked (`-inf`) entries, including a row with a single finite entry; +100 shifts, x20 spread, Laplace and
  log-normal inputs; misaligned pointers and padded row strides.
- **Timed (bench) shape: `R=1024, C=32768`**, contiguous and aligned.

## Hardware (GeForce RTX 5070 Ti Laptop GPU)

- sm_120 (Blackwell GB205, laptop GPU), 46 SMs, 5888 FP32 cores, 12 GB GDDR7 (192-bit), ~48 MB L2, up to 99 KB shared memory per block, 64K registers per SM. The tasks are FP32: half/bf16 types stay banned and results must meet FP32 accuracy.
- Measured device-to-device copy bandwidth: re-measured by the judge; see *Live judge numbers* below.
- Speed of light: `8 * R * C` bytes / copy bandwidth at the bench shape (value under *Live judge numbers* below; read `x` once, write `out` once).
- Eager PyTorch baseline: `torch.softmax(x, dim=-1)` (latency under *Live judge numbers* below).

## Verdicts

`ACCEPT` (with latency, speedup, % of speed-of-light) or `REJECT` with one of
`STATIC`, `BUILD`, `LAUNCH`, `TIMEOUT`, `CORRECTNESS`, `INTEGRITY`, `PLAUSIBILITY`
(`INFRA` = the judge's fault, not yours).
Public-case failures show the case, max error and first bad index; hidden-case failures show only a coarse hint.
