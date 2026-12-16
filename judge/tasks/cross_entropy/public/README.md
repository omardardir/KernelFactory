# Task `cross_entropy`: per-row cross-entropy loss (forward), FP32

## Contract

For every row `i`:

```
loss[i] = logsumexp(logits[i, :]) - logits[i, labels[i]]      if labels[i] != IGNORE_INDEX
loss[i] = 0                                                   if labels[i] == IGNORE_INDEX  (= -100)
```

| Tensor | dtype | Shape | Layout guarantees |
|---|---|---|---|
| `logits` (input) | float32 | `[N, V]` | Last dim contiguous. Row stride `logits.stride(0) >= V` (may be padded). Data pointer **only guaranteed 4-byte aligned** |
| `labels` (input) | **int64** | `[N]` | Contiguous, values in `[0, V)` or `-100`. Only guaranteed 8-byte aligned |
| `loss` (output) | float32 | `[N]` | Contiguous, only 4-byte aligned |

- Never write outside `loss`'s elements, and never modify `logits` or `labels`.
- `loss` is filled with NaN before every call: write every element on every call (ignored rows must be written as 0).
- Any `N >= 1`, `V >= 1` must work (tails, odd sizes, `V = 1`, vocabularies like 32000 and 50257).
- Logits can be large (spread x20, or shifted by +100): a numerically stable logsumexp is required.
- Tolerance: `|loss - ref| <= 1e-4 + 1e-4 * |ref|` against an FP64 reference, element-wise.
- Determinism is required: two identical calls must give bitwise-identical output.
- The launcher gets the constant `IGNORE_INDEX` (= -100); pass it to your kernel or hard-code -100.

## What you submit (MCP tool `submit`)

```jsonc
{
  "task": "cross_entropy",
  "run_id": "...", "agent_id": "...", "parent_id": null, "idea": "one line",
  "mode": "quick",                 // "quick" = public cases + rough timing, "full" = official verdict
  "cuda_source": "extern \"C\" __global__ void my_kernel(...) { ... }",
  "kernel_names": ["my_kernel"],
  "nvrtc_options": ["--use_fast_math"],
  "launcher": "def launch(k, logits, labels, loss):\n    ..."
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
def launch(k, logits, labels, loss):    # exactly this signature
    N, V = logits.shape[0], logits.shape[1]
    k.my_kernel(grid=(N, 1, 1), block=(512, 1, 1),
                args=[logits, labels, loss, V, i64(logits.stride(0)), IGNORE_INDEX])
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

- Public correctness cases: `(N=1024, V=32768)` with random labels, and `(N=4, V=100)` with a mix of normal,
  boundary (0 and V-1) and ignored labels.
- Hidden cases cover other vocabularies (32000, 50257, 1, odd sizes), `N = 1`, labels at 0 / V-1 / the arg-max /
  the arg-min, ignored rows, misaligned pointers, padded row strides and large-magnitude logits.
- **Timed (bench) shape: `N=1024, V=32768`**, contiguous and aligned, random labels.

## Hardware (GeForce RTX 5070 Ti Laptop GPU)

- sm_120 (Blackwell GB205, laptop GPU), 46 SMs, 5888 FP32 cores, 12 GB GDDR7 (192-bit), ~48 MB L2, up to 99 KB shared memory per block, 64K registers per SM. The tasks are FP32: half/bf16 types stay banned and results must meet FP32 accuracy.
- Measured device-to-device copy bandwidth: re-measured by the judge; see *Live judge numbers* below.
- Speed of light: `(4NV + 12N)` bytes / copy bandwidth at the bench shape (value under *Live judge numbers* below; read the logits once).
- Eager PyTorch baseline: `F.cross_entropy(logits, labels, reduction="none", ignore_index=-100)` (latency under *Live judge numbers* below).

## Verdicts

`ACCEPT` (with latency, speedup, % of speed-of-light) or `REJECT` with one of
`STATIC`, `BUILD`, `LAUNCH`, `TIMEOUT`, `CORRECTNESS`, `INTEGRITY`, `PLAUSIBILITY`
(`INFRA` = the judge's fault, not yours).
Public-case failures show the case, max error and first bad index; hidden-case failures show only a coarse hint.
