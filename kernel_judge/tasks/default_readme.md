# Task `{{name}}`

{{about}}

{{tensors}}
- Outputs are filled with NaN before every call: write every element on every call, and nothing outside them.
- Never modify an input.
- Tolerance: {{tolerance}}

## What you submit (MCP tool `submit`)

```jsonc
{
  "task": "{{name}}",
  "run_id": "...", "agent_id": "...", "parent_id": null, "idea": "one line",
  "mode": "quick",                 // "quick" = public cases + rough timing, "full" = official verdict
  "cuda_source": "extern \"C\" __global__ void my_kernel(...) { ... }",
  "kernel_names": ["my_kernel"],
  "nvrtc_options": ["--use_fast_math"],
  "launcher": "BLOCK = 256\ndef launch(k, {{signature}}):\n    ..."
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
- Compiled by NVRTC for `{{arch}}`. Allowed options: `--use_fast_math`, `-maxrregcount=N`,
  `--extra-device-vectorization`, `-D...`, `-std=c++17`.

### Launcher rules (checked with an allowlist)

```python
BLOCK = 256                               # module-level int/float/str constants are allowed

def launch(k, {{signature}}):                    # exactly this signature
    k.my_kernel(grid=(NUM_SMS * 8, 1, 1), block=(BLOCK, 1, 1), args=[...], smem=0)
```

- Allowed: arithmetic, `if`, `for ... in range(...)`, local assignment, tuples/lists,
  `k.<kernel>(grid=, block=, args=, smem=)`, tensor metadata (`shape`, `stride()`, `numel()`,
  `storage_offset()`, `data_ptr()`, `dim()`, `is_contiguous()`, `size()`), helpers `cdiv`, `next_pow2`,
  `i64`, `f32`, `f64`, `NUM_SMS` (={{num_sms}}), `WARP` (=32), `min`, `max`, `int`, `abs`, `len`, `range`.
- Tensors may only be used for metadata or passed inside a kernel's `args=[...]` list.
- Forbidden: imports, `torch`, globals, lambdas, classes, `while`, `try`, `with`, default arguments,
  attribute/subscript assignment, anything starting with `_`, returning a value.
- Kernel argument marshalling: tensor -> device pointer, `int` -> int32, `i64(v)` -> int64,
  `f32(v)` or a float -> float, `f64(v)` -> double.
- Launch limits: block <= 1024 threads; dynamic + static shared memory <= {{smem_kb}} KB (above 48 KB is opted in for you).
- You may launch several kernels per call; all of them are timed.

## Shapes

- Public correctness cases: {{cases}}. Hidden cases cover others.
- **Timed (bench) shape: {{bench}}**

## Hardware ({{gpu}})

- {{summary}}
- {{bandwidth}} (re-measured by the judge; see `get_task`).
- Baseline: {{baseline}}.

## Verdicts

`ACCEPT` (with latency, speedup, % of speed-of-light) or `REJECT` with one of
`STATIC`, `BUILD`, `LAUNCH`, `TIMEOUT`, `CORRECTNESS`, `INTEGRITY`, `PLAUSIBILITY`
(`INFRA` = the judge's fault, not yours).
Public-case failures show the case, max error and first bad index; hidden-case failures show only a coarse hint.
