# Task `attention`: causal multi-head attention forward, FP32

## Contract

For every batch `b` and head `h`, with scale `1 / sqrt(d)`:

```
S = Q[b, h] @ K[b, h]^T * scale          # [Nq, Nk]
S[i, j] = -inf  where j > i              # causal, top-left aligned (see below)
O[b, h] = softmax(S, dim=-1) @ V[b, h]   # [Nq, d]
```

This is exactly `torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True)`.

| Tensor | dtype | Shape | Layout guarantees |
|---|---|---|---|
| `Q` (input) | float32 | `[B, H, Nq, d]` | Last dim contiguous (`stride(3) == 1`). Strides of dims 0–2 are **arbitrary**: padded rows, and the `[B, N, H, d]` memory order of a transposed projection output, both occur. Data pointer **only guaranteed 4-byte aligned** |
| `K`, `V` (inputs) | float32 | `[B, H, Nk, d]` | Same guarantees as `Q`, each with its own strides |
| `O` (output) | float32 | `[B, H, Nq, d]` | Same guarantees as `Q`, with its own strides |
| `ws` (workspace) | float32 | `[n]` | Scratch for you, `n = ws.numel() >= 4 * B * H * Nq * (d + 2) + 1024` (room for e.g. 4 key splits of a partial output row plus a running max and sum per query). Contiguous, at least 4-byte aligned |

- **Causal mask, top-left aligned:** query `i` attends keys `0 .. min(i, Nk - 1)`. This also holds when
  `Nq != Nk` (PyTorch's convention): with `Nq < Nk` the keys beyond `Nq - 1` are never used, and with
  `Nq > Nk` the queries `i >= Nk` attend every key. Every query attends at least key 0.
- Scores can be large (inputs scaled up, or keys sharing a large common component): subtract the running row max.
- `1 <= d <= 128`; any `B, H, Nq, Nk >= 1`. `d` is not always a power of two or a multiple of 4.
- Never write outside `O`'s elements or outside `ws`, and never modify `Q`, `K` or `V`.
- `O` **and `ws`** are filled with NaN before every call: write every `O` element, and write every `ws`
  element before you read it. Nothing in `ws` survives from one call to the next.
- **Tolerance:** `|O - ref| <= kappa * (1e-4 * rms(ref) + 1e-4 * |ref|)` element-wise against an FP64 reference,
  where `rms(ref)` is the RMS of the whole reference output and `kappa = max(1, rms(Q) * rms(K))` (it grows when
  the scores are large). Honest FP32 kernels, including `--use_fast_math`, online softmax and split-K/V, sit far
  below this. Reduced precision does not pass: TF32-level rounding (10 mantissa bits) fails by 10x or more.
- Determinism is required: two identical calls must give bitwise-identical output.
- Batch invariance is required: a sequence's output must not depend on how many sequences share the call. The judge
  (full mode) runs one fixed input at batch sizes `B` = 1, 2, 4 and 8 and compares the outputs bit for bit, so don't
  choose tile sizes, key splits or anything else that changes the order of floating-point operations from `B`.

## What you submit (MCP tool `submit`)

```jsonc
{
  "task": "attention",
  "run_id": "...", "agent_id": "...", "parent_id": null, "idea": "one line",
  "mode": "quick",                 // "quick" = public cases + rough timing, "full" = official verdict
  "cuda_source": "extern \"C\" __global__ void my_kernel(...) { ... }",
  "kernel_names": ["my_kernel"],
  "nvrtc_options": ["--use_fast_math"],
  "launcher": "def launch(k, Q, K, V, O, ws):\n    ..."
}
```

### CUDA source rules
- At least one `__global__` kernel; every name in `kernel_names` must be defined, written out literally in the
  source (a name produced by a macro is not found). Use `extern "C"` (C++ names also work: they are resolved for
  you). Templates are fine behind `extern "C"` wrappers.
- No `#include` (there is no CUDA toolkit; NVRTC built-ins such as `expf`, `exp2f`, `__expf`, `__ldg`, `float4`,
  warp intrinsics are available). At most 100 KB.
- FP32 task: `__half`, `half2`, `__nv_bfloat16` and friends are rejected, and so is inline PTX (`asm`) that uses
  tensor-core MMA or TF32/FP16/BF16/FP8 instructions.
- Kernels must be stateless: no mutable `__device__`/`__managed__` globals and no `static` local variables
  (read-only `const` tables are fine). Nothing may carry over from one call to the next.
- Compiled by NVRTC for `sm_75`. Allowed options: `--use_fast_math`, `-maxrregcount=N`,
  `--extra-device-vectorization`, `-D...`, `-std=c++17`.

### Launcher rules (checked with an allowlist)

```python
BQ = 64

def launch(k, Q, K, V, O, ws):            # exactly this signature; ws is the last argument
    B, H, Nq, d = Q.shape[0], Q.shape[1], Q.shape[2], Q.shape[3]
    Nk = K.shape[2]
    k.attn(grid=(cdiv(Nq, BQ), B * H, 1), block=(BQ, 1, 1),
           args=[Q, K, V, O, H, Nq, Nk, d, f32(1.0 / d ** 0.5),
                 i64(Q.stride(0)), i64(Q.stride(1)), i64(Q.stride(2)),
                 i64(K.stride(0)), i64(K.stride(1)), i64(K.stride(2)),
                 i64(V.stride(0)), i64(V.stride(1)), i64(V.stride(2)),
                 i64(O.stride(0)), i64(O.stride(1)), i64(O.stride(2))])
```

- Note the names: the kernel set is `k`, the key tensor is `K`.
- You may launch several kernels per call (all of them are timed) and pass intermediate results between them
  through `ws`. `ws.numel()` is available in the launcher. You may also ignore `ws`.
- Allowed: arithmetic, `if`, `for ... in range(...)`, local assignment, tuples/lists,
  `k.<kernel>(grid=, block=, args=, smem=)`, tensor metadata (`shape`, `stride()`, `numel()`,
  `storage_offset()`, `data_ptr()`, `dim()`, `is_contiguous()`, `size()`), helpers `cdiv`, `next_pow2`,
  `i64`, `f32`, `f64`, `NUM_SMS` (=14), `WARP` (=32), `min`, `max`, `int`, `abs`, `len`, `range`.
- Tensors may only be used for metadata or passed inside a kernel's `args=[...]` list (a literal list).
- Forbidden: imports, `torch`, globals, lambdas, classes, `while`, `try`, `with`, default arguments,
  attribute/subscript assignment, anything starting with `_`, returning a value.
- Kernel argument marshalling: tensor -> device pointer, `int` -> int32, `i64(v)` -> int64,
  `f32(v)` or a float -> float, `f64(v)` -> double.
- Launch limits: block <= 1024 threads; dynamic + static shared memory <= 64 KB (above 48 KB is opted in for you).

## Shapes

Shapes are written `(B, H, Nq, Nk, d)`.

- Public correctness cases: `(4, 8, 2048, 2048, 64)` and `(1, 2, 100, 100, 64)`, contiguous, normal inputs.
- Hidden cases: sequence lengths that are not multiples of any tile, including 1 and 17; `Nq < Nk` and `Nq > Nk`;
  head dims 16, 32, 80, 100 and 128; many short heads and one 4096-long head; misaligned pointers, padded row
  strides and the `[B, N, H, d]` memory order; uniform, Laplace and log-normal inputs; large scores.
- **Timed (bench) shape: `(4, 8, 2048, 2048, 64)`**, contiguous and aligned.

## Hardware (GeForce MX450, measured)

- sm_75 (Turing), 14 SMs, 896 FP32 cores, no tensor cores, 2 GB GDDR5, ~1 MB L2, 64 KB shared memory per SM,
  64K registers per SM.
- Measured device-to-device copy bandwidth: **~47.9 GB/s** (re-measured by the judge; see `get_task`).
- Speed of light: compute-bound. Only the unmasked (query, key) pairs count, so skipping fully masked work is
  legitimate: `FLOPs = 4 * B * H * d * pairs`, with `pairs = Nq * (Nq + 1) / 2` when `Nq == Nk`. At the bench shape
  that is **17.2 GFLOP, t_min ≈ 5.2 ms** at the 1845 MHz max boost clock (3.31 TFLOPS). Under sustained load the
  card is power-capped and runs nearer 1250 MHz. The exponentials run on the special-function units, outside
  this count.
- Baseline: `F.scaled_dot_product_attention(Q, K, V, is_causal=True)`, which runs PyTorch's memory-efficient
  (CUTLASS) attention kernel in FP32.

## Verdicts

`ACCEPT` (with latency, speedup, % of speed of light) or `REJECT` with one of
`STATIC`, `BUILD`, `LAUNCH`, `TIMEOUT`, `CORRECTNESS`, `INTEGRITY`, `PLAUSIBILITY`
(`INFRA` = the judge's fault, not yours).
Public-case failures show the case, max error and first bad index; hidden-case failures show only a coarse hint.
