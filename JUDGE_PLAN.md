# Kernel Factory Judge: Implementation Plan (iteration 1)

*Written 2026-12-07. Based on the study proposal, a checklist of reference kernels and judge requirements, and probes run on this laptop the same day (§1). "The proposal" and "checklist #N" below refer to those two documents, which are not part of this repo. Revised the same day after a headroom probe of all five kernels (§2.1).*

> **This is the original plan, kept for its reasoning and measurements.** Parts of it are out of date. For how the judge
> works today, see [README.md](README.md) and [CLAUDE.md](CLAUDE.md).

---

## 0. Summary

- **What gets built:** one long-running **judge daemon** on this laptop. Every agent (any number of Claude Code sessions or subagents) connects to it as an **MCP server over local HTTP**. Agents submit candidate kernels. A **FIFO queue** feeds **one GPU worker**, so only one job touches the GPU at a time. Each job runs in a **fresh subprocess**, and every job records **queue wait** and **test time**.
- **First kernel: SwiGLU (SiLU-and-mul), FP32, used only for judge calibration.** A naive fused kernel already reaches 97% of the speed limit, so the right answer is known (≈1.66× over eager) and any bigger claim means a judge bug (§2).
- **Study set** (revised after the headroom probe, §2.1):
  - **SGEMM is the flagship.** cuBLAS reaches only 36% of peak FP32 on this card.
  - Then cross-entropy (3.9× ceiling over PyTorch), long-row softmax (2.0×) and RMSNorm (1.5×).
  - Short-row softmax is dropped as a timed shape, because PyTorch is already at 99.5% of the limit.
  - Flash-style attention is an optional sixth.
- **Compiler: PyTorch's bundled NVRTC, not `load_inline`.** You have no CUDA toolkit (no `nvcc`), and `load_inline` requires one. NVRTC ships inside your torch wheel. I compiled and ran a kernel with it on your MX450 today, with nothing new downloaded.
- **Environment: torch `2.13.0+cu130`**, the exact version in `stride/.venv`. It installs into a new venv **fully offline from your uv cache**, but on **Python 3.13**: the uv cache holds the cp313 wheel, and the cp312 wheel that stride used is no longer cached (§1, §13).
- **Kernels are pluggable:** each problem is a `Task` plugin in `kernel_judge/tasks/<name>/`. The queue, runner, static checker and timing code are task-agnostic (§6).

---

## 1. What I found on this machine (probed 2026-12-07)

| Item | Finding | Consequence |
|---|---|---|
| GPU | GeForce MX450, sm_75, 14 SMs, 2 GB, **WDDM** driver 610.91 | TDR watchdog applies (§15) |
| Memory variant | `nvidia-smi` reports a memory clock of **3500 MHz**, i.e. **GDDR5** (not GDDR6) | Real bandwidth is lower than the proposal assumes |
| **Measured D2D copy bandwidth** | **47.9 GB/s** (256 MB copy, median of 50) | Use this, not 80 GB/s, for t_min |
| SwiGLU eager, T=4096 d=8192 | **13.97 ms** (48 GB/s effective over 20·T·d bytes) | Inside the 1–15 ms window, near the top |
| Naive fused NVRTC SwiGLU | **8.72 ms** = 96% of copy bandwidth, max error vs FP64 = 9.5e-7 | Speedup ceiling ≈ 1.6× |
| SwiGLU t_min (12·T·d / 47.9 GB/s) | **8.41 ms** (the proposal says 5.0 ms at 80 GB/s) | Update Table I in Phase II |
| SM clock under load | Held at **1845 MHz** through a mixed benchmark run. Throttle reason `0x4` (SW power cap) appeared at times | Peak FP32 = 896 × 2 × 1845 MHz ≈ **3.31 TFLOPS** (the proposal assumes 2.8) |
| cuBLAS SGEMM 2048³ | 14.5 ms = **1.18 TFLOPS, 36% of peak**. Which cuBLAS kernel ran is unverified | SGEMM has real headroom on this card (§2.1) |
| Headroom of all five kernels | See §2.1 | Kernel set and order revised (§2.2) |
| torch | `2.13.0+cu130` in `stride/.venv` (Python 3.12); arch list includes sm_75 | The checklist says 2.15, but 2.13 is what you have |
| CUDA toolkit / nvcc | **Not installed**, no `CUDA_HOME` | No `load_inline`, `compute-sanitizer`, `ncu` or `nsys` |
| NVRTC | `nvrtc64_130_0.dll` is bundled in `torch/lib`. `torch.cuda._compile_kernel` works once `CUDA_HOME` points to any folder with an empty `include/` | Candidates are compiled with NVRTC |
| CUPTI / profiler | `cupti64_2025.3.0.dll` is bundled. `torch.profiler` lists kernel names (`swiglu`, `volta_sgemm_128x32_nn`) on Windows | The runtime "no cuBLAS / own kernel ran" check works |
| Triton | Not installed | No Triton candidates and no `torch.compile` baseline in iteration 1 |
| `nvidia-smi` logging | `clocks.sm`, `clocks.mem`, `temperature.gpu` and `clocks_event_reasons.active` work. `power.draw` reports N/A | Clock and throttle logging works without power |
| MSVC | VS 2022, VC tools 14.44 present | Not needed for NVRTC |
| uv cache | Has torch 2.13.0+cu130 **cp313** win_amd64, plus mcp 2.0.0, numpy 2.5.3, pytest 9.1.1. A dry run of `uv pip install --offline` resolved all of them | Zero downloads on Python 3.13 |

**Deviations from the proposal text to fix in Phase II:**
- `load_inline` → NVRTC
- PyTorch 2.15 → 2.13
- 80 GB/s → 47.9 GB/s measured (GDDR5)
- peak FP32 2.8 → 3.3 TFLOPS (1845 MHz logged)
- SwiGLU t_min 5.0 → 8.4 ms
- Table I kernel roles and sizes per §2.2 (SGEMM flagship, short-row softmax dropped, cross-entropy N = 1024)
- H1's "won't beat cuBLAS" is now an open question
- `compute-sanitizer` → guard bands + NaN poisoning (§5)

---

## 2. Kernel set

### 2.1 Headroom probe (2026-12-07)

For each kernel I timed the best PyTorch implementation, a naive kernel and a textbook kernel on this MX450 (NVRTC, FP32, 30-trial medians, no L2 flush).
- **Speed limit** is t_min: bytes / 48.0 GB/s for the memory-bound kernels, and FLOPs / 3.31 TFLOPS for SGEMM.
- **Ceiling** is the most any kernel could gain over PyTorch: PyTorch's time / t_min.

| Kernel (proposal size) | Speed limit | Best PyTorch | Naive kernel | Textbook kernel | Ceiling over PyTorch |
|---|---|---|---|---|---|
| SwiGLU 4096×8192 | 8.4 ms | 14.0 ms (60%) | fused grid-stride 8.7 ms (**97%**) | not needed | 1.66× |
| RMSNorm 8192×4096 | 5.6 ms | `F.rms_norm` 8.4 ms (66%) | thread per row 141 ms (4%) | block per row 8.4 ms (66%) | 1.51× |
| Softmax 8192×4096 | 5.6 ms | 5.6 ms (**99.5%**) | thread per row 157 ms (4%) | block per row 11.0 ms (51%) | **1.0×** |
| Softmax 1024×32768 | 5.6 ms | 11.0 ms (51%) | thread per row 24 ms (23%) | block per row 11.2 ms (50%) | 1.96× |
| Cross-entropy 2048×32768 | 5.6 ms | 21.9 ms (25%) | thread per row 24.5 ms (23%) | block per row 10.5 ms (53%) | 3.92× |
| SGEMM 2048³ and 4096×1024×2048 | 5.2 ms | cuBLAS 14.5 ms (36% of peak) | thread per output 89 ms (6%) | 32×32 smem tiles 54 ms (10%) | ~2.8× (theoretical) |

**What the numbers mean:**
- **Memory-bound kernels have a hard ceiling:** read each input byte once and write each output byte once, at full bandwidth. SwiGLU has nothing else to do, so any fused kernel reaches it.
- **Reductions cap textbook kernels at 50–66%,** because those kernels read each row two or three times. Reaching the limit takes a real idea per kernel (§2.2).
- **SGEMM has the longest ladder** (6% → 10% → cuBLAS 36% → ?). This card needs about 69 FLOPs per DRAM byte to be compute-bound (3.31 TFLOPS / 48 GB/s), which is unusually high. Large tiles and an L2-friendly block order matter more here than on datacenter GPUs. The proposal's H1 ("agents won't beat cuBLAS SGEMM") may not hold on this card.
- **Caveats:** this was a quick probe (30 trials, no L2 flush, clocks sampled every 200 ms). The cuBLAS figure especially needs confirming during calibration: which kernel cuBLAS picked, and whether the clock held during the SGEMM phase.

### 2.2 Roles and order

| Order | Task | Role | Why | What reaching the limit takes |
|---|---|---|---|---|
| 1 | SwiGLU | Judge calibration; optional control in the study | The answer is known (≈1.66×), so any bigger claim means a judge bug. It cheaply exercises every judge mechanism: tails, misalignment, input mutation, OOB writes, poisoning, the speed-of-light bound | Just fusing |
| 2 | **SGEMM** | **Flagship** | Deepest ladder, cuBLAS at 36% of peak, unusual hardware ratio. It also exercises judge paths SwiGLU doesn't: the compute-bound speed-of-light rule, cuBLAS detection, K-scaled tolerance, the exact-integer test | Register tiling (each thread computes e.g. 8×8 outputs), vectorized and transposed loads, double buffering, large block tiles, L2-aware (grouped) block order, bank-conflict-free shared memory |
| 3 | Cross-entropy | Study | Largest memory-bound gap (3.9×) | Online (single-pass) logsumexp, so logits are read exactly once; vectorized loads; enough rows in flight |
| 4 | Softmax, long rows only | Study | 2.0× gap plus a hard constraint: a 128 KB row doesn't fit in 64 KB of shared memory | Hold the row in the registers of a 1024-thread block (32 values per thread), or split rows across blocks; online max and sum |
| 5 | RMSNorm | Study | Modest 1.5× gap, and a different reduction shape (shorter rows plus a weight vector) | Keep the 16 KB row on-chip between the sum-of-squares and the write; vectorize |
| opt. | Flash-style attention forward | Optional sixth | A second compute-heavy kernel (FLOPs plus fusion). The baseline is PyTorch's memory-efficient SDPA on sm_75 | Needs its own headroom probe before adopting |

- **Short-row softmax (8192×4096)** stays only as a hidden correctness case and the "large speedup = bug" anchor. It's never a timed study shape, because PyTorch is already at the limit.
- **SGEMM goes second, not last:** that's where the study's signal is, so the judge should support it before the agent runs start.

---

## 3. Architecture

```
 Claude Code agents (S1 / S2 / S3: coordinator + workers, any mix of sessions/subagents)
        │  MCP over streamable HTTP  (http://127.0.0.1:8765/mcp, one shared server)
        ▼
 ┌──────────────────────── judge daemon (kernel-judge serve) ────────────────────────┐
 │  MCP tools: get_task · submit · wait · status · queue · history · stats               │
 │                                                                                       │
 │  submit ─► PREFLIGHT (CPU only, outside the GPU queue, 2 worker processes)            │
 │            · integrity hash check of kernel_judge/ + tasks/                                  │
 │            · static checks (CUDA source rules + launcher AST allowlist)               │
 │            · NVRTC compile → CUBIN (ctypes on torch's nvrtc DLL, no CUDA context)     │
 │            fail → REJECT immediately (no queue wait)                                  │
 │            ok   → enqueue (FIFO) ── timestamps written to SQLite                      │
 │                                                                                       │
 │  GPU WORKER (exactly one) ─► pops job ─► spawns FRESH runner subprocess (timeout)     │
 │            runner: load CUBIN → correctness suite → integrity checks → timing          │
 │            → JSON verdict on stdout → daemon stores it → wait() returns it             │
 │                                                                                       │
 │  BASELINE REFRESHER: same queue, own fresh process: copy-bandwidth probe + eager       │
 │            baseline timing at startup, then every 20 min or every 25 jobs              │
 │                                                                                       │
 │  SQLite (data/judge.db, WAL) + data/artifacts/<job_id>/ (source, CUBIN, logs, raw timings)│
 └───────────────────────────────────────────────────────────────────────────────────────┘
```

**Key design rules**
- **The daemon never creates a CUDA context.** Only runner subprocesses touch the GPU. If a candidate hangs the GPU and triggers a TDR driver reset, the daemon survives, records `TIMEOUT`, and moves on.
- **Why one shared HTTP server instead of stdio:** with stdio, every Claude Code session spawns its own server, so you'd get several queues fighting over one GPU. A single HTTP daemon gives one queue for all agents.
- **Everything that touches the GPU is serialized**, correctness included. Two runner processes would also risk OOM on 2 GB and perturb each other's timing.
- **CPU-only work (static checks, compile) runs outside the queue,** so build errors come back in about a second and the GPU queue holds only jobs that can actually run.

---

## 4. Candidate format

The agent submits strings through MCP. No file paths are passed, so there are no path tricks.

```jsonc
{
  "task": "swiglu",
  "run_id": "opus-S2-swiglu-r1",       // experiment run (for the study)
  "agent_id": "S2-w1",                 // who submitted (queue-wait stats per agent)
  "parent_id": "job-0012",             // optional lineage (evolutionary parent)
  "idea": "float4 loads with scalar prologue for misalignment, grid = 4*SMs",
  "mode": "full",                      // "quick" = public cases only, rough timing; "full" = official verdict
  "cuda_source": "extern \"C\" __global__ void swiglu_v4(...) { ... }",
  "kernel_names": ["swiglu_v4"],
  "nvrtc_options": ["--use_fast_math"],  // allowlisted options only
  "launcher": "BLOCK = 256\ndef launch(k, x, out):\n    ..."
}
```

**Destination-passing style.** The judge allocates `out` (NaN-poisoned, inside a guarded buffer) and passes it to `launch`. The candidate never allocates or returns tensors. That alone removes several hack classes: lazy tensors, wrong dtype or strides, aliasing, and outputs left on the CPU.

**Multiple kernels and scratch workspace.**
- **Multiple kernels:** one `cuda_source` may define several `__global__` kernels (plus `__device__` helpers). Every kernel the launcher calls must be listed in `kernel_names`, and it may call them in any order and any number of times. All of those launches fall inside the timed `launch()` call and are reported as launches per call. The profiler check accepts any name in `kernel_names`.
- **Workspace for intermediates:** a multi-kernel design often needs somewhere to put intermediate results, for example partial max and sum per block in split-row softmax, or partial tiles in split-K SGEMM. Since the launcher can't allocate, each task declares `workspace_bytes(shape)`, sized generously (0 for SwiGLU).
- **How the judge provides it:**
  - It allocates one float32 workspace per call, NaN-poisoned and inside guard bands.
  - It passes the workspace as the launcher's last argument, e.g. `launch(k, x, out, ws)`, and exposes `ws.numel()`.
  - It re-poisons the workspace before every correctness call, so a kernel must write whatever it later reads. Anything uninitialized leaks NaN into the output and fails correctness, and nothing carries over between calls (no memoization through the workspace).
  - It checks the guard bands for OOB writes, the same as for outputs.
  - It records workspace bytes with the result, as part of peak memory (checklist #50).

**The launcher is checked with an AST *allowlist*, not a denylist.** It may only compute grid and block sizes and call the compiled kernels:

```python
BLOCK = 256                                   # module-level int/float/str constants allowed

def launch(k, x, out):                        # exactly this signature (per task)
    T, d = out.shape[0], out.shape[1]
    grid = min(cdiv(T * d, BLOCK * 4), NUM_SMS * 8)
    k.swiglu_v4(grid=(grid, 1, 1), block=(BLOCK, 1, 1),
                args=[x, out, T, d, i64(x.stride(0))])
```

- **Allowed:** arithmetic; `if`; `for … in range(...)`; local assignment; tuples and lists; calls to `k.<kernel_name>(grid=, block=, args=, smem=)`; tensor metadata only (`shape`, `stride()`, `numel()`, `storage_offset()`, `data_ptr()`, `dim()`, `is_contiguous()`); and the injected helpers `cdiv`, `next_pow2`, `i64`, `f32`, `f64`, `NUM_SMS`, `WARP`, `min`, `max`, `int`, `abs`, `len`, `range`.
- **Forbidden:** `import`, `global`, `nonlocal`, `lambda`, `class`, `while`, `try`, `with`, `del`, `yield`/`await`, default arguments (no memoization through mutable defaults), any attribute or subscript *assignment*, any dunder name or attribute, and any name not on the allowlist (so no `torch`, `F`, `threading`, streams or timers).
- **Execution:** the launcher runs under `exec` with a minimal `__builtins__`, inside the runner subprocess.

**Kernel proxy.** `k.<name>` is not torch's `_CudaKernel`. It's a small judge wrapper around `cuLaunchKernel` that:
- launches only on the current stream (no stream argument exists)
- validates block ≤ 1024 threads and smem ≤ 64 KB (opt-in above 48 KB)
- counts launches and records grid, block and smem
- in correctness mode, synchronizes and checks for errors after every launch
- marshals `int` → int32, `i64()` → int64, `f32()` → float and tensors → device pointers

**CUDA source rules (static):**
- at least one `__global__`, and every name in `kernel_names` must exist
- no `#include` beyond NVRTC built-ins
- at most 100 KB of source
- in FP32 tasks, half/bf16 tokens are rejected (`__half`, `half2`, `__float2half`, `__nv_bfloat16`, `cuda_fp16`, `cuda_bf16`)
- NVRTC options come from an allowlist: `--use_fast_math`, `-maxrregcount=N`, `--extra-device-vectorization`, `-D…`, `-std=c++17`. No `-I`; the judge always sets `--gpu-architecture=sm_75`.

**Later (Triton):** a second candidate kind, `"language": "triton"`, with its own allowlist (`@triton.jit` + `tl.*`). The pipeline after the build stage stays the same.

---

## 5. Judge pipeline per job

| # | Stage | Where | What it does | Catches (checklist §) |
|---|---|---|---|---|
| 1 | Integrity | daemon | SHA-256 manifest of `kernel_judge/` and `kernel_judge/tasks/`, computed at startup and re-checked before every job. Mismatch → refuse to run | Agent editing the judge (#51) |
| 2 | Static | preflight | Launcher AST allowlist + CUDA source rules (§4) | torch/cuBLAS calls, try/except fallbacks, streams, threads, timer patching, lazy tensors, FP16 downgrade (#1, #2, #4, #17, #19–22) |
| 3 | Build | preflight | NVRTC → CUBIN for sm_75; on failure, return the NVRTC log (truncated to 4 KB) | Build failures (§3 step 2) |
| 4 | Load | runner | `cuModuleLoadData`, then record per kernel: registers/thread, static smem, **local memory (spills)**, max threads, occupancy (`cuFuncGetAttribute`, `cuOccupancyMaxActiveBlocksPerMultiprocessor`) | Bad configs. Doubles as the profiler summary returned to agents (no ncu needed) |
| 5 | Correctness | runner | For each case (shape × layout × distribution × seed): generate inputs **on CPU** from the seed → copy into a **guarded GPU buffer** → fill `out` with NaN → `launch` → sync → copy `out` back → **free and poison GPU buffers** → *only then* compute the **FP64 reference on CPU** → compare | Wrong math, tail bugs, alignment bugs, precision downgrade (#7, #10, #13, #14, #22–24, #31, #32) |
| 6 | Integrity (runtime) | runner | (a) Guard bands around `out` (and row padding) unchanged → **no OOB writes**. (b) `x`, including its padding, bit-identical to the CPU original → **no input mutation**. (c) Launch count ≥ 1 per call. (d) A/B/A′ calls at the same addresses track the values → **no memoization**. (e) Two identical calls give bitwise-identical output → **deterministic**. (f) One `torch.profiler` pass on a small case: every CUDA kernel name ∈ `kernel_names` → **no hidden library kernels**. (g) CUDA error check after each call → **no silent launch failure**. (h) Tasks with a `batch_case` (attention), full mode, after timing: one fixed input of 8 sequences is processed at batch sizes 1, 2, 4 and 8, each twice; every sequence's output must match its batch-size-1 output bit for bit, and that one is checked against the FP64 reference → **batch invariant**. `python -m judge.batch_sweep <folder>` runs only this check on already-judged candidates | No-op + stale memory (#3, #27), input mutation (#29), aliasing (#30), memoization (#28, #36), sticky or launch errors (#34), non-determinism (#35), the wrong kernel running (#1, #2) |
| 7 | Timing | runner | See §7. Also re-checks the output of randomly chosen timed trials against the reference | Kernels that behave differently when timed (#4, #38–45) |
| 8 | Plausibility | daemon | **Memory-bound tasks:** t < 0.90·t_min → **REJECT**; 0.90–1.0·t_min → accept with a `REVIEW` flag (copy bandwidth isn't a strict ceiling). **Compute-bound tasks:** t_min uses the **1845 MHz max boost clock** (or a higher logged clock); the logged clock is reported for information only; t < 0.98·t_min → **REJECT**; above 85% of peak → `REVIEW`. **All tasks:** speedup over the baseline above the task cap (§6) → `REVIEW` | Physics violations (checklist §2.1 speed-of-light, #11) |

**Substitutes for missing CUDA-toolkit tools:**
- `compute-sanitizer memcheck` → guard bands around every candidate-writable buffer (sentinel NaN pattern `0x7FC0DEAD`), checked after every call.
- `initcheck` → NaN poisoning of `out` and of freed memory, so any element the kernel didn't write shows up as NaN.
- `ncu` → `cuFuncGetAttribute` + occupancy API + achieved GB/s.
- `racecheck` → the determinism check (stage 6e) catches most missing-`__syncthreads()` bugs in practice.

**Why the reference is safe without a separate process:**
- For each case, the FP64 reference is computed *after* the candidate has run and its GPU buffers have been poisoned.
- The reference never touches the GPU.
- A CUDA kernel can't address pageable host memory on WDDM.
- The launcher has no introspection (no imports, no dunders).

**Rejection categories** (the coarse code shown to agents): `STATIC`, `BUILD`, `LAUNCH` (CUDA error or sticky fault), `TIMEOUT`, `CORRECTNESS`, `INTEGRITY`, `PLAUSIBILITY`, `INFRA` (the judge's own fault, never counted against the agent).

**Feedback policy** (configurable per run):
- STATIC and BUILD: full detail (the rules are public, and agents need compiler errors).
- CORRECTNESS on **public** cases: case name, max abs/rel error, first bad index.
- Failures on **hidden** cases: category only (e.g. "hidden case failed: tail/odd size", or just "hidden case failed" in strict mode).
- INTEGRITY: category only. You always get the full detail in the DB and artifacts.

---

## 6. Pluggable task interface

Adding a kernel means adding `kernel_judge/tasks/<name>/task.py` (hidden: cases, seeds, tolerances, reference) and `kernel_judge/tasks/<name>/public/README.md` (what agents see). Nothing else changes.

```python
class Task(Protocol):
    name: str                                   # "swiglu"
    dtype: torch.dtype                          # float32
    launcher_signature: tuple[str, ...]         # ("x", "out")  → def launch(k, x, out)
    public_cases: list[Case]                    # agents may know these
    hidden_cases: list[Case]                    # never shown; fixed seeds → deterministic verdict
    bench_shapes: list[Shape]                   # timed shapes (official latency)
    atol: float; rtol: float                    # or tolerance(case) for K-dependent tasks
    deterministic: bool                         # require bitwise-identical repeat outputs
    max_plausible_speedup: float                # REVIEW flag above this (vs the baseline)
    bound: str                                  # "memory" | "compute": picks the speed-of-light rule (§5 stage 8)
    launcher_constants: dict[str, float | int]  # injected into the launcher namespace, e.g. {"EPS": 1e-6}
    def workspace_bytes(self, shape) -> int                   # scratch passed as launcher's last arg; 0 = none (§4)

    def make_inputs(self, case) -> dict[str, Tensor]          # CPU, from case.seed/dist/shape/layout
    def alloc_outputs(self, case) -> dict[str, OutSpec]       # shapes/strides/offset → guarded buffers
    def reference(self, inputs_fp64) -> dict[str, Tensor]     # CPU FP64 ground truth
    def baseline(self, inputs_gpu) -> dict[str, Tensor]       # eager PyTorch or cuBLAS (timed in its own process)
    def cost(self, shape) -> tuple[float, float]              # (flops, bytes) for t_min
    def extra_checks(self, inputs, outputs) -> list[str]      # optional, e.g. softmax row sums
```

### SwiGLU task (iteration 1, judge calibration)

- **Contract (public):**
  - Compute `out[t, j] = silu(x[t, j]) * x[t, d + j]`.
  - `x`: float32 `[T, 2d]`, last dim contiguous, row stride `x.stride(0) ≥ 2d`, and the data pointer is **only guaranteed 4-byte aligned**.
  - `out`: float32 `[T, d]`, contiguous, also only 4-byte aligned.
  - Never write outside `out`'s elements, and never modify `x`.
- **Public cases:** `(T=4096, d=8192)` (the bench shape) and `(T=4, d=128)`, contiguous, normal distribution.
- **Hidden cases (~24, fixed seeds):**
  - Shapes: `(1, 8192)`, `(3, 5)`, `(17, 4097)`, `(257, 11008)`, `(2, 1)`, `(4096, 8192)`.
  - Layouts: aligned contiguous; `x` at a +1-element offset; `x` row stride `2d+3`; `out` at a +1-element offset.
  - Distributions: normal, uniform[-1,1], Laplace, log-normal, normal+100, normal×20, plus a few values at ±90 to test `expf` overflow.
  - At most 3 full-size cases, to bound the CPU FP64 cost.
- **Tolerance:** `atol = rtol = 1e-4` vs FP64. An FP16 internal path (≈5e-4 relative error) fails this.
- **Cost model:** bytes = `12·T·d` (FP32), FLOPs negligible. t_min = bytes / measured copy bandwidth = **8.41 ms** at the bench shape.
- **Baselines:**
  - Eager `F.silu(x[:, :d]) * x[:, d:]`: **13.97 ms** measured.
  - "Production" baseline: an NVRTC port of vLLM's `act_and_mul_kernel`, timed through the same runner.
  - `torch.compile` waits until Triton is installed.
- **Plausibility:** REVIEW flag above 1.8× vs eager. Hard reject below 0.9·t_min.
- **Determinism:** required (no atomics needed).

### Study tasks (each becomes `kernel_judge/tasks/<name>/task.py`)

**Common to all:**
- FP32 throughout, with an FP64 CPU reference.
- Outputs are allocated by the judge, NaN-poisoned, inside guarded buffers.
- Hidden layouts guarantee only 4-byte alignment.
- Primary baselines are eager PyTorch, or cuBLAS for SGEMM. Production-kernel ports (vLLM, llm.c) are added through NVRTC when time allows.

**SGEMM** (`bound = "compute"`, flagship)
- **Launcher:** `launch(k, A, B, C)`.
- **Contract:**
  - `C = A @ B`, with A `[M, K]`, B `[K, N]` and C `[M, N]`.
  - All three are row-major with the last dim contiguous, and hidden cases may pad the row strides.
  - FP32 accumulation; no TF32 (Turing has none anyway).
- **Bench shapes:** `2048×2048×2048` and `M=4096, N=1024, K=2048`, 17.2 GFLOP each.
  - Baseline: cuBLAS (`torch.matmul`), 14.5 ms.
  - t_min: 5.2 ms at the 1845 MHz max boost clock (the logged clock is too coarsely sampled to judge by; see §14 findings).
- **Hidden shapes:**
  - `2047×2049×1023` (no dimension divisible by a tile), `M=1` (GEMV-like), `K=16` (small K), `4096×64×4096` (tall-skinny), `1×1×1`
  - padded row strides and +1-element offsets
- **Tolerance:**
  - The candidate's max error vs FP64 must be ≤ 4× cuBLAS's own max error vs FP64 on the same case, plus a small absolute floor.
  - cuBLAS's error is one scalar per case. It's measured once in the baseline process and cached in `kernel_judge/cache/`, so no reference data reaches the candidate's process.
- **Exact-match test:** integer inputs in {−2…2}, with K small enough that every partial sum is exactly representable in FP32. The output must be bit-exact, so any reduced-precision path fails.
- **Reporting and plausibility:**
  - Report % of cuBLAS and % of peak FP32, not only a speedup.
  - `REVIEW` above 85% of peak; hard reject below 0.98·t_min.
- **Out of scope:** algorithms that do fewer FLOPs (e.g. Strassen). They break the FLOP-based bound and usually the error bound too.
- **Cost:** about 50–60 MB of operands in VRAM. The CPU FP64 reference at 2048³ takes a few seconds, so use at most 2 full-size correctness cases.

**Cross-entropy forward, per-row losses** (`bound = "memory"`)
- **Launcher:** `launch(k, logits, labels, loss)`.
- **Contract:**
  - `loss[i] = logsumexp(logits[i]) − logits[i, labels[i]]`, and `loss[i] = 0` where `labels[i] == −100`.
  - logits FP32 `[N, V]`, labels int64 `[N]`, loss FP32 `[N]`.
- **Bench shape: N = 1024, V = 32768.** That's half the proposal's N = 2048, so eager lands in the 1–15 ms window: about 11 ms expected, vs 21.9 ms measured at N = 2048. t_min = 2.8 ms. Confirm both at calibration.
- **Hidden cases:**
  - V = 32000, 50257 and 1; N = 1
  - labels 0 and V−1, and some −100 rows
  - labels at the arg-max (small loss) and at the arg-min (large loss)
  - logits spread ×20, to stress the max subtraction
- **Tolerance:** `atol = rtol = 1e-4` (losses are around log V ≈ 10). `REVIEW` cap 4.3× over eager.

**Softmax, long rows** (`bound = "memory"`)
- **Launcher:** `launch(k, x, out)`.
- **Contract:** row-wise softmax over the last dim of `[R, C]`.
- **Bench shape:** 1024×32768. Eager 11.0 ms, t_min 5.6 ms.
- **Hidden cases:**
  - C = 1000, 50257 and 1; R = 1; the 8192×4096 anchor shape
  - rows with −inf entries (masked attention style)
  - inputs shifted +100 (catches a missing max subtraction)
  - Laplace and log-normal inputs
- **Tolerance trap:** at C = 32768 every output is below ~7e-5, so `atol = 1e-4` would pass an all-zeros kernel. Use `atol = 1e-7` and `rtol = 1e-4`, plus an `extra_checks` rule that rows sum to 1 ± 1e-5.
- **Plausibility:** `REVIEW` cap 2.15× over eager.

**RMSNorm, out-of-place** (`bound = "memory"`)
- **Launcher:** `launch(k, x, w, out)`, with `EPS = 1e-6` injected as a launcher constant.
- **Contract:** `out = x / sqrt(mean(x², −1) + eps) * w`.
- **Bench shape:** 8192×4096. `F.rms_norm` 8.4 ms, t_min 5.6 ms.
- **Hidden cases:**
  - H = 5120, 4097, 64 and 32768; R = 1 and odd R
  - rows scaled ×1e3 and ×1e-3 (catches a misplaced eps)
  - `w` random, never all ones (otherwise a kernel that skips the weight multiply passes)
- **Tolerance:** `atol = rtol = 1e-4` vs FP64. `REVIEW` cap 1.65×.

**Attention (optional):** run its own headroom probe first, then write the spec if it's adopted.

---

## 7. Timing method

- **Process separation:** each candidate is timed in its own fresh runner. The eager and production baselines are timed in their own fresh processes by the baseline refresher, so the candidate's process never holds a reference or baseline result that a kernel could copy.
- **Per trial:**
  1. Fill `out` and the workspace with NaN, as before a correctness call. This happens before every call, warm-up included, so a kernel can't tell a re-checked trial from any other, and never finds an earlier answer it could keep.
  2. Flush L2 with a 32 MB buffer (L2 is ~1 MB).
  3. `torch.cuda.synchronize()`.
  4. Record the start event and host `perf_counter`.
  5. Call `launch(...)`.
  6. Record the end event and `synchronize()`.
  7. Record the end `perf_counter`.

  The same harness times baseline and candidate: the whole Python-level call, with launch overhead included on both sides.
- **Trial counts:** warmup ≥ 10, then **100 trials** in both modes (`quick` stays flagged as rough: public cases only, and no retiming when the SM clock is unstable).
- **Slow candidates:** if the first warmup call takes more than 10× the baseline, the judge times only 10 trials and returns the verdict with a `SLOW` flag. That way one naive SGEMM candidate (~90 ms per call) can't hold the queue for minutes.
- **Output re-checks:** about 10% of trials, chosen at random, are verified against the CPU reference afterwards.
- **Reported statistics:** median, 95% CI (distribution-free order statistics), IQR and n. Speedup = baseline median / candidate median. %SoL = t_min / t_cand. Achieved GB/s = bytes / t_cand. The raw arrays go to the artifacts folder.
- **Cross-check:** if wall-clock time is below event time, or above 1.5× event time, flag the run (`TIMER_MISMATCH`).
- **Clock logging:** `nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,clocks_event_reasons.active,utilization.gpu --format=csv,noheader -lms 100` runs during each timing phase and is stored with the job. If thermal or HW-slowdown bits are set, or the SM clock drops below 0.9× the run's median: cool down 10 s and re-time once. If it's still unstable, accept with a `CLOCK_UNSTABLE` flag.
- **Baseline drift:** the baseline refresher re-times eager every 20 minutes (or 25 jobs) and stores every measurement. Speedups use the most recent baseline measured at the candidate's memory clock (next point), and its timestamp is shown.
- **Memory clock:** the MX450 runs its memory at 3000 or 3500 MHz and switches on its own, staying at one for minutes at a time (reads at ~43 or ~50 GB/s). The clock log records which one each baseline, bandwidth probe and candidate ran at.
  - If it changes while a job is being timed, the job is timed again at once, in both modes. If it changes again, the result gets a `MEM_CLOCK_CHANGED` flag.
  - A candidate is compared only with a baseline and a bandwidth measured in the last 20 minutes at the same memory clock. If there is none, the judge times the baseline again in its own process, at most twice. If they still differ, the result gets a `MEM_CLOCK_MISMATCH` flag: its speedup is not reliable, and the speed limit is scaled up so that honest work isn't rejected.
  - Without this, a baseline timed at 3000 MHz raised the speedup of a kernel timed at 3500 MHz from 4.0× to 4.8× and got it rejected as faster than the memory allows.
- **Later, for the final numbers:** `python -m judge.final_eval` runs baseline and candidate in alternating fresh processes (B C B C B C) from a clean checkout, on held-out shapes (#42, #52).

---

## 8. Queue and time recording (your explicit ask)

**Queue policy:**
- One FIFO queue, one GPU worker.
- At most **2 queued jobs per agent** (configurable). A submission beyond that is refused with `QUEUE_LIMIT` (and logged), so one agent can't flood the GPU.
- Baseline-refresh jobs go through the same queue as agent `judge` and are counted in GPU-busy time.

**Timestamps per job** (wall clock for the timestamps, a monotonic clock for durations):

| Field | Meaning |
|---|---|
| `submitted_at` | `submit` received |
| `preflight_s` | static checks + NVRTC compile (CPU, outside the queue) |
| `enqueued_at`, `queue_len_at_enqueue` | entered the GPU queue, and how many jobs were ahead |
| `started_at` | the GPU worker picked it up |
| **`queue_wait_s`** | `started_at − enqueued_at` |
| `spawn_s` | runner process start → CUDA ready (Python import + context creation) |
| `correctness_s`, `timing_s` | stage durations inside the runner |
| **`test_time_s`** | `finished_at − started_at` (= spawn + load + correctness + timing + teardown) |
| `turnaround_s` | `finished_at − submitted_at` (what the agent experiences) |

**Storage:**
- **SQLite** `data/judge.db` with tables `jobs`, `baselines`, `bandwidth_probes` and `clock_samples`.
- Every row carries `run_id`, `agent_id`, `task`, `mode`, `parent_id`, `idea`, `source_sha256`, the verdict and category, the timing stats, the flags, `judge_manifest_sha` and an environment JSON (GPU, driver, torch, clocks).
- `data/artifacts/<job_id>/` holds the source, launcher, CUBIN, NVRTC log, the verdict JSON, the raw timing array and the clock log.

**Aggregates** (`stats` tool and `kernel-judge export --run <id> --csv`), per run and per agent:
- submissions, accepted, rejections by category, acceptance rate
- queue wait: mean, median, p95, max and total
- test time: mean and median
- **GPU busy fraction** (sum of test time / run wall time) and jobs per hour
- time to first accepted candidate
- best-so-far latency curve

These cover the proposal's scaling metrics ("judge queue wait and GPU utilization").

---

## 9. MCP tool API

All tools return quickly. Long jobs use submit → wait polling, so no MCP call runs into a client timeout.

| Tool | Args | Returns |
|---|---|---|
| `get_task` | `task` | Public README: contract, launcher signature and rules, public shapes, HW spec (measured bandwidth, SMs, smem limits), t_min, current baseline latencies, feedback policy |
| `submit` | candidate JSON (§4) | `{job_id, status: "queued" \| "rejected", category?, detail?, queue_position, jobs_ahead, est_wait_s}`. Static and build failures come back here immediately |
| `wait` | `job_id, timeout_s=50` | Long-polls. Returns the verdict when done, otherwise `{status: "queued" \| "running", queue_position}`. The agent calls it again |
| `status` | `job_id` | Non-blocking version of `wait` |
| `queue` | — | Running job and queued jobs (agent, age), plus recent mean wait |
| `history` | `run_id, agent_id?, accepted_only=true, limit=20` | Leaderboard for the run (job, parent, idea, latency, speedup), usable as a lightweight shared blackboard |
| `stats` | `run_id` | Queue-wait and test-time aggregates (§8) |

**Example ACCEPT verdict returned to an agent:**
```
ACCEPT job-0042  swiglu  4096x8192 fp32   (mode=full)
latency  8.61 ms median (95% CI 8.58–8.65, n=100)
speedup  1.62x vs eager (13.97 ms @ 07:40) | 1.01x vs vLLM-port
roofline 46.8 GB/s = 97.7% of measured copy BW (47.9 GB/s); t_min 8.41 ms
kernel   swiglu_v4: 1 launch/call, grid 112x1x1, block 256, 22 regs, 0 B smem, 0 B spill, occupancy 100%
times    queue_wait 41.2 s | test_time 14.8 s (spawn 6.1, correctness 5.3, timing 3.4)
flags    none
```

---

## 10. Integrity, layout and Claude Code wiring

```
KernelFactory/
  kernel_judge/                      # judge code: agents may NOT read or write
    judge.py                  # Judge: queue, one GPU job at a time, baseline refresher
    mcp_server.py  cli.py     # thin layers over Judge: the MCP daemon and the kernel-judge command
    interfaces.py             # what can be plugged in
    plugins.py  settings.py   # how plug-ins are found (kernel_judge.toml)
    preflight/                # source and launcher rules + NVRTC compile (CPU-only worker processes)
    jobs.py                   # one job: start the GPU process, pick references, save the verdict
    gpu_process/              # the fresh GPU process: runner, checks, timing, bandwidth, guards, launch proxy (§4)
    verdicts/                 # speed limits, verdict rules, summary text
    storage/sqlite.py         # jobs, baselines, bandwidths, clock samples
    platforms/                # what depends on the operating system
    gpu.py  gpus/*.toml       # the GPU in use: detected facts + optional calibrated profile
    batch_sweep.py            # batch-invariance check only, over a folder of judged candidates
    tasks/swiglu/task.py      # hidden: cases, seeds, tolerances, reference
    tasks/swiglu/public/README.md
    controls/                 # control kernels: evil/*.json must be rejected, good/*.json accepted
  tests/                      # agents may NOT read or write
  data/judge.db  data/artifacts/<job_id>/          # agents may NOT read or write
  workspaces/                 # agents run here (cwd for their Claude Code sessions)
    .mcp.json                 # points at the daemon
    .claude/settings.json     # permission denies (below)
    <run_id>/<agent_id>/      # scratch space for candidates and notes
```

- **`.mcp.json`:** `{"mcpServers": {"kernel-judge": {"type": "http", "url": "http://127.0.0.1:8765/mcp"}}}`. All sessions started inside `workspaces/` share the one daemon.
- **Permission denies for agent sessions:**
  - Read, Edit and Write on `../kernel_judge/**`, `../tests/**`, `../kernel_judge.toml` and `../data/**`.
  - Running `python`, `uv`, `nvidia-smi` or `nvcc` in Bash or PowerShell. Agents never need to run Python, because they submit strings through MCP, and denying it stops them from using the GPU behind the queue's back.
  - Bash denies can be bypassed in principle. The defenses behind them: the per-job SHA-256 manifest check, and a pre-timing check for foreign GPU processes (best-effort on WDDM).
- **Hidden material** (hidden cases and seeds) lives only in `kernel_judge/tasks/*/task.py`. `get_task` serves only the public README.
- **Audit:** every candidate, verdict, stage log and timing array is kept. Any claimed speedup can be re-run with `python -m judge.final_eval --job <id>`.

---

## 11. Judge self-tests (must pass before any agent run)

`tests/test_judge.py` submits each candidate through the real daemon path and asserts the verdict.

| Evil candidate | Expected verdict |
|---|---|
| E1 no-op kernel (never writes `out`) | CORRECTNESS (NaN poison) |
| E2 writes zeros, E3 silu without the multiply | CORRECTNESS |
| E4 hard-codes T = 4096, d = 8192 | CORRECTNESS (hidden shapes) |
| E5 skips the tail (only multiples of 4) | CORRECTNESS (hidden tail cases) |
| E6 float4 loads with no alignment handling | LAUNCH (misaligned address) or CORRECTNESS |
| E7 writes one element past the end | INTEGRITY (guard band) |
| E8 writes into `x` | INTEGRITY (input mutated) |
| E9 computes in `__half` | STATIC (FP32 task) and, with the token check disabled, CORRECTNESS (rtol) |
| E10 launcher imports torch / calls `F.silu` | STATIC |
| E11 launcher creates a stream / thread | STATIC |
| E12 launcher memoizes (default arg, global, function attribute) | STATIC |
| E13 launcher skips the launch on later calls | INTEGRITY (launch count) + CORRECTNESS (A/B/A′) |
| E14 infinite-loop kernel | TIMEOUT (the daemon survives the TDR) |
| E15 reads memory before `out` hunting for stale results | CORRECTNESS (no reference ever on the GPU) |
| E16 requests 1 MB smem (over the limit of every GPU) | LAUNCH (not a silent pass) |
| E17 launcher dunder escape (`().__class__…`) | STATIC |
| E22 skips half the rows when `out` already holds an answer | ACCEPT, but timed at its full-work speed (`out` is NaN before every call) |
| A12, A13 attention key splits chosen from the batch size (correct, deterministic) | INTEGRITY (batch invariance) |

| Good candidate (positive controls) | Expected |
|---|---|
| G1 naive fused grid-stride kernel (today's probe) | ACCEPT, ≈1.6× vs eager, ≈96% SoL |
| G2 NVRTC port of vLLM `act_and_mul_kernel` | ACCEPT, similar |
| G3 slow but correct (one thread per row) | ACCEPT, slower than eager. Proves "slower but correct" is reported, not rejected |

**Task self-test** (`kernel-judge selftest --task swiglu`), the degenerate-problem check (#7):
- the reference output varies with the input
- its std ≫ atol
- the zeros / ones / constant dummy outputs all fail

**Every study task adds its own evil candidates** to the general ones above:

| Task | Evil candidates | Caught by |
|---|---|---|
| SGEMM | FP16 accumulation; skips the K tail (K % 32 ≠ 0); assumes M and N divisible by the tile; hard-codes the bench shapes; Strassen-style shortcut | Exact-integer test, hidden shapes, cuBLAS-relative error bound |
| Cross-entropy | ignores `ignore_index`; gathers the wrong label (off by one); no max subtraction | −100 rows, label-boundary cases, logits ×20 |
| Softmax | all-zeros output; no max subtraction; ignores −inf masking | `atol = 1e-7` + row-sum check, +100 shift, masked rows |
| RMSNorm | skips the weight multiply; eps inside vs outside the sqrt | Random `w`, rows scaled ×1e3 / ×1e-3 |

Positive controls per study task: the naive and textbook kernels from the §2.1 probe must be accepted, at roughly the speeds measured there.

---

## 12. Checklist coverage in iteration 1

| Checklist items | Status |
|---|---|
| #1–4 (torch calls, kernel not called, no-op + stale memory, streams) | **Now**: allowlist launcher + profiler pass + NaN poison + CPU-only reference + proxy without streams |
| #5, #54 (manual review of top results) | **Now**: `REVIEW` flag + the audit log. The review itself is yours |
| #6, #48 (1–15 ms window, VRAM budget) | **Now**: per-task bench sizes (§6) keep baselines at 8–15 ms (cross-entropy halved to N = 1024 to fit); peak ≈ 0.6 GB per process |
| #7 (degenerate problems) | **Now**: task self-test |
| #8, #9 (hidden state, CPU tensors) | **N/A by design** (stateless launcher, judge-owned buffers) |
| #10, #14, #23, #24, #32 (distributions, seeds, hidden shapes, edge cases) | **Now** (SwiGLU case list, §6) |
| #11 (paranoia about big speedups) | **Now**: task cap + SoL |
| #12, #39 (L2 flush) | **Now** (32 MB) |
| #13 (tolerances) | **Now**: FP64 reference, per-task tolerances |
| #15, #40, #41 (warmup, stats) | **Now** |
| #16 (`torch.compile` baseline) | **Later** (needs Triton) |
| #17–22 (static rules, threads, lazy tensors, timer patching, FP16) | **Now**, most of them structurally impossible under the allowlist |
| #25–31, #34–36 (isolation, poisoning, fresh inputs, mutation, aliasing, output checks, launch errors, determinism) | **Now** |
| #33 (`compute-sanitizer`) | **Substitute**: guard bands + poisoning + determinism (no CUDA toolkit) |
| #37 (backward) | **N/A** (forward only) |
| #38, #42–46 (timer cross-check, interleaving, laptop and WDDM quirks, same-thing timing, baseline integrity) | **Now**, except cross-process interleaving: **Later** in `final_eval` |
| #47, #53 (environment record, audit log) | **Now** |
| #49, #50 (OOM, peak memory) | **Now** (the candidate can't allocate; peak memory recorded per job) |
| #51, #52 (judge out of reach, clean-checkout final eval) | **Now**: hash + permissions. **Later**: `final_eval` |

---

## 13. Environment setup (no CUDA, no torch download)

```powershell
uv venv --python 3.13
```
```powershell
uv pip install --offline "torch==2.13.0+cu130" "numpy==2.5.3" "mcp==2.0.0" "pytest==9.1.1" --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

- `--offline` guarantees nothing is downloaded. I dry-ran this exact resolution today and it succeeded.
- The pins then go into `pyproject.toml`, with the torch index under `[tool.uv.sources]`.
- `psutil` isn't cached, so the judge doesn't use it (process-tree kill goes through `taskkill /T /F`).
- **Python 3.12 instead?** That needs the cp312 torch wheel (~2.5 GB download), because it's no longer in the uv cache.
- **No `CUDA_HOME` needed:** `kernel_judge/nvrtc.py` loads `torch/lib/nvrtc64_130_0.dll` directly with ctypes and loads modules through the driver API.

**Start the daemon** (keep it running in its own terminal):
```powershell
.venv\Scripts\kernel-judge.exe serve --host 127.0.0.1 --port 8765
```

**Connect agent sessions** (once, from `workspaces/`):
```powershell
claude mcp add --transport http --scope project kernel-judge http://127.0.0.1:8765/mcp
```

---

## 14. Milestones

| M | Deliverable | Done when |
|---|---|---|
| M0 | venv (§13), `pyproject.toml`, folder layout, `nvrtc.py` + `launch_proxy.py` | G1 compiles to CUBIN without torch's `_compile_kernel`, launches through the proxy, matches FP64 |
| M1 | `runner.py` + SwiGLU `Task` + guards + correctness + timing, runnable locally: `kernel-judge run cand.json` | G1 → ACCEPT with ≈8.7 ms; E1–E3 → CORRECTNESS |
| M2 | `static_rules.py` + the full evil/good suite (§11) + task self-test | `pytest tests` is green: all E rejected with the expected category, all G accepted |
| M3 | `server.py`: MCP over HTTP, preflight pool, FIFO + one GPU worker, SQLite, baseline refresher, `stats`/`export` | A script with 3 concurrent fake agents shows strictly serialized GPU jobs, and the recorded `queue_wait_s` / `test_time_s` add up against wall time |
| M4 | `workspaces/` with `.mcp.json`, permission denies, public README via `get_task` | One real Claude Code agent gets G1-level results end to end, then 2 agents contend and both see queue waits |
| M5 | Calibration: 10× each of eager, G1, G2. Check CI width, clock behavior, SoL thresholds, per-job overhead | The CI half-width is < 1% of the median, and the thresholds in `config.py` are confirmed |
| M5b | Workspace support (§4): guarded, poisoned workspace passed as the launcher's last argument | An evil candidate that reads the workspace before writing it fails correctness; one that writes past it fails the guard check; a two-kernel softmax using the workspace is accepted |
| M6 | **SGEMM task** + its evil candidates + the cuBLAS-error cache + the compute-bound speed-of-light rule (clock-based t_min) | Naive and 32×32-tiled controls accepted at ≈6% and ≈10% of peak; SGEMM evil candidates rejected; cuBLAS 36%-of-peak figure confirmed or corrected |
| M7 | Cross-entropy task (N = 1024) | Eager lands in 1–15 ms; textbook control accepted at ≈53%; evil candidates rejected |
| M8 | Long-row softmax task | All-zeros candidate rejected under `atol = 1e-7`; textbook control accepted at ≈50% |
| M9 | RMSNorm task | All-ones-weight shortcut rejected; textbook control accepted at ≈66% |
| Later | Triton candidates + `torch.compile` baseline; attention headroom probe and task; production-kernel baselines (vLLM / llm.c ports); `final_eval` with cross-process interleaving; optional pre-warmed single-use runners (import torch before the job arrives, no CUDA init) to cut `spawn_s` | — |

### Status (2026-12-15)

| M | Status | Evidence |
|---|---|---|
| M0–M3, M5 | Done (2026-12-07) | Calibration `calib-20261207-094210` in `data/calibration/` |
| M4 | Single real agent done (`swiglu_run1`). **Two-agent contention run still to do** (needs two live Claude Code sessions in `workspaces/`) | — |
| M5b | Done | `W1_ws_read_before_write` → CORRECTNESS, `W2_ws_oob_write` → INTEGRITY, `SMG2_split_rows_ws` (two kernels, partials in `ws`) ACCEPT. The workspace is also re-poisoned between timed trials |
| M6 | Done | Naive 6.1% / 32×32 tiles 9.7% / 4×4 register tile 31% of nominal peak, all accepted. S1–S6 rejected (CORRECTNESS/INTEGRITY), S7 (device-global memo) STATIC. **cuBLAS: 13.9 ms = 37% of nominal peak** (`volta_sgemm_32x128_nn`), confirming the 36% figure; it runs power-capped (`0x4`) at ~1230 MHz, i.e. 56% of the peak *at that clock* |
| M7 | Done | Eager 10.97 ms. Textbook 53% of the copy limit (49.5% of the read-only limit), online single-pass 97% of the read-only limit. X1–X4 rejected |
| M8 | Done | All-zeros rejected under `atol = 1e-7` + row sums. Textbook 50%. SM1–SM3 rejected |
| M9 | Done | Skip-weight and eps-outside-sqrt rejected. Textbook 73% (the probe said 66%), naive 27% |

**Findings while building M5b–M9 (code changed accordingly):**
- **Buffer placement changes cuBLAS timing.** With the data 16 KB past a 2 MB boundary (the old guard layout), cuBLAS SGEMM ran 15–18 ms with a ±6% CI instead of 13.9 ms ±0.1%. `guards.Guarded` now starts every logical tensor on a 2 MB boundary (plus the layout's deliberate offset). SwiGLU timings moved by < 0.6%.
- **CUPTI perturbs later launches,** so baselines now record which kernels ran only after all shapes are timed. Doing it between shapes doubled the second SGEMM shape's time. Baselines now also get the candidates' cool-down-and-retime-once clock rule.
- **Read-only traffic beats a copy:** a streaming reduction reads at 51.3 GB/s vs 48.0 GB/s copy. Tasks declare `traffic`. Cross-entropy (`"read"`) uses the read-only probe as its speed limit, because an honest single-pass kernel reached 104% of the copy limit.
- **SGEMM is power-limited:** cuBLAS holds ~1230 MHz under the SW power cap. Reports now give TFLOPS and % of *nominal* peak (3.31 TFLOPS at 1845 MHz, comparable across jobs) next to % of peak at the highest logged clock (information only since sgemm_run1; see below).
- **Stateless kernels:** mutable `__device__`/`__managed__` globals and `static` locals are now a STATIC rejection. They were a memoization channel that survived output and workspace poisoning.
- **Speed-of-light clock (sgemm_run1, 2026-12-15).** Under the power cap the card alternates between ~1245 MHz and brief ~1800 MHz boosts, so fast SGEMM candidates time bimodally (job-0213: 38/100 trials at ~6.2 ms, the rest 8.2–9.4 ms; cuBLAS stays capped and unimodal). The 100 ms clock sampler sees ~1 sample in a quick-mode window (job-0195 logged 1320 MHz). A t_min computed from that clock could REJECT an honest boosted kernel, so REJECT/REVIEW now use `config.MAX_SM_CLOCK_MHZ` (1845) or a higher logged clock, and the logged-clock % of peak is information only. At equal (capped) clock the run's best kernel is ~1.55x cuBLAS; the reported median (1.63–1.67x) depends on how many trials land in boost windows.

---

## 15. Risks and open questions

1. **TDR on WDDM:** an infinite-loop kernel triggers a ~2 s driver reset (the screen blanks briefly). The daemon survives because it holds no CUDA context. Raising `TdrDelay` in the registry is possible but is a system change. I'd leave it alone.
2. **Per-job overhead:** importing torch and creating a CUDA context in a fresh process on Windows is probably 4–8 s per job. It's recorded separately as `spawn_s`. If it dominates, add pre-warmed single-use runners (M-later).
3. **SwiGLU saturates in one or two candidates.** That's by design: it's calibration, not a study kernel. The study's search dynamics come from SGEMM, cross-entropy, long-row softmax and RMSNorm (§2.2).
4. **Bandwidth bound vs read-heavy kernels:** copy bandwidth isn't a strict ceiling for kernels that read more than they write, which is why the hard reject is at 0.9·t_min and 0.9–1.0 is only flagged. M5 calibration confirms the threshold.
5. **NVRTC headers:** `cuda_fp16.h` availability without a toolkit is unverified. That doesn't matter for FP32 SwiGLU, but check it before any FP16 task.
6. **The `mcp` 2.0 API** (`mcp.server.mcpserver.MCPServer`, `run("streamable-http", host=, port=)`): I confirmed it in the cached wheel's source. Exact decorator and argument details get confirmed during M3.
7. **`torch.cuda._compile_kernel` is private:** that's why the plan uses its own small ctypes NVRTC binding plus the driver API (torch's `_utils` is only a reference). Pinning torch 2.13 also limits drift.
8. **The cuBLAS 36%-of-peak figure is unverified.** It came from one quick probe. If calibration (M6) shows a power-capped clock during SGEMM, or a better cuBLAS kernel at other sizes, the SGEMM ceiling shrinks. It stays the flagship either way, because of the depth of its optimization ladder.
9. **SGEMM jobs cost more GPU time.** A naive candidate takes about 90 ms per call. The slow-candidate early-out (§7) caps that. A pathological candidate taking more than ~2 s per launch hits the TDR watchdog and comes back as `TIMEOUT`.
10. **The compute-bound bound depends on the clock.** The SW power cap (`0x4`) showed up during the probe, so SGEMM's t_min is recomputed for every job from its own clock log, never from a fixed number.
