# Porting the Kernel Factory judge to your GPU (attention task)

The study runs the same task, the same agent prompts and the same judge rules on three laptops: a GeForce
MX450, a GTX 1660 Ti (6 GB) and an RTX 5070 Ti. The judge was built and calibrated on the MX450 only.
Your job is to change **only the values that come from the hardware**, recalibrate, and send the numbers
back. Everything that decides whether a kernel is correct must stay identical on all three machines.

**The task:** `attention`, causal multi-head attention forward, FP32. `O = softmax(Q·Kᵀ/√d + causal mask)·V`,
with Q, K, V and O of shape `[B, H, N, d]`. The baseline is PyTorch's
`F.scaled_dot_product_attention(Q, K, V, is_causal=True)`. It is already in the repo:

| File | What it holds |
|---|---|
| `judge/tasks/attention/task.py` | Hidden cases, seeds, tolerance, baseline, FLOP count, **bench shape** (`bench_shapes`) and **REVIEW cap** (`max_plausible_speedup`) |
| `judge/tasks/attention/public/README.md` | What agents see through `get_task`, including a hardware section |
| `judge/tests/candidates_attention.py` | 4 good and 11 bad control kernels, plus the expected speedups of the good ones (`EXPECTED`) |

**MX450 reference numbers** (2026-12-16), so you can tell whether yours look sane:

| | MX450 |
|---|---|
| Bench shape (B, H, Nq, Nk, d) | (4, 8, 2048, 2048, 64), causal → 17.2 GFLOP |
| SDPA baseline | 19.45 ms = 27% of peak, kernel `fmha_cutlassF_f32_aligned_64x64_rf_sm75`, max error 8.1e-7 |
| t_min | 5.20 ms (3.31 TFLOPS at 1845 MHz) |
| REVIEW cap | 3.2 (= 0.85 × 19.45 / 5.20) |
| Good controls | naive 0.01×, tiled 0.90×, tiled + fast-math 0.90×, split-KV 0.75× |

---

## 1. Don't change these (they must match on all three judges)

- The task contract, hidden cases, seeds, input distributions and tolerances.
- The checks: static rules, NaN poisoning, guard bands, input-unchanged and determinism checks, the
  profiler check, and what the agents see when a hidden case fails (`STRICT_HIDDEN_FEEDBACK`).
- The timing protocol: warm-up, `TRIALS_FULL` / `TRIALS_QUICK`, L2 flush before every trial, interleaving,
  median plus 95% CI, the clock and throttle rules.
- Software: the same repo commit, Python 3.13, `torch==2.13.0+cu130`, `numpy==2.5.3`, `mcp==2.0.0`.
  The baseline's speed depends on the torch version, so don't upgrade.
- The agent setup: `workspaces/.claude/settings.json` (permission denies), `workspaces/CLAUDE.md`, the
  agent prompts (kept outside this repo), the model and the time budget.

If calibration shows that one of these values doesn't work on your GPU, report it instead of changing it.

## 2. Setup

1. Install the NVIDIA driver. The header of `nvidia-smi` must show `CUDA Version: 13.x` or newer.
2. Set up the repo exactly as in `README.md` (uv venv, pinned wheels). No CUDA toolkit is needed: the judge
   compiles kernels with the NVRTC library inside the torch wheel.
3. Plug in the charger, set Windows power mode to **Best performance**, and close other apps that use the GPU.

## 3. Measure your GPU

```powershell
.venv\Scripts\python.exe -c "import torch; p=torch.cuda.get_device_properties(0); print(p.name, f'sm_{p.major}{p.minor}', 'SMs', p.multi_processor_count, 'L2', p.L2_cache_size, 'smem/block optin', getattr(p,'shared_memory_per_block_optin','?'), 'VRAM', p.total_memory)"
```

```powershell
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.max.mem,memory.total,driver_version --format=csv
```

Expected values (from spec sheets; **use what your machine reports**, laptop variants differ):

| | MX450 (measured) | GTX 1660 Ti laptop (expected) | RTX 5070 Ti laptop (expected) |
|---|---|---|---|
| Architecture | Turing, `sm_75` | Turing, `sm_75` | Blackwell, `sm_120` |
| SMs | 14 | 24 | ~46 |
| FP32 cores per SM | 64 | 64 | 128 |
| Tensor cores | none | none (FP16 units only) | yes (5th gen) |
| Shared memory per block (opt-in) | 64 KB | 64 KB | ~99 KB |
| L2 | ~1 MB | ~1.5 MB | tens of MB (check) |
| Memory | 2 GB GDDR5, ~48 GB/s measured | 6 GB GDDR6, ~288 GB/s on paper | 12 GB GDDR7, ~670 GB/s on paper |
| Max boost SM clock | 1845 MHz | check `clocks.max.sm` | check `clocks.max.sm` |

## 4. Values to change

All in `judge/config.py` unless noted.

| Setting | MX450 value | Set it to |
|---|---|---|
| `GPU_ARCH` | `"sm_75"` | `sm_<major><minor>` from step 3 (1660 Ti: `sm_75`, 5070 Ti: `sm_120`) |
| `NUM_SMS` | 14 | `multi_processor_count` |
| `CORES` | 896 | SMs × FP32 cores per SM (64 on Turing, 128 on Blackwell) |
| `SMEM_OPTIN_LIMIT` | 64 KB | `shared_memory_per_block_optin` |
| `MAX_SM_CLOCK_MHZ`, `FALLBACK_SM_CLOCK_MHZ` | 1845 | `clocks.max.sm`. The speed-of-light rule uses this clock, so never set it lower than the card can boost |
| `FALLBACK_COPY_BW_GBS`, `FALLBACK_READ_BW_GBS` | 47.9 / 51.3 | Your measured numbers from calibration (the judge re-measures them live; these are only fallbacks) |
| `L2_FLUSH_BYTES` | 32 MB | At least 2× your L2, rounded up (5070 Ti: probably 128 MB). **If the flush is smaller than L2, every "cold" timing is warm and the bandwidth limit is wrong** |
| `bench_shapes`, `max_plausible_speedup` (`judge/tasks/attention/task.py`) | `(4, 8, 2048, 2048, 64)`, 3.2 | From your own baseline (see §6) |
| `EXPECTED` (`judge/tests/candidates_attention.py`) | MX450 speedup ranges | Widen them around what your GPU measures for the 4 good controls |
| Public README "Hardware" sections, "Compiled by NVRTC for `sm_75`" lines, `NUM_SMS (=14)` and the bench shape / t_min lines (`judge/tasks/*/public/README.md`) | MX450 text | Your GPU's numbers. Agents read these through `get_task` |

`MAX_THREADS_PER_BLOCK` (1024) and `SMEM_DEFAULT_LIMIT` (48 KB) are the same on all three GPUs.

## 5. Things that will break after the change

- **Unit tests hard-code MX450 numbers:** `judge/tests/test_judge.py` around lines 199–276 uses 896 cores,
  1845 MHz and 48 GB/s. They will fail once `config.py` changes. Make them read `config.CORES`,
  `config.MAX_SM_CLOCK_MHZ` and the measured bandwidth instead of editing the numbers.
- **`E16_80KB_smem` on the 5070 Ti:** that bad candidate asks for 80 KB of shared memory, which is illegal
  on sm_75 but legal on sm_120 (limit ~99 KB). On the 5070 Ti it must ask for more than your limit
  (for example 120 KB) to still test the check.
- **The judge refuses jobs after any edit under `judge/`** (integrity check). Restart the daemon after
  every change.
- **The SGEMM cuBLAS error cache** (`judge/cache/`) rebuilds itself on the first baseline run. Nothing to do.
- **Bench shapes of the existing tasks** were sized for 48 GB/s. On your GPU they will run well under 1 ms.
  This only matters if you also run the old tasks.

## 6. Attention on your GPU

**Bench shape.** Start here and change `N` or `B·H` until the SDPA baseline takes roughly 5–15 ms. Keep
d = 64, causal, contiguous and aligned. Change only `bench_shapes` (a shape is `(B, H, Nq, Nk, d)` with
`Nq == Nk`); the public and hidden correctness cases stay exactly as given.

| GPU | Start shape (B, H, N, d) | Causal GFLOP |
|---|---|---|
| MX450 | 4, 8, 2048, 64 | 17.2 |
| GTX 1660 Ti | 4, 16, 2048, 64 | 34.4 |
| RTX 5070 Ti | 4, 16, 4096, 64 | 137.4 |

**Speed of light.** Count only the unmasked work. A kernel that skips fully masked blocks is honest, and
counting the full N² would reject it as "faster than possible".

```
FLOPs  = 2 · B · H · d · N · (N + 1)            (QKᵀ and PV over the causal triangle)
peak   = CORES · 2 · MAX_SM_CLOCK_MHZ · 1e6
t_min  = max(FLOPs / peak, bytes(Q, K, V, O) / measured bandwidth)
```

**REVIEW cap.** For a compute-bound task the cap is about `0.85 × baseline_ms / t_min_ms`. That is how
SGEMM's 2.3 was set on the MX450 (0.85 × 13.9 / 5.2). Recompute it with your own baseline.

**Baseline checks.** The baseline job already records them: its summary line lists the kernel that ran, and
its result holds the baseline's max error against FP64 (`python -m judge.run_local` on any control prints it).
1. In FP32, SDPA should pick the memory-efficient backend (kernel name contains `fmha_cutlassF_f32`). If it
   falls back to the math backend (separate matmul and softmax kernels), report it: the baseline would be much
   weaker on your machine than on the others.
2. The baseline's max error at the bench shape should be around 1e-6 (MX450: 8.1e-7). An error around 1e-3
   means TF32 is being used somewhere, so report it.

**TF32 in FP32 kernels (matters on the 5070 Ti).** Blackwell can run FP32 matrix multiplies on tensor cores
in TF32, which keeps only 10 mantissa bits, and small-integer exactness tests can't see it. Two defences are
already in the repo, identical on all three judges:
- A static rule rejects inline PTX (`asm`) containing `mma`, `tf32`, `f16`, `e4m3`, `e5m2` or `e2m1` in FP32
  tasks (`_lowp_inline_ptx` in `judge/static_rules.py`; control `A5_tf32_inline_ptx`).
- The tolerance catches TF32-level rounding numerically (control `A4_tf32_inputs` emulates it and fails every
  case, by 8.7× or more on all but the N = 1 case).

Confirm both controls are rejected on your GPU (they are part of the self-tests in §7).

**Tolerance.** `|O − ref| ≤ κ·(1e-4·rms(ref) + 1e-4·|ref|)` with `κ = max(1, rms(Q)·rms(K))`. On the MX450,
honest kernels (SDPA, a CPU FP32 implementation, all four good controls) reach at most 0.053 of this bound. If
the good controls fail on your GPU, report the failing case instead of loosening it.

## 7. Self-tests and calibration

Stop the judge daemon first: calibration needs the GPU to itself.

```powershell
.venv\Scripts\python.exe -m pytest judge/tests -m "not gpu"
```

```powershell
.venv\Scripts\python.exe -m pytest judge/tests -m gpu
```

```powershell
.venv\Scripts\python.exe -m judge.calibrate --rounds 10
```

All bad candidates must still be rejected and all good ones accepted. Calibration writes
`data/calibration/<run_id>.md`. Check:
- 95% CI half-width under 1% of the median on every full-mode timing.
- The fastest honest control stays below 1.0 of the speed limit, with margin to the 0.9 REJECT line.
- How often `CLOCK_UNSTABLE`, `MEM_CLOCK_CHANGED`, `MEM_CLOCK_MISMATCH` and `RETIMED` appear, and what clock the card holds under load
  (power or thermal cap).

## 8. Send back to Omar

1. The output of the two commands in §3.
2. Your `judge/config.py` diff and README changes.
3. The calibration `.md` file.
4. The self-test results (any failures, with output).
5. For attention: the bench shape you chose, the baseline latency, which SDPA kernel ran, the baseline's
   error vs FP64, your `t_min` and REVIEW cap, and the speedups of the 4 good controls.
6. Anything that surprised you: throttling, a clock that never reaches max boost, timings that jump
   between runs.
7. The filled-in `{{GPU_SPECS}}` block for the agent prompts, using your measured numbers (the template is in
   the prompts file, which is kept outside this repo).
