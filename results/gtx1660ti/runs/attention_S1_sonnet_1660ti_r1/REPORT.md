# REPORT attention_S1_sonnet_1660ti_r1 (agent solo, Sonnet)

Start 22:23:43 EST, written 22:52 (all times from `date`). Stopped new work at 22:51, well before the 23:13 cut-off.

## Result
- Best full ACCEPT: **job-0249**, 4x16x2048x2048x64 FP32 causal attention
- Latency **12.548 ms** (median of 100, CI 12.41-12.74), 2.74 TFLOPS, **42.5 % of speed of light** (t_min 5.329 ms), flags none.
- Speedup: 1.21x vs the 15.23 ms SDPA baseline the judge measured at 22:42, 1.125x vs the 14.12 ms baseline measured at 22:21 (the baseline drifted by 8 % during the run, so I compare absolute ms).
- Source: `FINAL.cu` + `FINAL_launcher.py` (v6), nvrtc options in `FINAL_nvrtc_options.txt` (`--use_fast_math --extra-device-vectorization`).
  The same source without the extra flag gave 12.642 ms (job-0235) and 12.710 ms (job-0246), so the flag is probably a no-op and the three runs agree to within noise.

## What the kernel does
FlashAttention-style FP32 SIMT kernel, no tensor cores.
- One block = 128 queries (BQ), 32 keys per tile (BK), 128 threads (4 warps), 61 440 B dynamic smem, 209 regs, no spills.
- Q is staged once as Q^T in smem; each key tile is staged as K^T (float4 reads), then reused for V (row-major). K for tile t+1 and V for tile t are prefetched into registers.
- S tile: 8 rows x 4 cols per thread (3 LDS.128 per 32 FMA). Online softmax in the exp2 domain, row max by shuffles over the 8 lanes of a row group. P goes through smem (XOR-swizzled by `ty&3` to avoid bank conflicts), then O tile 8 rows x 8 cols per thread (about 0.06 LDS per FMA).
- Causal: key tiles beyond the last query row are never visited; the mask is only applied on diagonal and edge tiles; heavy q-tiles are scheduled first.
- Generality: arbitrary strides, 4-byte alignment (all global access is scalar), any d <= 64 (predicated), Nq != Nk, size-1 / odd lengths (zero-filled smem, -inf guarded). d in 65..128 uses a second kernel `attn128` (4x4 tile, DT=128, BK=32, 62 464 B smem). Every full run passed all hidden cases, including the d > 64 path.

## Path of ideas (job id, latency, mode)
- job-0228 v1, 4x4 tile, BQ=BK=64, 256 threads, 52 KB smem: 13.28 ms quick; **14.47 ms full** (job-0234).
- job-0229 v2, d=64 compile-time specialisation: 14.09 quick. No change, dropped.
- job-0230 v3, BQ=BK=32, 2 blocks/SM for latency hiding: 19.64 quick. Much worse (more LDS per FMA and more syncs per FLOP).
- job-0231 / job-0232 v4, 8x4 register tile with 128 threads, BQ=BK=64: 12.28 quick, **13.25 full** (-8 % vs v1 full).
- job-0233 v5, XOR swizzle of the P tile: 13.41 full. No change (noise).
- job-0235 v6, BQ=128, BK=32, 8x4 S tile + 8x8 O tile, swizzle (ty&3): **12.64 full** (-4.6 % vs v4). Re-run job-0246: 12.71.
- job-0249 v6 + `--extra-device-vectorization`: **12.548 full**, best.
- Tried with no gain: v7 (Q pre-scaled + lazy rescale) 12.78 (job-0244); v9 lighter unroll 12.79 (job-0247); v10 global heaviest-first 1D grid 12.65 (job-0248).
- Worse: v8, deeper unroll (S x16, PV x8): 16.34 ms (job-0245), probably instruction-cache pressure (217 regs).

## What failed and why
- Occupancy was not the lever: v3 got 2 blocks/SM and was 48 % slower. The kernel responds to fewer shared-memory loads per FMA (bigger register tiles): 4x4 -> 8x4 -> 8x8 gave 14.47 -> 13.25 -> 12.64.
- Bank-conflict fix, scale folding, lazy rescale, tail ordering, unroll tuning: all inside the +-1-2 % noise.
- Deep unrolling hurts (v8).

## Flags / suspected judge issues
- No REVIEW or PLAUSIBILITY flag. CLOCK_UNSTABLE and RETIMED appeared on several full runs (informational).
- SDPA baseline drifted 14.12 ms (22:21) -> 15.23 ms (22:42): the machine's thermal / power state changes over the hour, so speedup vs baseline is not comparable between jobs.
- Quick mode is noisy (+-8 %; v4 quick 12.28 vs full 13.25); I used full mode for every decision after job-0231.
- My own slip: job-0231 (quick) was submitted with a mismatched `attn128` instantiation (blocks of 256 threads for a 64-thread template). Quick cases are d=64 only, so it could not matter; every full run used the correct config.

## What I would try next
1. The remaining gap is a hard smem limit (about 61 KB/block => 4 warps/SM, 12 % occupancy). Cut smem to get 8 warps with 8x4+ tiles: swizzled unpadded Q^T / K^T (16 KB each) and P in warp-private halves, so BQ=128, BK=64 with an 8x8 S tile fits in 64 KB.
2. Vectorised global K/V loads (LDG.128 / STS.128) with a runtime alignment fallback; the scalar load / transposed store path is about 4 % of issued instructions.
3. A 2-stage K/V pipeline with separate K and V buffers to drop from 4 to 2 `__syncthreads` per tile once smem allows.
4. Inspect SASS-level register bank conflicts for the 8x4 FFMA blocks (no profiler access here).
