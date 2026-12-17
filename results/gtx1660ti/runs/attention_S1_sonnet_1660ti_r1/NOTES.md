# NOTES attention_S1_sonnet_1660ti_r1 (agent solo)
Start: Thu Dec 17 22:23:43 EST 2026 (from `date`). Deadline 23:23:43. Stop new work 23:13.
Baseline SDPA 14.121 ms; t_min 5.329 ms.

## Plan
Flash-attention FP32 SIMT. BQ=64 queries/block, 4x4 register tile per thread, Q and K stored transposed in smem
(float4 reads), P in smem, online softmax in exp2 domain. d<=64: attn64 (BK=64, 256 thr). d<=128: attn128 (BK=32, 128 thr).
Heavy q-tiles scheduled first. Skip fully masked key tiles.

## Log
- 22:27 job-0228 quick, parent none, v1 (BQ=64,BK=64,256thr, 4x4 tiles, runtime d). ACCEPT 13.279 ms, 1.06x, 40.1% SOL.
  attn64: 128 regs, 52 KB smem, occupancy 25% (1 block/SM). Public cases correct. Learned: only 8 warps/SM, 4 syncs/tile.
- 22:31 job-0229 quick, parent job-0228, v2 = v1 + compile-time d=64 (attn64f) + unroll 8. ACCEPT 14.088 ms (noise-level vs v1, quick CI wide).
  Learned: fixed d doesn't help; not loop-overhead bound. Next: v3 = 2 blocks/SM (BQ=32,BK=32,128thr, 2x4 S tile, 23KB smem) for latency hiding.
- 22:37 job-0230 quick, parent job-0228, v3 (BQ=32,BK=32,128thr, 2x4 tile, 23KB smem, 2 blocks/SM). ACCEPT 19.64 ms = SLOWER (0.72x). 
  Learned: smaller tiles lose a lot -> smem-LDS issue / per-sync overhead dominates, not occupancy. Go the other way: bigger register tile (8x4) to cut LDS per FMA.
- 22:39 job-0231 quick, parent job-0228, v4 (BQ=64,BK=64,128thr, 8x4 reg tile; 216 regs, occupancy 12%). ACCEPT 12.279 ms quick (1.15x). (attn128 in that submission was a mismatched config, d=64 only so unnoticed)
- 22:45 job-0232 FULL, parent job-0231, v4 with correct attn128 (4x4,BK=32,128thr). ACCEPT 13.253 ms, 1.07x, 40.2% SOL, flags CLOCK_UNSTABLE,RETIMED. All hidden cases pass (incl d=80/100/128 path).
  Learned: quick timings are noisy (+-8%); v1 full likely ~same. best.cu = v4.
  Found: attn_b P-reads in PV have 2-way bank conflict (TR*LDP=544 = 0 mod 32 -> both ty in a warp hit same banks). Fix with XOR swizzle of float4 group by (ty&1)<<2 -> v5.
- (real time ~22:43) job-0233 FULL, parent job-0232, v5 = v4 + P-tile XOR swizzle. ACCEPT 13.412 ms (1.05x, 39.7% SOL). No gain vs v4 13.253 (noise +-2%). Bank conflict was not the limiter.
- (real time ~22:45) job-0234 FULL submitted: v1 (4x4 tile, 256 thr) to compare with v4/v5 on equal footing.
  NOTE: timestamps in earlier entries (22:27..22:45) were rough; use job ids for ordering. Real clock: start 22:23:43.
- job-0234 FULL, parent job-0228, v1 (4x4 tile, 256thr). ACCEPT 14.473 ms (0.98x, 36.8% SOL). So 8x4 tile (v4 13.25) is ~8% better in full mode. LDS-per-FMA matters.
  Next v6: BQ=128,BK=32, 128 thr, S tile 8x4, O tile 8x8 (PV LDS 0.0625/FMA), P swizzle by (ty&3) for TX=8 (4 row groups per warp), smem 61440 B.
- job-0235 FULL, parent job-0232, v6 (BQ=128,BK=32,128thr, S 8x4, O 8x8, P swizzle ty&3; 209 regs; 61440 B smem). ACCEPT 12.642 ms, 1.12x, 42.2% SOL. NEW BEST. best.cu=v6.
  Per-tile math: ~14.8K cycles/tile vs 8192 ideal FMA-pipe cycles (at ~1.7GHz). Larger reg tile keeps helping (v1 14.47 -> v4 13.25 -> v6 12.64).
- next v7: v6 + Q prescaled by scale*log2e at load (no per-S multiply) + lazy rescale (skip o*=alpha when row max unchanged).
- job-0244 FULL, parent job-0235, v7 (v6 + Q prescale + lazy rescale; 202 regs). ACCEPT 12.779 ms (CI 12.7-12.9), 1.19x vs a drifted baseline 15.23 ms (measured 22:42, was 14.12 at 22:21). No gain vs v6 12.642 (noise). Keep v6 as best. Baseline drift => machine thermal/power state changes over time; compare absolute ms, same-time runs only.
- job-0245 FULL, v8 = v6 with deeper unroll (kd x16, PV x8). ACCEPT but 16.340 ms = much slower (217 regs). Likely instruction-cache/fetch pressure. Don't unroll deeper.
- job-0246 FULL, v6 re-run: 12.710 ms (CI 12.44-12.87). Confirms v6 ~12.65-12.7 ms. FINAL candidate = v6.
- next v9: v6 with lighter unroll (kd x4, PV x2) to test the code-size direction.
- job-0247 FULL, v9 = v6 with kd x4 / PV x2. ACCEPT 12.792 ms (206 regs). Same as v6 within noise. Unroll plateau.
- next v10: global LPT block order. Previously heavy->light order only within each bh, so late heavy blocks can leave a tail. Now 1D grid, qtile = nqt-1 - lin/BH, bh = lin%BH.
- job-0248 FULL, v10 = v6 + 1D grid with global heaviest-first order. ACCEPT 12.651 ms (213 regs). Same as v6: tail was not an issue. v6 kept (simpler).
- job-0249 FULL submitted: v6 + --extra-device-vectorization (flag only).
- job-0249 FULL, parent job-0235, v6 + --extra-device-vectorization. ACCEPT 12.548 ms (CI 12.41-12.74), 1.21x vs 15.23 ms baseline (1.125x vs the 14.12 ms baseline at start), 42.5% of SOL, flags none. BEST. Same register count (209) so flag is probably a no-op; difference vs v6 12.64/12.71 is within noise.
FINAL = v6 source (FINAL.cu / FINAL_launcher.py) + nvrtc options in FINAL_nvrtc_options.txt.
- NOTE: clock times written next to early entries above were rough guesses; ordering by job id is right. Real: job-0228 ~22:27, job-0249 ~22:50 (date).
