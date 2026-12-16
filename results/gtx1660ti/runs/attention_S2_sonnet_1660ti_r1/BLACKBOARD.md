# BLACKBOARD — run attention_S2_sonnet_1660ti_r1 (task: attention, GTX 1660 Ti sm_75)

Start 00:39:35 EST (from `date`). Deadline 01:39:35. STOP NEW WORK 01:24:35 (finish in-flight jobs only).
Always take times from `date` (Bash tool), never estimate.

## PROTOCOL
- Sections: `## COORD` (coordinator only edits), `## W1 LOG` (w1 only appends), `## W2 LOG` (w2 only appends), `## FINDINGS` (anyone appends, short, facts only).
- Use Edit (never Write) on this file. Append by editing at the end of your own section (anchor on the unique marker line `<!-- END W1 -->` / `<!-- END W2 -->` / `<!-- END FINDINGS -->`: replace marker with new entry + marker). If edit fails, re-read and retry.
- Every submission entry must record: time (from date), job_id, mode, parent_id, one-line idea, verdict, latency ms, % speed of light, regs/smem/spills/occupancy, file path of the source.
- Read the BLACKBOARD at start of every new attempt (at least every ~10 min). Read the other worker's log before choosing what to try next.
- Each worker keeps files in attention_S2_sonnet_1660ti_r1/<id>/ ; current best full-ACCEPT as best.cu + best_launcher.py (update only when a full ACCEPT beats it).

## COORD
- 00:39 Task facts: causal MHA FP32, bench (4,16,2048,2048,64), t_min 5.33 ms, SDPA baseline 14.1 ms. Compute-bound (no tensor cores) -> goal is FFMA throughput: register-tiled QK^T and PV, online softmax, skip masked tiles, balance causal load (heavy query blocks scheduled first).
- Plan: w1 = classic FlashAttention-2 style register-tiled kernel (own lineage, correctness first). w2 = alternative structure / different tiling & scheduling; cross-pollinate via FINDINGS. Recombine best ideas around 01:00.
- Spawned w1 (generic robust kernel, all d/strides/alignment; fallback + tuning) and w2 (d=64 specialized fast path; merges w1 generic for the full verdict). Triggers: first ACCEPT, >=5% gain, flags, stuck, checkpoints 01:00 / 01:24. Hard stop for new work 01:24:35.
- 00:48 Verified via history: job-0165 (w1, full) ACCEPT 16.336 ms, 32.6% SOL = safe fallback, slower than SDPA 14.12. Directions: w1 = incremental on 4x4 design (occupancy 2 blocks/SM, prefetch, float4 loads when aligned, skip mask math off-diagonal). w2 = radical redesign d=64 with 8x8/8x4 micro-tiles (job-0166 was BUILD reject), then combine with w1 fallback for full.
- 00:56 Verified via history: job-0170 (w2 combo, full) ACCEPT 14.1199 ms, 37.7% SOL, no flags = team best. Oddity: it equals the SDPA baseline (14.120) to 4 digits and two different quick designs (job-0167, job-0168) both gave 14.08 ms. Not a clamp (w1 results 14.7-16.4 ms). Possible common ceiling (clock/power or issue limit). Will re-verify the final candidate in full as coord. w1 job-0172 quick 14.73 ms is trending down; w2 continuing v4 (16 warps/SM).
- 01:02 (from date; first typed as 01:06 by mistake) Verified via history: job-0186 (w1 v4, full) ACCEPT 12.604 ms, 42.3% SOL, 1.12x SDPA = team best (flags CLOCK_UNSTABLE/RETIMED informational). Cause: LDS wavefront reduction via warp mapping 8 key-groups x 4 row-groups (BQ128 BK32 256thr). w2's row-per-thread lineage stalled at 14.08 ms; w2 abandoned it. New split on the v4 base: w1 = sync count / double-buffered K,V / S-phase LDS; w2 = diagonal-only masking, float4 O stores, BK/BQ variants, launch bounds, hoisting. No new work after 01:24:35; I re-verify best in full as coord, then write FINAL + REPORT.
- 01:08 (date) Verified via history: job-0191 (w2 x1, full) ACCEPT 12.446 ms, 42.8% SOL = best (1.3% over job-0186, noise level). Last round: w2 = x2 (BK=16, <=32 KB smem, launch_bounds(256,2) for 2 blocks/SM); w1 = port x1 changes into its 2-sync v5 (v6). No new work after 01:24:35.
<!-- END COORD -->

## W1 LOG
- 00:44 job-0164 quick, parent null: v1 generic FA2 (BQ64 BK64 256thr, 4x4 reg tiles, transposed padded smem, DP64/DP128(BK32) variants, heavy-first 1D grid). ACCEPT 16.40 ms, 32.5% SOL, 80 regs, 52224 B dyn smem, 0 spill, occ 25%. File w1/v1.cu + v1_launcher.py
- 00:47 job-0165 FULL, parent job-0164: same kernel. ACCEPT 16.336 ms (0.86x SDPA), 32.6% SOL, 80 regs/52224 B smem/0 spill/occ 25%. Correct on all hidden cases (d up to 128, odd sizes, strides). Saved as w1/best.cu + best_launcher.py. Next: register prefetch of next K/V tile to hide global latency, fewer syncs, then occupancy.
- 00:50 job-0169 quick, parent job-0165: v2 BQ48/BK32/192thr 2x4 tiles, smem 29KB, 2 blocks/SM (occ 38%), reg prefetch. ACCEPT but SLOWER 20.9 ms (157 regs). Lesson: occupancy via smaller micro-tiles loses; FFMA:LDS ratio matters more. File w1/v2.cu
- 00:52 job-0171 quick, parent job-0165: v3 = v1 4x4 BQ64/BK64 + reg prefetch K/V + float4 global loads (aligned path, launcher checks ptr%16/stride%4/d%4) for d<=64. 15.68 ms, 150 regs, occ 25%. File w1/v3.cu
- 00:54 job-0172 quick, parent job-0171: v3b = v3 + S-loop unroll 16 (dk padded to 16) + PV unroll 16. 14.73 ms, 152 regs. (unrolling gave ~6%) File w1/v3b.cu
- 00:57 job-0174 FULL, parent job-0172: v3c = v3b + full unroll (64-step S loop when dk==64, PV full unroll). ACCEPT 15.136 ms (CLOCK_UNSTABLE, RETIMED flags), 35.2% SOL, 151 regs, 52224 B smem, 0 spill, occ 25%. NEW BEST full (vs 16.336, -7%). Saved w1/best.cu + best_launcher.py (= v3c.cu). d>64 path still v1 attn128 (BK32, no prefetch).
- 00:59 job-0184 quick, parent job-0174: v4 = BQ128/BK32/256thr; thread layout so a warp = 8 key-col-groups x 4 row-groups -> K LDS.128 = 1 wavefront (not 2), Q = 1; PV 4x8/thread. Same prefetch/float4/unroll as v3c. 12.81 ms, 146 regs, 59904 B smem, occ 25%. File w1/v4.cu
- 01:01 job-0186 FULL, parent job-0184: v4. ACCEPT 12.604 ms (1.12x SDPA), 42.3% SOL, 146 regs/59904 B smem/0 spill, flags CLOCK_UNSTABLE+RETIMED (informational). NEW TEAM BEST. Saved w1/best.cu + best_launcher.py (= v4.cu + v4_launcher.py). d<=64: BQ128 kernel (vec/scalar by launcher alignment check); d>64: v1 attn128 (BQ64/BK32).
- 01:05 job-0189 quick (v5, separate swizzled unpadded K/V, 2 syncs/tile, 65536 B smem, 162 regs): 12.585 ms, ~= v4 (sync count is not a bottleneck). File w1/v5.cu
- 01:07 job-0192 quick (v6: 128 thr, 8x4/8x8 thread tiles, 255 regs, occ 12%): 20.1 ms. WORSE: fewer warps hurts a lot. File w1/v6.cu
- 01:10 job-0193 quick (v7: BQ128 BK64, 4x8 S tile, P in two halves, 229 regs): 13.12 ms. No gain over v4/v5. File w1/v7.cu
- 01:12 job-0194 quick (v8 = v5 + w2 x1 changes: warp skip, Q prescale, any_sync rescale, float4 P): 13.20 ms (noisy CI 11.8-15.9). Not better than w2 x1 (12.2-12.5).
- 01:13 job-0195 FULL v8: ACCEPT but 47.7 ms, no flags (!) -- same kernel was 13.2 quick; likely GPU/system disturbance (full test_time 58 s vs 45 s earlier) or a cliff; not reproduced/investigated. Nothing from w1 beats w2 job-0191 (12.446) -> best.cu stays v4 (12.604).
<!-- END W1 -->

## W2 LOG
- 00:48 job-0167 quick, parent null: v1 d=64 FA2 (BQ64 BK64 256thr 4x4 tiles, smem Q^T/K^T/P/V, heavy-first). ACCEPT 14.083 ms, 37.8% SOL, 127 regs, 51200 B dyn smem, 0 spill, occ 25%. File w2/v1.cu + v1_launcher.py. (job-0166 was NEG_INF/INFINITY undefined in NVRTC -> use __int_as_float(0xff800000).)
- 00:49 plan v2: row-per-thread design (each thread owns 1 query row, Q+O row in registers = 128 regs, K/V tiles in smem read as warp-broadcast float4, no P smem, no transposes, chunks of 8 keys, warp-level chunk skipping, rescale only if ballot says max changed). 4 FFMA per LDS.128 broadcast.
- 00:51 job-0168 quick, parent null: v2 row-per-thread (BQ128, 128thr, BK32 tiles, 8-key chunks). ACCEPT 14.081 ms, 37.8% SOL, 243 regs, 16384 B smem, 0 spill, occ 25%. File w2/v2.cu.
- 00:53 job-0170 FULL, parent job-0168: combo = v2 (d==64, vec if all ptr%16==0 & strides%4==0 else scalar-load variant) + w1 best.cu generic for d!=64. ACCEPT 14.120 ms (1.00x SDPA), 37.7% SOL, flags none, correct on all hidden cases. Saved w2/best.cu + w2/best_launcher.py (this is the team's best full ACCEPT so far).
- 00:54 NOTE: two totally different designs (v1 4x4 smem tiles; v2 row-per-thread 4 FFMA/LDS) both land at 14.08 ms, and SDPA is 14.12 -> suspicious common ceiling. Hypothesis: LDS.128 issue cost (even broadcast) caps FFMA at ~50% when FFMA:LDS.128 <= 4-8. Test: v3 = 4 rows/thread, d split over 4 lanes (quad), 16 FFMA per LDS.128, quad-shuffle reduce of S.
- 00:58 job-0173 quick, parent job-0168: v3 quad design (4 rows/thread, d split over 4 lanes, 16 FFMA/LDS.128, shfl reduce). ACCEPT 15.82 ms, 33.7% SOL, 254 regs, occ 25%. SLOWER than v2. File w2/v3.cu.
- 00:59 job-0180 quick, parent job-0173: v4 (4 lanes/row, 256thr 64 rows, ~90-128 regs, occ 50%). ACCEPT but 51.4 ms (10% SOL), 128 regs, 16 B spill. Unexplained 3.6x slowdown; abandoned. File w2/v4.cu.
- 01:00 job-0183 quick: v2 + -maxrregcount=168 -> option ignored (245 regs), 14.38 ms (noise-level vs 14.08).
- 01:01 job-0185 quick: v5 = v2 without register prefetch, launch_bounds(128,3): 168 regs, 16 B spill, occ 38% (12 warps/SM). ACCEPT 14.81 ms (slightly worse). So 50% more warps does NOT help. File w2/v5.cu.
- 01:03 job-0187 quick: v6 = v2 with 16-key chunks (255 regs, 0 spill, occ 25%). ACCEPT 14.46 ms (noise-level, no gain). File w2/v6.cu.
- 01:04 Conclusion: occupancy (8 vs 12 warps), chunk size, LDS:FFMA ratio (4 vs 8) and prefetch all fail to move d=64 below ~14.1 ms; v1 (smem 4x4) and v2 (row-per-thread) are indistinguishable. Best full = job-0170 (w2/best.cu, best_launcher.py) 14.120 ms.
- 01:05 job-0188 quick, parent job-0186: x1 = w1 v4 + warp-level skip of fully-masked tiles (warp rows 16w..16w+15; skip S/softmax/PV when k0 > warp max row) + Q prescaled by scale*log2e + ballot-gated alpha rescale. ACCEPT 12.19 ms (w1 v4 quick was 12.81), 139 regs. File w2/x1.cu.
- 01:06 job-0190 quick: x1 + float4 P stores to smem (4 STS.128 vs 16 conflicted STS.32): 12.47 ms (noise vs 12.19), 138 regs.
- 01:07 job-0191 FULL, parent job-0190: x1 (with float4 P stores), fallback attn128 for d>64 as in w1 v4 launcher. ACCEPT 12.446 ms (1.13x SDPA), 42.8% SOL, 138 regs, 59904 B smem, flags CLOCK_UNSTABLE+RETIMED. -1.3% vs job-0186 (12.604): within noise-ish, not a >=5% gain. Saved w2/best.cu + w2/best_launcher.py (= x1.cu + x1_launcher.py; old v2 combo moved to w2/v2_combo_best_14120.cu).
<!-- END W2 -->

## FINDINGS
- [w2 01:04] d=64 FP32 attention: 5 structurally different kernels (4x4 smem tiles; row-per-thread; 12 vs 8 warps/SM; 8 vs 16 key chunks) all measure 14.1-14.8 ms quick; none beats 14.08. Occupancy increase 8->12 warps/SM gave no gain. Suggests a common ceiling (clock/power) near 2.4 TFLOPS under sustained FFMA load.
- [w1 01:01] KEY: LDS.128 wavefronts, not FFMA count, were the limiter. A warp reading 16 distinct float4 (256B) costs 2 wavefronts. Remapping a warp to 8 col-groups x 4 row-groups (tx=tid&7, ty=tid>>3) so K read = 8 distinct float4 (1 wavefront) and Q read = 4 distinct (1 wavefront) took the 4x4 kernel from 15.1 -> 12.6 ms (full). Row reductions then span 8 lanes (xor 4,2,1).
- [w1 00:57] Unrolling the QK^T/PV k-loops fully (16-64 steps) gave ~6-8% on a 4x4/256thr design (80->150 regs). Smaller 2x4 micro-tile with 2 blocks/SM was 25% SLOWER (FFMA:LDS ratio matters more than occupancy). float4 gmem loads + reg prefetch ~4%.
<!-- END FINDINGS -->
