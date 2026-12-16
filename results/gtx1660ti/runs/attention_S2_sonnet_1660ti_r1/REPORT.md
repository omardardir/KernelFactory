# REPORT: attention, run attention_S2_sonnet_1660ti_r1 (GTX 1660 Ti, sm_75)

Start 00:39:35, deadline 01:39:35 (times from `date`).

## Result
- **Best job: job-0191 (w2, mode=full, ACCEPT): 12.446 ms, 1.13x vs SDPA baseline (14.120 ms), 42.8% of speed of light (t_min 5.33 ms).** Flags: CLOCK_UNSTABLE and RETIMED (informational). 138 regs, 59904 B dynamic smem, 0 spills, occupancy 25%.
- `FINAL.cu` and `FINAL_launcher.py` are byte-identical copies of `w2/best.cu` / `w2/best_launcher.py` (= `w2/x1.cu`, verified with `cmp`), the source of job-0191.
- I did NOT re-submit it as `coord`. At 01:31 the stop-new-work time (01:24:35) had passed, so the result rests on w2's own full run. Its margin over job-0186 (12.604 ms) is 1.3%, which is within the ±1-2% run-to-run noise. The honest summary is "12.4-12.6 ms".

## Path of ideas (job, worker, gain)
| Job | Worker | Mode | ms | Idea |
|---|---|---|---|---|
| job-0165 | w1 | full | 16.336 | v1 generic FA2: BQ64 x BK64, 256 thr, 4x4 register tiles, transposed padded smem, heavy blocks first. First valid fallback (all d). |
| job-0170 | w2 | full | 14.120 | Row-per-thread d=64 kernel (Q/O rows in registers, broadcast float4 K/V) + w1 generic for d!=64. Same as SDPA. |
| job-0174 | w1 | full | 15.136 | v3c: next-tile register prefetch, float4 global loads on aligned path, fully unrolled S/PV loops (-1.2 ms vs v1). |
| job-0186 | w1 | full | 12.604 | **v4, the big step (-2.5 ms vs v3c):** warp lane mapping 8 key-groups x 4 row-groups, BQ=128, BK=32. K and Q smem reads become 1 wavefront each. Shared-load wavefronts, not FFMA count, were the bottleneck. |
| job-0191 | w2 | full | 12.446 | x1 on v4: warp-level masked-tile skip, Q prescaled by scale*log2e, `__any_sync`-gated rescale, float4 P stores (-1.3%, noise level). |

## Strategy and how it changed
- Plan at 00:39: compute-bound on FFMA (no tensor cores), so register-tiled FA2 with online softmax, masked-tile skipping and heavy-first scheduling. w1 = generic robust kernel (the correctness floor), w2 = specialized d=64 fast path, recombined by dispatch in the launcher.
- Shared-load wavefront analysis (w1, v4) mattered far more than FFMA count. The two lineages converged on it: w2's row-per-thread design stalled at 14.08 ms, so at ~01:02 I moved w2 onto w1's v4 base and split the axes (w1: syncs / double buffering / S-phase LDS; w2: masking, stores, launch config).
- Last round (01:08): w2 declined the BK=16 two-blocks-per-SM idea after smem arithmetic (Q tile alone is 33.8 KB); w1 ported x1 into its 2-sync v5 (v8), which was slower.

## Division of work and communication
- Two lanes, reports only on triggers (first ACCEPT, >=5% gain, flags, stuck, 01:00/01:24 checkpoints). Blackboard with per-worker append-only logs worked for sharing sources and findings. Both workers produced valid fallbacks early.
- What did not work well: the two workers explored overlapping ground until I split axes (~01:02); w2's first 20 minutes on row-per-thread produced no gain over w1's lineage. My reporting triggers were too sparse after 01:08: both workers went quiet and the 01:24 checkpoint was missed, so I only saw the final reports at 01:31. Workers also wrote some wall-clock times from estimates, and I made one such error myself (corrected on the blackboard).

## What failed and why
- w1 v2 (BQ48 BK32, 2x4 tiles, 2 blocks/SM): 20.9 ms. Smaller micro-tiles lose more than occupancy gains.
- w1 v6 (128 threads, 8x4/8x8 tiles): 20.1 ms, 255 regs, 12% occupancy.
- w1 v7 (BQ128 BK64): 13.12 ms, 229 regs. w1 v5 (separate K/V, 2 syncs): 12.585 vs 12.81 quick, noise, so sync count is not the bottleneck.
- w1 v8 (v5 + x1): 13.2 ms quick.
- w2 v3 (4 rows/thread, d split over 4 lanes): 15.8 ms; v4 quad design: 51.4 ms (cause not found); v5/v6 row-per-thread variants: 14.46-14.81 ms; `-maxrregcount` was ignored for v2.

## Flags and suspected judge issues
- job-0195 (w1 v8, full): ACCEPT at 47.7 ms with no flags, while the same kernel was 13.2 ms in quick mode. Test time was also longer. Looks like a GPU or system disturbance, or a timing glitch, not a kernel cliff. w2's job-0180 (51.4 ms) may be the same effect. Full timings around 01:13 should be treated with suspicion.
- job-0170 (14.1199 ms) equals the SDPA baseline (14.120) to four digits, and two different d=64 designs both measured 14.08 ms in quick mode. Not a clamp (other kernels differ), but unexplained.
- CLOCK_UNSTABLE and RETIMED appeared on the best runs (informational).

## What I would try next
- Take the lever w2 identified: cut shared-load wavefronts further, by keeping P out of smem (register/shuffle PV) or staging Q in half-d slabs, which would free smem for 2 blocks/SM or BK=64.
- Fuse the next tile's QK^T with the current tile's PV to hide softmax latency (estimated <=5%).
- Re-run the final candidate several times in full mode to separate x1 from v4 beyond noise, and investigate the 47.7 ms / 51.4 ms outliers.
- Reach the ~14.08 ms "ceiling" question with a clean experiment: a pure-FFMA microbenchmark is not allowed through the judge, so compare instruction counts per pair for the best kernel.
