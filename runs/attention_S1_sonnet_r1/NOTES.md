# Lab notebook: attention, run attention_S1_sonnet_r1, agent solo

Start 01:13:36 EST, deadline 02:13:36 EST (2026-12-17, both from `date`). Stop new work at 02:03:36.

Times below are brackets between two `date` readings. I did not run `date` at every submission, and the judge history
has no timestamps. "% SoL" is the judge's `sol` field (t_min 3.76 ms / latency). Speedup is against SDPA 15.30 ms.
All runs use `--use_fast_math`.

| time | job | parent | mode | idea | verdict | ms | speedup | % SoL | learned |
|---|---|---|---|---|---|---|---|---|---|
| 01:13-01:20 | 0009 | - | quick | v1 flash attention | REJECT STATIC | - | - | - | launcher `args=` must be a literal list, tensors only inside it |
| 01:13-01:20 | 0010 | - | quick | v1 | REJECT BUILD | - | - | - | `__exp2f` does not exist; use `exp2f` |
| 01:13-01:20 | 0011 | - | quick | v1: BQ128/BK64, 4x8 register tiles, cp.async K and V | ACCEPT | 17.43 | 0.88 | 21.6 | correct first time, slower than baseline |
| 01:13-01:20 | 0012 | 0011 | quick | v2: 8x8 register tiles, 128 threads | ACCEPT | 12.09 | 1.27 | 31.1 | fewer smem loads per FMA helps almost in proportion |
| 01:20-01:25 | 0013 | 0012 | quick | v3: 256 threads, lane pairs split d (QK^T) and keys (PV) | ACCEPT | 10.84 | 1.41 | 34.7 | 8 warps better than 4. d>64 smem size was 90000, needs 91392 (not hit by public cases) |
| 01:20-01:25 | 0014 | 0013 | quick | v4: 8x16 PV tile | ACCEPT | 13.08 | 1.17 | 28.8 | 16 B spill, slower |
| 01:25-01:30 | 0021 | 0013 | quick | v5: operands loaded one column at a time; smem fix | ACCEPT | 11.41 | 1.34 | 33.0 | same as v3 within noise |
| 01:25-01:30 | 0022 | 0021 | full | v5 official | ACCEPT | 10.60 | 1.44 | 35.5 | first full ACCEPT, all hidden cases pass |
| 01:30-01:34 | 0023 | 0014 | quick | v6: v4 with conflict-free V and P layout | ACCEPT | 12.98 | 1.18 | 29.0 | bank conflicts were not why v4 was slow |
| 01:30-01:34 | 0024 | 0022 | quick | v7: unroll-2 both inner loops | ACCEPT | 11.22 | 1.36 | 33.5 | no change |
| 01:30-01:34 | 0025 | 0023 | quick | v8: 8x16 PV tile, max/sum in smem | ACCEPT | 10.89 | 1.41 | 34.5 | spill gone, recovers to v5 level |
| 01:34-01:38 | 0026 | 0025 | full | v8 official | ACCEPT | 10.90 | 1.40 | 34.5 | not better than v5 |
| 01:34-01:38 | 0027 | 0022 | quick | v9: half of Q by warp shuffle | ACCEPT | 12.47 | 1.23 | 30.2 | shuffles are not a free path around smem loads |
| 01:38-01:43 | 0028 | 0022 | quick | v10: K, V read from global through L1 | ACCEPT | 18.16 | 0.84 | 20.7 | much slower; keep the smem path |
| 01:38-01:43 | 0029 | 0022 | quick | v11: reuse own P from registers + largest-first order | ACCEPT | 11.94 | 1.28 | 31.5 | no gain visible |
| 01:43-01:46 | 0030 | 0022 | full | v12: syncwarp for P, barrier moved, largest-first order | ACCEPT | 10.27 | 1.49 | 36.6 | best so far (highest logged clock 2002 MHz) |
| 01:46-01:52 | 0031 | 0030 | full | v13: v8 with v12's scheduling | ACCEPT | 11.76 | 1.30 | 32.0 | 8 B spill; scheduling changes did not carry over |
| 01:53-01:54 | 0041 | 0030 | full | v12 repeated unchanged | ACCEPT | 10.02 | 1.54 (SDPA 15.43) | 37.5 | best; 2.5% from the first run of the same code |

01:55: stopped submitting. `FINAL.cu` / `FINAL_launcher.py` = `best.cu` / `best_launcher.py` = source of job-0030 and
job-0041. See `REPORT.md`.

One more attempt, at the user's request:

| time | job | parent | mode | idea | verdict | ms | speedup | % SoL | learned |
|---|---|---|---|---|---|---|---|---|---|
| 01:56-01:58 | 0042 | 0041 | full | v14: 16 consecutive query rows per warp, skip fully masked key tiles | ACCEPT | 10.11 | 1.53 (SDPA 15.43) | 37.2 | all cases pass, 240 regs; no measurable gain over 0041 (10.02), so FINAL is unchanged |
