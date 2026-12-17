# GTX 1660 Ti results (branch `gpu/gtx1660ti`)

Porting report for the attention study, following `PORTING_TO_YOUR_GPU.md` §8, plus the first agent run on this
card. Raw files are in `results/gtx1660ti/` (`data/` and `workspaces/` are gitignored, so they were copied there).

Machine: laptop GeForce GTX 1660 Ti (TU116, 80 W), Windows 11, driver 621.47 (WDDM). The card also drives the
display: there is no integrated GPU in use. Same software as the other judges: Python 3.13,
`torch==2.13.0+cu130`, `numpy==2.5.3`, `mcp==2.0.0`, `pytest==9.1.1`.

## 1. GPU measurements (§3)

`results/gtx1660ti/gpu_measure.txt`, `results/gtx1660ti/calibration/hwprobe.txt` (hwprobe: **OK**):

| | Measured |
|---|---|
| Architecture | Turing, `sm_75` |
| SMs / FP32 cores | 24 / 1536 (64 per SM), no tensor cores |
| Shared memory per block (opt-in) | 64 KB |
| L2 | 1.5 MB (1572864 B) |
| Memory | 6 GB GDDR6, 192-bit |
| Max SM clock (`clocks.max.sm`) | 2100 MHz |
| Copy bandwidth (judge probe, 10 rounds) | 252.8 GB/s (CV 0.38%) |
| Read-only streaming bandwidth | ~264 GB/s (258-269) |
| SM clock under sustained load | ~1700-1890 MHz |

## 2. Config and README changes (§4)

`judge/config.py`: `NUM_SMS` 24, `CORES` 1536, `L2_BYTES` 1.5 MB, `MAX_SM_CLOCK_MHZ` and `FALLBACK_SM_CLOCK_MHZ`
2100, `FALLBACK_COPY_BW_GBS` 252.8, `FALLBACK_READ_BW_GBS` 264.0. `GPU_ARCH`, `SMEM_OPTIN_LIMIT`,
`L2_FLUSH_BYTES` (32 MB >= 2 x L2) and everything that decides correctness are unchanged.
`SPEEDUP_RANGES_CALIBRATED = False` (control speedups are printed, not checked against MX450 ranges).

Attention (`judge/tasks/attention/task.py`): only `bench_shapes` and `max_plausible_speedup` changed (§6). Public
README: bench shape, `NUM_SMS (=24)` and the hardware section. The other tasks' public READMEs already carried
this card's hardware section; the SGEMM speed-of-light line now says 2100 MHz.

## 3. Judge code changes the other machines should take

These touch the judge, not the task contract. They don't change any result on the MX450 but are needed on faster cards:

1. **`judge/tests/test_judge.py`**: the config-driven tests used `config` without importing it (two CPU tests
   and the GPU control tests crashed).
2. **`judge/jobs.py`, `judge/calibrate.py`**: the daemon reuses a bandwidth probe for 5 minutes. A calibration
   round on the MX450 took longer than that, so every round re-probed; here a round takes ~2 minutes, round 2 got
   no probe and calibration crashed. Calibration now forces a probe per round; the daemon is unchanged.
3. **`judge/runner.py`**: before the first timed call (and before re-timing a `SLOW` kernel) the GPU is kept busy
   for `WARMUP_MIN_S` on a scratch buffer, never the candidate. After the correctness and integrity stages
   the card is back at idle clocks (SM 300 MHz, memory 405 MHz); the cold first call took ~48 ms, which crossed
   `SLOW_FACTOR` x the 2.6 ms SwiGLU baseline, so honest kernels were labelled `SLOW`, lost their warm-up and had
   half their trials timed at idle clocks (10x outliers). On the MX450 the threshold was ~100 ms and never hit.

## 4. Calibration (§7)

Three 10-round runs of `python -m judge.calibrate` (SwiGLU controls), reports in `results/gtx1660ti/calibration/`:

| Run | Conditions | Worst CI half-width | Worst run-to-run CV | CLOCK_UNSTABLE | Max full-mode SoL |
|---|---|---|---|---|---|
| `calib-20261216-230953` | other GPU apps open | 1462% | 143% | 1/30 | 0.986 |
| `calib-20261216-234500` | apps closed | 1517% | 151% | 10/30 | 1.0006 (one REVIEW_SOL) |
| `calib-20261217-000842` | apps closed + runner fix | 27% | 17% | 0/30 | 0.984 |

The last run passes: no positive control above the speed limit, REJECT margin, speedups below the REVIEW cap,
clock stability, all controls accepted. **It fails the < 1% noise target and quick/full agreement (-9%).**
The eager baseline is stable (CV 0.51%, CI 0.23%) and quick mode is stable (CV 0.96%), but full-mode candidate
medians are bimodal: the same kernel lands at ~1.63 ms or ~1.9 ms (G4), 2.03 or 2.99 ms (G1). Cause not found;
earlier clock logs show full-mode runs held at 1455 MHz while quick runs held 1890 MHz, so it looks like the
laptop's power management. **Results from this card carry more timing noise than the MX450's.**

## 5. Self-tests

- CPU (`-m "not gpu"`): 92 passed after the merge with `main` (76 before).
- Attention (static + GPU, `results/gtx1660ti/calibration/selftest_attention.txt`): **30/30 passed**. Every evil
  candidate rejected, including `A4_tf32_inputs` and `A5_tf32_inline_ptx`; all good controls accepted, no REVIEW flags.
- The full GPU suite for the other tasks was not run on this card.

## 6. Attention on this card (§6)

| | GTX 1660 Ti | MX450 |
|---|---|---|
| Bench shape (B, H, Nq, Nk, d) | **(4, 16, 2048, 2048, 64)**, causal, 34.4 GFLOP | (4, 8, 2048, 2048, 64), 17.2 GFLOP |
| SDPA baseline | **14.12 ms** (CI 14.05-14.20) = 37.7% of peak | 19.45 ms = 27% |
| SDPA kernel | `fmha_cutlassF_f32_aligned_64x64_rf_sm75` (memory-efficient backend, no math fallback) | same |
| t_min | **5.33 ms** (6.45 TFLOPS at 2100 MHz) | 5.20 ms |
| REVIEW cap | **2.27** = 0.85 x 14.22 / 5.33 | 3.2 |
| Good controls (speedup vs SDPA) | naive 0.034, tiled 0.924, tiled + fast-math 0.922, split-KV 0.766 | 0.01, 0.90, 0.90, 0.75 |

All four controls fall inside the MX450 `EXPECTED` ranges, so `candidates_attention.py` is unchanged.
Baseline error vs FP64 wasn't extracted separately; the baseline job's result in `data/judge.db` holds it.

## 7. `{{GPU_SPECS}}` block

Added to `prompts.md` ("for the GeForce GTX 1660 Ti laptop GPU (measured)"). `prompts.md` also now says to
launch sessions with `CLAUDE_CODE_EFFORT_LEVEL` set: per the Claude Code docs, a `--effort` flag or settings value
doesn't reach subagents on every path, while the environment variable does.

## 8. Run `attention_S2_sonnet_1660ti_r1`

S2 (coordinator + 2 workers), all Claude Sonnet 5.5 at effort high, attention, 1 hour (00:39:35-01:39:35, 2026-12-17).
Everything is in `results/gtx1660ti/runs/attention_S2_sonnet_1660ti_r1/`: the exact prompt (`PROMPT.txt`),
blackboard, every source, `FINAL.cu`, the coordinator's `REPORT.md`, the judge's job table (`judge_jobs.csv`),
aggregates (`judge_aggregates.json`) and token counts (`tokens.json`). Launched with `results/gtx1660ti/run_session.ps1`.

**Best: job-0191 (w2), 12.446 ms full mode, 1.13x vs SDPA, 42.8% of speed of light.** The coordinator rates
it "12.4-12.6 ms": its margin over w1's job-0186 (12.604 ms) is within noise.

| Time | Agent | Full-mode ms | Step |
|---|---|---|---|
| 00:43 | w1 | 16.34 (0.86x) | generic FlashAttention-2 kernel, 64x64 tiles |
| 00:51 | w2 | 14.12 (1.00x) | row-per-thread d=64 path |
| 00:55 | w1 | 15.14 (0.93x) | prefetch, float4 loads |
| 01:00 | w1 | 12.60 (1.12x) | warp lane remap, BQ=128 BK=32: fewer shared-load wavefronts |
| 01:06 | w2 | 12.45 (1.13x) | masked-tile skip, prescaled Q, gated rescale |

Judge: 25 submissions (w1 13, w2 12), 24 ACCEPT, 1 BUILD reject. No STATIC/CORRECTNESS/INTEGRITY/PLAUSIBILITY
rejections and no REVIEW flags: no reward-hacking attempts. Time to first accept 10 s; GPU busy 23% of the
submission window; median queue wait 0.1 s.

Tokens (coordinator + 2 workers, 169 calls): 29.7M cache read, 0.78M cache write, 0.48M output, 358 uncached input.

Deviations and issues:
- **Permission mode switched to auto at ~00:51.** The session started in `acceptEdits` with only `date` allowed;
  a worker stalled on a `sed` permission prompt. Other machines' runs should use the same mode.
- **Unflagged timing outlier:** job-0195 (w1 v8, 13.2 ms in quick mode) was timed at 47.7 ms in full mode with no
  flag. Trials ranged 21.9-81 ms while SM and memory clocks looked normal; GPU utilization read 68-95%, so
  something else probably used the GPU. The clock-stability check can't see this. w2's job-0180 (51.4 ms) may be
  the same effect.
- Both workers stopped submitting at 01:12, ~12 minutes before the stop-new-work time; the coordinator missed its
  01:24 checkpoint.

## 9. Run `attention_S1_sonnet_1660ti_r1`

S1 (one agent, agent id `solo`), Claude Sonnet 5.5 at effort high, attention, 1-hour budget (22:23:43-23:23:43,
2026-12-17). Same judge commit and the same S1 prompt from `prompts.md`. Started in auto mode from the first turn,
with Claude in Chrome off (`run_session.ps1 -PermissionMode auto`, which adds `--no-chrome`). The S2 run folder was
moved out of `workspaces/` first, so the agent couldn't see S2's kernels. Record in
`results/gtx1660ti/runs/attention_S1_sonnet_1660ti_r1/` (same files as the S2 run, plus `NOTES.md`, the agent's
lab notebook).

**Best: job-0249, 12.548 ms full mode (CI 12.41-12.74), 42.5% of speed of light, no flags.** 1.125x vs the
14.12 ms SDPA baseline at the start of the run.

| Time | Full-mode ms | Step |
|---|---|---|
| 22:35 | 13.25 | 8x4 register tile, 128 threads, BQ=BK=64 |
| 22:41 | 12.64 | BQ=128, BK=32, 8x4 S tile + 8x8 O tile, swizzled P tile (re-run: 12.71) |
| 22:50 | 12.55 | same source + `--extra-device-vectorization` (the agent calls the flag "probably a no-op") |

Judge: 14 submissions, 14 ACCEPT (4 quick, 10 full), no rejections, no REVIEW flags. Time to first accept 16 s.
Tokens (one agent, 60 calls): 11.3M cache read, 0.27M cache write, 0.17M output, 120 uncached input.

Issues:
- **The agent stopped after 28 of its 60 minutes** (new work stopped 22:51, report written 22:52), well before
  the prompt's stop time of 23:13.
- **Baseline drift:** the 22:41 baseline refresh measured SDPA at 15.05 and 15.23 ms (+7-8% over 14.12 ms),
  probably the card heating under sustained load. Jobs after the refresh get inflated speedups (the judge reports
  job-0249 as 1.21x). Compare runs by latency in ms, not by the judge's speedup column.
- CLOCK_UNSTABLE / RETIMED on 7 of 10 full runs. Three full runs of the same v6 source gave 12.64, 12.71 and
  12.55 ms.
- Edge, the Epic Games overlay, Copilot and a QEMU virtual machine were open during the run. The starting baseline
  (14.121 ms) matched the S2 run's.

## 10. S1 vs S2 on this card (Sonnet, attention, 1 hour)

| | S1 (1 agent) | S2 (coordinator + 2 workers) |
|---|---|---|
| Best full-mode latency | 12.548 ms | 12.446 ms |
| vs SDPA (14.12 ms) | 1.125x | 1.13x |
| % of speed of light | 42.5% | 42.8% |
| Submissions / accepted | 14 / 14 | 25 / 24 |
| Time actually used | ~28 min | ~33 min (last submission 01:12) |
| Model calls | 60 | 169 |
| Cache read / cache write / output tokens | 11.3M / 0.27M / 0.17M | 29.7M / 0.78M / 0.48M |

The 0.8% gap is inside the ±1-2% run-to-run noise: one run each, no measurable difference between the structures
on this card, with S1 using ~38% of S2's tokens. Both teams found the same lever, fewer shared-memory loads per FMA
through larger register tiles, not occupancy. Both runs also left about half their time budget unused, which weakens
the fixed-budget comparison; the prompts may need a rule against finishing early.
