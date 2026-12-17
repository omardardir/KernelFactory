# attention, run attention_S1_sonnet_r1 (single agent)

## Best result

| job | mode | latency | speedup vs SDPA | % of speed of light | % of nominal peak |
|---|---|---|---|---|---|
| **job-0041** | full, ACCEPT | **10.019 ms** (95% CI 9.956-10.056) | 1.54x (SDPA 15.43 ms) | 37.5% | 52.5% |
| job-0030 (same source) | full, ACCEPT | 10.270 ms (95% CI 10.216-10.338) | 1.49x (SDPA 15.30 ms) | 36.6% | 51.2% |

`FINAL.cu` and `FINAL_launcher.py` hold that source (NVRTC option `--use_fast_math`). The two runs of identical code
differ by 2.5%, so treat the kernel as "about 10.0-10.3 ms", not 10.02 exactly.

## Design

- One block per (128-query block, head), 256 threads, 99,072 B of shared memory holding the Q, K, V and P tiles.
  K and V tiles (64 keys) are copied from L2 with `cp.async`, V during QK^T and the next K during softmax and PV.
- QK^T: each thread accumulates an 8x8 tile over half of d; lane pairs add their halves with one shuffle exchange.
- Softmax: running max and sum per query row, reduced with shuffles inside a warp.
- PV: each thread accumulates 8 rows x 8 output dims over half of the keys; the halves are added once at the end.
- P rows are private to a warp, so storing P needs only `__syncwarp`.
- Blocks run largest first within groups of 8 heads.
- d <= 64 is zero-padded to 64, with scalar loads for unaligned data; d > 64 uses a second instance padded to 128.

## Path to the best kernel

| step | job | ms | what changed |
|---|---|---|---|
| v1 | 0011 (quick) | 17.43 | first correct flash-attention kernel, 4x8 tiles |
| v2 | 0012 (quick) | 12.09 | 8x8 tiles (-31%) |
| v3 | 0013 (quick) | 10.84 | 8 warps instead of 4, by splitting d and keys across lane pairs (-10%) |
| v5 | 0022 (full) | 10.60 | operands loaded column by column; d > 64 memory size fix; first official accept |
| v12 | 0030, 0041 (full) | 10.27, 10.02 | warp-private P, moved barrier, largest-first order (-3% to -5%) |

Quick and full numbers are not strictly comparable. The v12 gain is small relative to clock instability, its three
changes were never tested separately, and applying the same changes to v8 (v13) came out slower (11.76 vs 10.90 ms).
I cannot say which change helped, or be sure that any one of them did.

## What did not work

| job | idea | result | reading |
|---|---|---|---|
| 0014, 0023 | 8x16 PV tile | 13.1, 13.0 ms | both spilled 16 B; fixing bank conflicts (0023) did not help |
| 0025, 0026 | same, running max/sum moved to shared memory, no spill | 10.89, 10.90 ms | somewhat fewer loads than v5 on paper, but no faster |
| 0024 | unroll inner loops by 2 | 11.22 ms | no change |
| 0027 | half of Q by warp shuffle | 12.47 ms | slower |
| 0028 | K and V read through L1 | 18.16 ms | much slower |
| 0029 | reuse own P from registers, largest-first order | 11.94 ms | no visible gain at quick-mode noise |
| 0031 | v8 plus v12 scheduling | 11.76 ms | slower, 8 B spill |
| 0042 | v12 with each warp skipping fully masked key tiles (full, ACCEPT) | 10.11 ms | no measurable gain over 0041; the estimated 1.5% is below the 2.5% repeat spread |
| 0009, 0010 | first submissions | STATIC, BUILD | launcher `args` rule; `__exp2f` does not exist |

## Where the time probably goes (an inference, not measured)

From v1 to v2, latency fell roughly in step with the number of 128-bit shared-memory loads, at about 8 cycles per load per SM,
or 64 bytes per clock. The 8x8 design needs 1 byte of loads per FMA, which at that rate caps it near half of peak
(measured: about 50%). Larger tiles would lower the ratio but need more than the 255 registers a thread has.

The model is incomplete: v8 has fewer loads than v5 and was not faster. I had no profiler counters or disassembly,
so load bandwidth, latency stalls and compiler scheduling are not separated.

## Flags and judge observations

- All full runs carry `CLOCK_UNSTABLE` and `RETIMED`. No `REVIEW` or `PLAUSIBILITY` flag, no suspected judge bug.
- The highest logged clock varied from 2002 to 2580 MHz between full runs while "nominal peak" stayed at 2220 MHz,
  so the percent-of-peak lines do not normalize for clock.
- Quick mode varied by about 10% between runs of similar kernels, too coarse to judge changes of a few percent.
- Job-0013 allocated 90,000 B of shared memory on the d > 64 path where 91,392 B were needed. It was a quick job and
  public cases do not reach that path; fixed from job-0014 on.

## Process gaps

- I did not run `date` at every submission, so `NOTES.md` gives time brackets.
- `best.cu` and `best_launcher.py` were written at the end, not after each new best.

## Next, with more time

1. Separate v12's three changes with repeated full runs.
2. Repeat job-0042 (skipping masked tiles) enough times to see whether it beats job-0041.
3. Test the load-bandwidth model with pairs of correct kernels that differ only in load count.
4. Look for a split of the accumulators that lowers loads per FMA without spilling, for example by giving QK^T and PV
   to different warps. It did not fit in shared memory in the pipelined forms I sketched.
