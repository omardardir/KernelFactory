# RTX 3050 Laptop GPU: summary (2026-12-16)

Run in WSL2 Ubuntu (Python 3.13, torch 2.13.0+cu130), charger connected, 80 W GPU limit. Timings may not match native
Windows runs, and results from this card should not be mixed with another card's.

| Step | Result |
|---|---|
| `judge.hwprobe` | OK: sm_86, 16 SMs, 2048 cores, 1.5 MB L2, 2100 MHz max clock |
| CPU self-tests | 76 of 76 passed |
| GPU self-tests | 43 passed, 3 failed, 1 skipped (E14, which resets the GPU driver) |
| Calibration, 10 rounds | 6 of 8 checks passed |
| Bandwidth | 183.8 GB/s read+write, about 187 GB/s read-only |

Details: `results.md` (every verdict), `calib-20261216-232308.md`, `selftest_gpu.txt`.

## Open issues

1. **All three SGEMM controls are rejected in full mode** (the 3 failed self-tests). They miss one hidden case,
   17x33x4097, by about 4%: error 2.66e-4 against a limit of 2.56e-4, in 2 of 561 values. Plain serial FP32 summation on
   the CPU gives the same 2.66e-4. The limit is 4x cuBLAS's own error plus a small floor, and cuBLAS is accurate enough
   here that honest kernels fail. The rule was left unchanged because it is shared by the whole study. Until it is
   settled, SGEMM has no valid full-mode result on this card.
2. **Two calibration checks fail on timing noise** (limit 1%): worst CI half-width 6.3%, worst run-to-run CV 3.3%. Both
   come from G1_naive_fused, which had one 2.888 ms run against a typical 2.61 ms. G4_float4_streaming also reached a
   2.8% CI half-width once. The cause was not investigated.

## SGEMM, rough timings only

Quick mode (10 trials, public cases only) accepts all three. First bench shape, cuBLAS 3.79 ms:

| Kernel | Latency (ms) | vs cuBLAS |
|---|---|---|
| SG1_naive | 36.48 | 0.10x |
| SG2_tiled32 | 30.75 | 0.12x |
| SG3_reg4x4 | 8.44 | 0.45x |
