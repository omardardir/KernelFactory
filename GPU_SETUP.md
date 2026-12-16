# Setting up the judge on the RTX 5070 Ti Laptop GPU (branch `gpu/rtx5070ti`)

Everything in `judge/config.py` for this card is **provisional** (datasheet values). Nothing measured on this card
is valid until steps 1-5 pass. Results from this card are a separate experiment: never mix them with the MX450's
or another card's in one comparison.

## 0. Environment (once)
```powershell
git checkout gpu/rtx5070ti
uv venv --python 3.13
uv pip install "torch==2.13.0+cu130" "numpy==2.5.3" "mcp==2.0.0" "pytest==9.1.1" --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

## 1. Hardware check
```powershell
.venv\Scripts\python.exe -m judge.hwprobe
```
Must end with `OK`. On `MISMATCH`, put the *measured* value into `judge/config.py` (for `MAX_SM_CLOCK_MHZ`: the
`nvidia-smi` max SM clock or higher, never lower) and re-run. Save the final output as `data/calibration/hwprobe.txt`.

## 2. CPU self-tests
```powershell
.venv\Scripts\python.exe -m pytest judge/tests -m "not gpu" > data\calibration\selftest_cpu.txt 2>&1
```

## 3. Calibration (daemon stopped)
```powershell
.venv\Scripts\python.exe -m judge.calibrate --rounds 10
```
Read `data/calibration/<run>.md`: CI half-width < 1%, run-to-run spread small, fastest positive control <= 1.0 x
the speed limit (REVIEW) and well above 0.9 (REJECT). If a control lands above 1.0 x the limit, the bandwidth probe
or `FALLBACK_*` values are off: stop and report. Note the measured copy and read bandwidth.

## 4. Speedup caps (REVIEW flags)
Start the daemon, wait ~1 min for the baselines, then from any Claude Code session in `workspaces\` call
`get_task` for each task (or read the baseline rows in `data/judge.db`). For every task set in
`judge/tasks/<task>/task.py`:

    max_plausible_speedup = round(1.1 * baseline_ms / t_min_ms, 2)

(SGEMM: baseline = cuBLAS, t_min at the max boost clock.) Restart the daemon after editing.

## 5. GPU self-tests
```powershell
.venv\Scripts\python.exe -m pytest judge/tests -m gpu -s > data\calibration\selftest_gpu.txt 2>&1
```
All 48 evil candidates must be rejected and all 14 controls accepted with no `REVIEW_SPEEDUP`/`REVIEW_PEAK`.
`SPEEDUP_RANGES_CALIBRATED = False` here, so control speedups are printed, not checked against the MX450 ranges.
If a control gets `REVIEW_SPEEDUP`, the cap from step 4 is too low.

## 6. Commit the calibrated config
```powershell
git add judge/config.py judge/tasks
git commit -m "RTX 5070 Ti: calibrated config (hwprobe OK, calibrate <run_id>, self-tests green)"
```
Copy `data/calibration/*` somewhere safe (it is gitignored): the paper cites it.

## 7. Runs
Same prompts, run-id format and procedure as the MX450 runbook (`kf_kit/OMAR_RUNBOOK.md`): one run at a time,
45 min, archive the run folder between runs, auto-memory off.

## Notes for this card
- New architecture: sm_120 (Blackwell). NVRTC from torch 2.13+cu130 supports it; the NVIDIA driver must be recent
  enough for CUDA 13.
- The card has tensor cores. The tasks are FP32 on CUDA cores for comparability with the other GPUs, so this branch
  also rejects low-precision PTX in FP32 tasks: inline asm with .f16/.bf16/.tf32/fp8 types and mma/wgmma/tcgen05
  instructions (judge/static_rules.py).
- L2 is 40-48 MB depending on the source (hwprobe reports the real size; put it in L2_BYTES). L2_FLUSH_BYTES is
  128 MB, enough either way. Bench shapes are unchanged, so the memory-bound kernels' working sets
  (100-400 MB) still exceed L2.
- Kernels run in well under 1 ms at these shapes (SGEMM t_min is about 0.5-0.6 ms). Check calibration CI widths carefully;
  if they are much worse than the MX450's 0.21%, tell the team before running agents.
- Max SM clock: nvidia-smi often reports ~3.1 GHz on this card; hwprobe enforces config >= that.

- Laptop GPU: clocks and power limit depend on the laptop's TGP setting (60-115 W) and its power mode. Plug the
  charger in, set the vendor's performance/turbo mode and Windows' best-performance power mode, and keep the same
  setting for calibration and every run. Expect power-capped clocks under SGEMM, as on the MX450.
