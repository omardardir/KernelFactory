# Setting up the judge on the RTX 3050 Laptop GPU (branch `gpu/rtx3050laptop`)

Everything in `judge/config.py` for this card is **provisional** (datasheet values). Nothing measured on this card
is valid until steps 1-5 pass. Results from this card are a separate experiment: never mix them with the MX450's
or another card's in one comparison.

## 0. Environment (once)
Windows Smart App Control blocks PyTorch's unsigned `torch.dll` on this laptop (WinError 4551), so the judge runs in
WSL2 Ubuntu. Timings from WSL2 may not match native Windows ones. In Ubuntu, from the repo folder:
```bash
uv venv --python 3.13 ~/.kernelfactory/venv
uv pip install --python ~/.kernelfactory/venv/bin/python "torch==2.13.0+cu130" "numpy==2.5.3" "mcp==2.0.0" "pytest==9.1.1" --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
export KF_DATA_DIR=~/.kernelfactory/data      # keep SQLite on the Linux disk
```
Wherever a step below says `.venv\Scripts\python.exe`, use `~/.kernelfactory/venv/bin/python`.
Status and results: `results/rtx-3050-laptop/summary.md`.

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
git commit -m "RTX 3050 Laptop: calibrated config (hwprobe OK, calibrate <run_id>, self-tests green)"
```
Copy `data/calibration/*` somewhere safe (it is gitignored): the paper cites it.

## 7. Runs
Same prompts, run-id format and procedure as the MX450 runbook (`kf_kit/OMAR_RUNBOOK.md`): one run at a time,
45 min, archive the run folder between runs, auto-memory off.

## Laptop entry point
```powershell
.venv\Scripts\python.exe -m judge.run_laptop
```
Runs hwprobe, then times every task's baseline and judges its honest control kernels. It writes
`results/rtx-3050-laptop/results.md` and `results.json`, including the charger state and GPU power limit.

## Notes for this card
- **Plug the charger in.** On battery the card is capped at 35 W (default limit 80 W). Use Windows' best-performance
  power mode and keep the same setting for calibration and every run.
- sm_86 (Ampere), 16 SMs, 2048 cores, 4 GB. Shared memory goes up to 99 KB per block, so the E16 control now asks for
  128 KB (80 KB is legal here).
- The card has tensor cores. The tasks are FP32 on CUDA cores for comparability with the other GPUs, so this branch
  also rejects low-precision PTX in FP32 tasks (judge/static_rules.py).
