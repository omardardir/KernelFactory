# Running the judge on your GPU

The judge detects your GPU and works on any CUDA card that the pinned PyTorch supports (`sm_75`, Turing, and
newer). It uses one GPU at a time. You don't edit any code to change cards.

What you get depends on whether your card has a **profile**, a small settings file with measured numbers:

| | Without a profile | With a profile |
|---|---|---|
| Correctness checks | Full | Full |
| Speedup against the baseline | Measured on your card | Measured on your card |
| "Too fast to be real" limits | The card's paper maximums, so looser | Your measured clock and bandwidth |
| `REVIEW_SPEEDUP` flag | Off | On, for tasks where you set a cap |
| Bench shapes | Each task's default, sized for an MX450 | Yours |
| Verdict flag | `UNCALIBRATED_GPU` | none |

Only the GeForce MX450 has a profile so far (`kernel_judge/gpus/mx450.toml`), and it is the only card the judge has been
run on. Other cards are covered by simulated tests.

## 1. See what the judge detects

```powershell
.venv\Scripts\kernel-judge.exe gpu
```

With several GPUs, the judge takes the first one CUDA lists. To pick another, set `CUDA_VISIBLE_DEVICES` to its
index or UUID before you start the judge. Baselines are stored per GPU model, so results from different models never
mix. Two cards of the same model do share baselines.

## 2. Write a profile

```powershell
.venv\Scripts\kernel-judge.exe gpu --write my_gpu.toml
```

Use it by pointing `KF_GPU_PROFILE` at the file, or by setting `gpu_profile` in `kernel_judge.toml`. If you put the file in `kernel_judge/gpus/` instead, the judge picks it
automatically for every card named in its `match` list.

```powershell
$env:KF_GPU_PROFILE = "my_gpu.toml"
```

Everything in a profile is optional. A value you leave out is detected.

| Setting | What to put there |
|---|---|
| `[gpu] max_sm_clock_mhz` | The highest clock the card reaches under load. The compute speed limit uses it, so **never set it too low**: honest kernels would be rejected. The starter value is the driver's maximum, which is safe |
| `[gpu] copy_bw_gbs`, `read_bw_gbs` | Measured bandwidth from calibration. Used only until the judge has measured it live |
| `[gpu] l2_flush_bytes` | Detected as 4x the L2 cache, at least 32 MB. If it is smaller than the L2, "cold" timings are warm |
| `[gpu] cores` | Detected as SMs x 64 (`sm_75`, `sm_80`) or x 128 (others). Correct it if your card differs |
| `[tasks.<name>] bench_shapes` | Problem sizes to time. Aim for a baseline of 5 to 15 ms; much shorter runs are noisy |
| `[tasks.<name>] max_plausible_speedup` | Speedups above this get a `REVIEW_SPEEDUP` flag. See step 3 |
| `[tasks.<name>.notes]` | Text for the `{{note:...}}` fields of the task's public README, such as a baseline time |
| `[control_speedups]` | Speedup range each good control kernel should reach. Used only by the judge's own tests |

`kernel_judge/gpus/mx450.toml` is a complete example.

## 3. Calibrate

Plug in the charger, set the power mode to **Best performance**, close other GPU programs and stop the judge daemon.

```powershell
.venv\Scripts\python.exe -m pytest tests
```

```powershell
.venv\Scripts\kernel-judge.exe calibrate --rounds 10
```

Every bad control must be rejected and every good one accepted. Calibration writes `data/calibration/<run_id>.md`.
Check that:

- the 95% CI half-width is under 1% of the median in full mode
- the fastest honest control stays below 1.0 of the speed limit
- `CLOCK_UNSTABLE`, `MEM_CLOCK_CHANGED`, `MEM_CLOCK_MISMATCH` and `RETIMED` are rare

Then set the REVIEW caps from your own baselines. The baseline time over the shortest possible time is the largest
speedup physics allows, so a cap belongs near it:

```
compute-bound:  t_min = FLOPs / (cores * 2 * max_sm_clock_mhz * 1e6)     cap = 0.85 * baseline / t_min
memory-bound:   t_min = bytes / measured bandwidth                       cap = about 1.05 * baseline / t_min
```

`get_task` shows the current `t_min` and baseline of every bench shape.

## 4. Don't change these

They decide whether a kernel is correct, or make timings comparable, so they are the same on every GPU: the task
contracts, hidden cases, seeds and tolerances, the static and integrity checks, and the timing protocol in
`kernel_judge/config.py`. If one of them doesn't work on your card, please open an issue instead.

For attention, also check the baseline once. Its summary line should name a `fmha_cutlassF_f32` kernel, and its
error against the FP64 reference should be about 1e-6. An error near 1e-3 means reduced precision (TF32) is in use.

## Limits

- The judge currently runs on Windows only.
- It needs `nvidia-smi` for clock readings. If the driver doesn't report a maximum clock, set `max_sm_clock_mhz`.
