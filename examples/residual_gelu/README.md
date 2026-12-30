# Example: your own task

A complete task that lives outside the judge: `out = x + gelu(y)`. PyTorch needs two operations and a temporary tensor
for it, so there is room for a faster, fused kernel.

| File | What it is |
|---|---|
| `kernel_judge.toml` | Names the task and the check. The judge reads it when you start it in this folder |
| `task.py` | The task: inputs, hidden cases, FP64 reference, PyTorch baseline, speed limit |
| `checks.py` | An extra check: reject kernels that spill registers |
| `kernels/fused.json` | A good kernel |
| `kernels/skips_tail.json` | A wrong kernel: it skips the last elements when the length isn't a multiple of 4 |
| `judge_it.py` | Judges both kernels from Python |

## Try it

After the [installation](../../README.md#install):

```powershell
cd examples\residual_gelu
```

```powershell
..\..\.venv\Scripts\kernel-judge.exe selftest --task residual_gelu
```

This needs no GPU time. It checks that the cases can catch wrong answers such as all zeros. Then judge the good kernel:

```powershell
..\..\.venv\Scripts\kernel-judge.exe run kernels\fused.json
```

On a GeForce MX450 it printed this (the first run also times the baseline, about 30 seconds in total):

```text
ACCEPT job-0001  residual_gelu  16777216 fp32   (mode=full)
latency  4.362 ms median (95% CI 4.355-4.372, n=100)
speedup  1.60x vs eager PyTorch (7.00 ms @ 23:19), memory at 3500 MHz
roofline 46.2 GB/s = 96.3% of measured copy BW (47.9 GB/s); t_min 4.20 ms
```

`t_min` is the speed limit: the time it takes just to move the bytes that `cost()` returns. This kernel is at 96% of
it, so there is almost nothing left to gain.

Now the wrong one:

```powershell
..\..\.venv\Scripts\kernel-judge.exe run kernels\skips_tail.json
```

```text
REJECT job-0003  residual_gelu  category=CORRECTNESS  (mode=full)
detail   hidden case failed: odd length
```

It passes both public cases, and only a hidden case with an odd length catches it. `odd length` is the `hint` of that
case, and it is all an agent gets to see. The command line also prints the full reason, for you.

## Make it yours

1. Copy this folder anywhere and rename the task.
2. Rewrite `make_inputs`, `alloc_outputs`, `reference`, `baseline` and `cost`. `kernel_judge/tasks/base.py` describes
   every field and method.
3. Choose hidden cases for the mistakes you expect: odd sizes, extreme values, misaligned pointers, padded rows. Give
   each a `hint` that helps without giving the case away.
4. Choose the tolerance from the error of an honest FP32 kernel, then run `selftest`.
5. Write one good and one wrong kernel, as here, and check that both get the verdict you expect.

Kernel authors get a README generated from the class docstring. To write it yourself, add `public/README.md` next to
`task.py`.
