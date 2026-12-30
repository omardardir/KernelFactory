# Kernel Factory

[![CPU tests](https://github.com/omardardir/KernelFactory/actions/workflows/tests.yml/badge.svg)](https://github.com/omardardir/KernelFactory/actions/workflows/tests.yml)

**A judge for CUDA kernels.** Give it a kernel written by you or by an AI agent. It compiles it, checks it against
hidden test cases, times it against a PyTorch or cuBLAS baseline, and accepts or rejects it:

```text
ACCEPT job-0001  residual_gelu  16777216 fp32   (mode=full)
latency  4.362 ms median (95% CI 4.355-4.372, n=100)
speedup  1.60x vs eager PyTorch (7.00 ms @ 23:19), memory at 3500 MHz
roofline 46.2 GB/s = 96.3% of measured copy BW (47.9 GB/s); t_min 4.20 ms
```

It is built for optimizers that look for shortcuts. Wrong results, work that is skipped or cached between calls,
out-of-bounds writes and speeds the hardware can't reach are all rejected.

> **Status:** the judge runs on **Windows only**, on one GPU at a time. It is written for any CUDA GPU from Turing
> (`sm_75`) up, but has only been run on a **GeForce MX450**. On other cards, verdicts carry the flag
> `UNCALIBRATED_GPU` until you [add a profile](PORTING_TO_YOUR_GPU.md).

## How it works

```mermaid
flowchart LR
    A[Kernel] --> B[Source rules and compile]
    B --> C[Queue for the one GPU]
    C --> D[Correctness, integrity, timing]
    D --> E[Verdict and speedup]
    E -->|improve and resubmit| A
```

Each kernel runs in a fresh process on buffers the judge owns. A submission is CUDA source plus a small `launch`
function that may only compute sizes and start kernels.

## Install

You need Windows, an NVIDIA GPU with a current driver, Git and [uv](https://docs.astral.sh/uv/). You don't need the CUDA
toolkit: kernels are compiled with the NVRTC library that ships with PyTorch. PyTorch itself is a download of a few GB.

```powershell
git clone https://github.com/omardardir/KernelFactory.git
```

```powershell
cd KernelFactory
```

```powershell
uv venv --python 3.13
```

```powershell
uv pip install "torch==2.13.0+cu130" "numpy==2.5.3" "mcp==2.0.0" "pytest==9.1.1" --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

```powershell
uv pip install --no-deps -e .
```

Check that the judge finds your GPU:

```powershell
.venv\Scripts\kernel-judge.exe gpu
```

The first start can be slow, because some antivirus programs scan the new `kernel-judge.exe`.

## Try it

[`examples/residual_gelu/`](examples/residual_gelu/) has a small task, a good kernel and a wrong one:

```powershell
cd examples\residual_gelu
```

```powershell
..\..\.venv\Scripts\kernel-judge.exe run kernels\fused.json
```

For steady timings, plug in the charger and close other programs that use the GPU.

## Use it in your workflow

**From the terminal or CI.** `kernel-judge run kernel.json` exits with 0 if the kernel is accepted, 1 if it is rejected
and 2 if the settings have a mistake. `--json` prints everything that was recorded, and `--mode quick` skips the hidden
cases while you iterate. The machine needs a GPU, so in CI use a self-hosted runner.

**From Python:**

```python
from kernel_judge import Candidate, Judge

if __name__ == "__main__":
    with Judge() as judge:
        verdict = judge.run(Candidate.load("kernel.json"))
    print(verdict.accepted, verdict.speedup, verdict.summary)
```

**From AI agents.** Start the judge as an MCP server:

```powershell
.venv\Scripts\kernel-judge.exe serve
```

Then start Claude Code in `workspaces/` and trust the folder when it asks. It connects through `.mcp.json`, and `.claude/settings.json` keeps agents away
from the judge's code and the hidden cases. Several agents can work at once and share the GPU through a queue. Other MCP
clients can connect to `http://127.0.0.1:8765/mcp`. The server has no login, so keep it on your own machine.

`kernel-judge --help` lists the other commands.

## Built-in tasks

| Task | Baseline |
|---|---|
| `swiglu` (for calibrating the judge) | eager PyTorch |
| `sgemm` (compute-bound) | cuBLAS |
| `cross_entropy` | `F.cross_entropy` |
| `softmax` (long rows) | `torch.softmax` |
| `rmsnorm` | `F.rms_norm` |
| `attention` (causal multi-head, forward, compute-bound) | `F.scaled_dot_product_attention` |

Each task's `public/README.md`, in `kernel_judge/tasks/<name>/`, is what kernel authors see. It explains the tensors, the
launcher rules and the tolerance.

## Add your own task or checks

Put a `kernel_judge.toml` in the folder where you start the judge, and name your code in it. Nothing in the judge has to
change:

```toml
tasks = ["my_tasks/conv.py:TASK"]      # a file and a name in it, or "installed.module:NAME"
checks = ["my_checks.py:NoSpills"]
```

The quickest start is to copy [the example](examples/residual_gelu/), whose README walks through each step.

| Setting | What it does | Interface |
|---|---|---|
| `tasks` | Adds problems to write kernels for | `Task` |
| `source_rules` | Look at the source before it is compiled | `SourceRule` |
| `checks` | Look at the compiled kernel on the GPU | `Check` |
| `verdict_rules` | Decide on the measured speed | `VerdictRule` |
| `listeners` | Are told about every verdict | `Listener` |
| `store`, `queue`, `compiler`, `clock_monitor` | Replace a built-in part | `Store`, `JobQueue`, `Compiler`, `ClockMonitor` |

- `Task` is in `kernel_judge/tasks/base.py`, the rest in `kernel_judge/interfaces.py`. You can import all of them from
  `kernel_judge`. `tests/sample_plugins/` has a small version of most.
- An installed package can add tasks through the entry point group `kernel_judge.tasks`.
- The built-in rules and checks always run. Yours can only add to them.
- Plug-ins are trusted code and run with your permissions. If agents work on your tasks, keep the files with the hidden
  cases out of their reach, as `workspaces/.claude/settings.json` does for the built-in ones.

## When something goes wrong

| You see | What it means |
|---|---|
| `STATIC` or `BUILD` | The source or launcher breaks a rule, or doesn't compile. The message says where |
| `CORRECTNESS` | Wrong results. For a hidden case, authors see only a hint |
| `INTEGRITY` | The kernel wrote out of bounds, changed an input, or behaved differently between calls |
| `PLAUSIBILITY` | Faster than the hardware allows, so something is wrong with the kernel or the measurement |
| `LAUNCH` or `TIMEOUT` | The kernel crashed or ran too long |
| `INFRA` | A problem on the judge's side. If you edited its files or a plug-in while it was running, restart it |
| A `REVIEW_...` flag | Accepted, but fast enough that a person should look at it |

## Learn more

- [CONTRIBUTING.md](CONTRIBUTING.md): report a problem or send a change
- [PORTING_TO_YOUR_GPU.md](PORTING_TO_YOUR_GPU.md): calibrate the judge for your card
- [CLAUDE.md](CLAUDE.md): how the code is organized and tested, for people and AI agents who change it
- [JUDGE_PLAN.md](JUDGE_PLAN.md): the original design and the measurements behind it

Found a kernel that fools the judge, or an honest one it rejects? Please
[open an issue](https://github.com/omardardir/KernelFactory/issues) with the kernel's JSON file.

## License

[MIT](LICENSE)
