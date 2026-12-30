# Kernel Factory

A judge for AI agents that optimize CUDA kernels. Agents (Claude Code sessions) write kernels and submit them
through an MCP server. The judge compiles each candidate, checks it against hidden test cases, times it
against a PyTorch or cuBLAS baseline, and returns a verdict. All agents share one GPU through a FIFO queue.

> **Works on any CUDA GPU from Turing (`sm_75`) up, one GPU at a time, on Windows.** The judge detects the card and
> adapts its limits. So far it has only been run and calibrated on a GeForce MX450. On other cards, verdicts carry the
> flag `UNCALIBRATED_GPU` until you add a profile: see [PORTING_TO_YOUR_GPU.md](PORTING_TO_YOUR_GPU.md).

## The loop

```mermaid
flowchart LR
    A[Agent writes a kernel] --> B[submit via MCP]
    B --> C[Static checks and NVRTC compile]
    C --> D[Shared GPU queue]
    D --> E[Correctness and timing]
    E --> F[Verdict and speedup]
    F --> A
```

## Tasks

| Task | Baseline |
|---|---|
| `swiglu` (judge calibration) | eager PyTorch |
| `sgemm` (flagship, compute-bound) | cuBLAS |
| `cross_entropy` | `F.cross_entropy` |
| `softmax` (long rows) | `torch.softmax` |
| `rmsnorm` | `F.rms_norm` |
| `attention` (causal multi-head attention forward, compute-bound) | `F.scaled_dot_product_attention` |

Each task lives in `kernel_judge/tasks/<name>/`. Its hidden cases are in `task.py`, and the public spec the agents
see is in `public/README.md`.

## Quick start

No CUDA toolkit is needed: kernels are compiled with the NVRTC library that ships with PyTorch.

```powershell
uv venv --python 3.13
uv pip install "torch==2.13.0+cu130" "numpy==2.5.3" "mcp==2.0.0" "pytest==9.1.1" --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
uv pip install --no-deps -e .

.venv\Scripts\python.exe -m pytest tests -m "not gpu"          # judge self-tests, CPU only
.venv\Scripts\kernel-judge.exe serve --host 127.0.0.1 --port 8765  # start the judge daemon
```

Then start Claude Code inside `workspaces/`. It connects to the daemon through `.mcp.json`, and
`.claude/settings.json` keeps agents out of the judge code and data.

## Use it in your own workflow

From Python:

```python
from kernel_judge import Candidate, Judge

if __name__ == "__main__":
    with Judge() as judge:
        verdict = judge.run(Candidate.load("kernel.json"))
    print(verdict.accepted, verdict.speedup, verdict.summary)
```

From a script or CI: `kernel-judge run kernel.json --json` exits with 0 if the kernel is accepted, 1 if it is rejected
and 2 if the settings have a mistake.

## Plug in your own parts

Put a `kernel_judge.toml` where you start the judge, and name your code in it. Nothing in the judge has to change:

```toml
tasks = ["my_tasks/conv.py:TASK"]          # a file and a name in it, or "installed.module:NAME"
source_rules = ["my_rules.py:NoGoto"]      # looks at the source before it is compiled
checks = ["my_checks.py:NoSpills"]         # looks at the compiled kernel on the GPU
verdict_rules = ["my_rules.py:AtLeast2x"]  # decides on the measured speed
listeners = ["my_hooks.py:PostResults"]    # told about every verdict
store = "my_store.py:MyStore"              # replaces a built-in part; also queue, compiler, clock_monitor
```

- The interfaces are in `kernel_judge/interfaces.py`, and `Task` is in `kernel_judge/tasks/base.py`.
- `tests/sample_plugins/` has a small working example of most of them.
- An installed package can add tasks through the entry point group `kernel_judge.tasks`.
- The built-in rules and checks always run. Yours can only add to them.
- Plug-ins are trusted code and run with your permissions. If agents work on your tasks, keep the files with the hidden
  cases out of their reach, as `workspaces/.claude/settings.json` does for the built-in ones.

## Layout

- `kernel_judge/judge.py`: the `Judge` class; `mcp_server.py` and `cli.py` are thin layers on top of it
- `kernel_judge/interfaces.py`, `plugins.py`, `settings.py`: what can be plugged in, and how it is found
- `kernel_judge/preflight/`: source rules and compiling, without the GPU
- `kernel_judge/gpu_process/`: what runs in the fresh GPU process of each job: checks and timing
- `kernel_judge/verdicts/`, `storage/`, `platforms/`: verdict rules, the database, and what depends on Windows
- `kernel_judge/tasks/`, `controls/`: the built-in tasks, and the control kernels the judge is tested with
- `kernel_judge/gpu.py`, `gpus/`: GPU detection and per-card profiles
- `tests/`: the judge's own tests
- `workspaces/`: where agents work (run folders are not committed)
- `data/`: SQLite database and per-job artifacts (not committed)
- `JUDGE_PLAN.md`: the full design and calibration notes

## License

[MIT](LICENSE)
