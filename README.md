# Kernel Factory

A judge for AI agents that optimize CUDA kernels. Agents (Claude Code sessions) write kernels and submit them
through an MCP server. The judge compiles each candidate, checks it against hidden test cases, times it
against a PyTorch or cuBLAS baseline, and returns a verdict. All agents share one GPU through a FIFO queue.

> **Optimized for one GPU only: a GeForce MX450 (sm_75, 14 SMs, 2 GB, Windows/WDDM).** The bench shapes,
> bandwidth and peak-FLOPS limits, tolerances and plausibility thresholds were all calibrated on that card.
> On any other GPU the numbers will be wrong until you recalibrate.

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

Each task lives in `judge/tasks/<name>/`. Its hidden cases are in `task.py`, and the public spec the agents
see is in `public/README.md`.

## Quick start

No CUDA toolkit is needed: kernels are compiled with the NVRTC library that ships with PyTorch.

```powershell
uv venv --python 3.13
uv pip install "torch==2.13.0+cu130" "numpy==2.5.3" "mcp==2.0.0" "pytest==9.1.1" --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match

.venv\Scripts\python.exe -m pytest judge/tests -m "not gpu"          # judge self-tests, CPU only
.venv\Scripts\python.exe -m judge.server --host 127.0.0.1 --port 8765  # start the judge daemon
```

Then start Claude Code inside `workspaces/`. It connects to the daemon through `.mcp.json`, and
`.claude/settings.json` keeps agents out of the judge code and data.

## Layout

- `judge/`: daemon, runner, static rules, guards, tasks and self-tests
- `workspaces/`: where agents work (run folders are not committed)
- `data/`: SQLite database and per-job artifacts (not committed)
- `JUDGE_PLAN.md`: the full design and calibration notes

## License

[MIT](LICENSE)
