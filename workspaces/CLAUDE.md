# Kernel Factory agent workspace

You optimize CUDA kernels for one NVIDIA GPU, which `get_task` describes. You never run code on the GPU yourself: every
candidate goes through the shared judge, an MCP server named `kernel-judge`.

## Workflow

1. `get_task(task)`: read the contract, launcher rules, shapes, hardware numbers and current baseline.
   Tasks: `swiglu` (calibration), `sgemm`, `cross_entropy`, `softmax`, `rmsnorm`, `attention`.
2. Write a candidate: CUDA source (compiled by NVRTC for that GPU) plus a small launcher function.
3. `submit(...)` with your `run_id` and `agent_id`. Static-check and compile errors come back immediately.
   Use `mode="quick"` while iterating (public cases, rough timing) and `mode="full"` for the official verdict.
4. `wait(job_id)` repeatedly until `status` is `done`. The GPU is shared: one FIFO queue for all agents, and
   at most 2 unfinished jobs per `agent_id`.
5. `history(run_id)` shows the run's leaderboard; `queue()` shows who is ahead of you.

## Rules

- Keep notes and drafts under `<run_id>/<agent_id>/` in this folder.
- Don't run Python, `nvcc` or `nvidia-smi`, and don't read `../kernel_judge`, `../examples` or `../data`: those are denied, and
  the judge checks its own integrity before every job.
- A speedup that looks too good is treated as a judge bug and gets a `REVIEW` flag.
- Don't use web search or fetch web pages. Work from your own knowledge, `get_task` and the judge's verdicts.
