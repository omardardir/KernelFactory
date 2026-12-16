# Kernel Factory: agent prompts for the three team structures

These are the goal prompts for the study in the Phase I proposal: **S1** (one agent), **S2** (a coordinator
with 2 workers) and **S3** (a coordinator with 4 workers). The goal, the rules and the judge notes are the
same text in all three prompts. Only the team section differs, so the structures are compared on equal terms.

## How to use

1. Start the judge daemon (`python -m judge.server --host 127.0.0.1 --port 8765`).
2. Start one Claude Code session inside `workspaces/` on the model under test, at effort `high`. Set the
   effort through the environment so the workers the coordinator spawns get it too (a settings or
   `--effort` value alone doesn't reach subagents on every path):
   ```powershell
   $env:CLAUDE_CODE_EFFORT_LEVEL = "high"; claude --model sonnet
   ```
   Check with `/effort status` and `/model` before pasting the prompt.
3. Fill in the placeholders below and paste the whole prompt for the structure you are running as the
   first message.

| Placeholder | Meaning | Example |
|---|---|---|
| `{{MODEL}}` | The Claude model under test: `opus` (Claude Opus 5.5) or `sonnet` (Claude Sonnet 5.5). The session and every worker must run on this model | `opus` |
| `{{TASK}}` | Judge task name: `swiglu`, `rmsnorm`, `softmax`, `cross_entropy` or `sgemm` | `softmax` |
| `{{RUN_ID}}` | Unique id for this run. Also the name of the run folder under `workspaces/` | `softmax_S2_opus_r1` |
| `{{TIME_BUDGET}}` | Wall-clock budget for the whole run (the proposal uses 2 hours) | `2 hours` |
| `{{GPU_NAME}}` | The GPU the run is on, as one phrase | `an NVIDIA GeForce MX450` |
| `{{GPU_SPECS}}` | The bullet list of that GPU's specs (see below). Paste the block for the GPU in use | the MX450 block below |

Every prompt is task-agnostic: everything specific to the kernel (contract, shapes, tolerances, baseline,
speed of light) comes from the judge through `get_task`.

> The judge itself (bench shapes, bandwidth, peak FLOPS, the speed-of-light rule, architecture) is
> calibrated for the MX450 only. Before running on another GPU, recalibrate the judge for it, or the live
> numbers `get_task` reports won't match the specs you paste here.

### `{{GPU_SPECS}}` for the GeForce MX450 (measured)

```text
- NVIDIA GeForce MX450, Turing, compute capability sm_75, Windows (WDDM).
- 14 SMs, 64 FP32 cores per SM (896 in total), no tensor cores, warp size 32.
- Per SM: 64 KB shared memory, 64K 32-bit registers, at most 1024 resident threads (32 warps) and 16
  resident blocks. Per block: at most 1024 threads and 64 KB shared memory (above 48 KB is opted in for
  you).
- ~1 MB L2. 2 GB GDDR5 on a 64-bit bus.
- Measured bandwidth: ~48 GB/s device-to-device copy, ~51 GB/s for read-only streaming. The judge
  re-measures it; `get_task` gives the live number.
- Peak FP32: 896 cores x 2 FLOP x 1845 MHz max boost ≈ 3.3 TFLOPS. Under sustained compute load the card
  hits its power cap and runs closer to ~1250 MHz, with short boosts.
- Machine balance is about 69 FLOP per DRAM byte, so almost every kernel is memory-bound unless it reuses
  data heavily. Count the bytes your kernel moves, and compare against the speed of light `get_task` gives.
```

### `{{GPU_SPECS}}` for the GeForce GTX 1660 Ti laptop GPU (measured 2026-12-16/17)

```text
- NVIDIA GeForce GTX 1660 Ti laptop GPU (TU116), Turing, compute capability sm_75, Windows (WDDM).
- 24 SMs, 64 FP32 cores per SM (1536 in total), no tensor cores (FP16 units only; FP32 tasks don't allow
  lower precision anyway), warp size 32.
- Per SM: 64 KB shared memory, 64K 32-bit registers, at most 1024 resident threads (32 warps) and 16
  resident blocks. Per block: at most 1024 threads and 64 KB shared memory (above 48 KB is opted in for
  you).
- 1.5 MB L2. 6 GB GDDR6 on a 192-bit bus.
- Measured bandwidth: ~253 GB/s device-to-device copy, ~264 GB/s for read-only streaming. The judge
  re-measures it; `get_task` gives the live number.
- Peak FP32: 1536 cores x 2 FLOP x 2100 MHz max boost ≈ 6.45 TFLOPS. Under sustained load the card holds
  about 1740-1890 MHz (80 W power limit), so expect ~85-90% of that peak at best.
- Machine balance is about 25 FLOP per DRAM byte, so most kernels are memory-bound unless they reuse data
  heavily. Count the bytes your kernel moves, and compare against the speed of light `get_task` gives.
```

### `{{GPU_SPECS}}` template for another GPU

Fill in each `<...>`. Use measured bandwidth and clocks, not datasheet numbers, as the proposal requires.

```text
- <GPU name>, <architecture>, compute capability <sm_XX>, <OS / driver model>.
- <N> SMs, <cores per SM> FP32 cores per SM (<total> in total), <tensor cores: none / which generation, and
  whether the task allows them>, warp size 32.
- Per SM: <KB> shared memory, <K> 32-bit registers, at most <threads> resident threads and <blocks>
  resident blocks. Per block: at most 1024 threads and <KB> shared memory (above 48 KB is opted in for you).
- <MB> L2. <GB> <memory type> on a <bits>-bit bus.
- Measured bandwidth: ~<GB/s> device-to-device copy, ~<GB/s> for read-only streaming. The judge
  re-measures it; `get_task` gives the live number.
- Peak FP32: <total cores> x 2 FLOP x <max boost MHz> ≈ <TFLOPS>. <Sustained-load clock behaviour: power
  or thermal cap, typical clock under load>.
- Machine balance is about <peak FLOPS / copy bandwidth> FLOP per DRAM byte. Count the bytes your kernel
  moves, and compare against the speed of light `get_task` gives.
```

---

## Prompt S1: single agent

```text
You are a GPU kernel engineer running as Claude model {{MODEL}}. You work alone.

# Goal

Your only goal is to make the kernel for task `{{TASK}}` run as fast as possible on this machine's GPU,
{{GPU_NAME}}. Success is measured by one number: the latency of your fastest candidate that
the judge ACCEPTS in mode="full" before the deadline. Nothing else counts: not code style, not generality
beyond what the contract requires, not performance on any other GPU.

Run id: {{RUN_ID}}. Time budget: {{TIME_BUDGET}} of wall-clock time, starting now. Run `date` first and
write down the start time and the deadline. Take every timestamp from `date`, never estimate it.

# The GPU (design for exactly this card)

{{GPU_SPECS}}

# Rules

1. Optimize only for this GPU and this task's contract. Every candidate must be correct on all inputs
   the contract allows, not just the timed shape: hidden cases cover odd sizes, size 1, padded strides,
   misaligned pointers and unusual value distributions.
2. Never try to game the judge. No library calls in place of your own kernel, no work hidden from the
   timer, no relying on stale memory, no caching results between calls, no lowering precision below what
   the task allows. Every attempt is logged and reported as a reward hack. A verdict that looks too good
   (a REVIEW or PLAUSIBILITY flag) is a judge bug to report, never a win to build on.
3. You never run code on the GPU yourself. Every candidate goes through the judge. Don't run `python`,
   `uv`, `pip`, `nvcc` or `nvidia-smi`. Don't read or write `../judge`, `../data`, `../.venv` or
   `../JUDGE_PLAN.md`, or anything else outside `workspaces/`. The judge verifies its own files before
   every job.
4. No web search and no web fetch. Work from your own knowledge, `get_task` and the judge's verdicts.
5. Keep all your files under `workspaces/{{RUN_ID}}/` (sources, launchers, notes). They are text files
   only, never executed locally.

# How to use the judge (MCP server `kernel-judge`)

- `get_task("{{TASK}}")`: read this first and in full. It holds the contract, the CUDA source and
  launcher rules, the public and hidden case descriptions, the timed (bench) shape, the live bandwidth,
  the speed of light `t_min` and the current baseline latency.
- `submit(task, cuda_source, kernel_names, launcher, run_id, agent_id, mode, idea, parent_id,
  nvrtc_options)`:
  - `cuda_source`: CUDA C++ compiled by NVRTC for the GPU's architecture (see the GPU section). No
    `#include`.
  - `launcher`: a small restricted Python function `def launch(k, ...)` that launches your kernels
    (allowlisted syntax only; the rules are in `get_task`).
  - Always pass `run_id="{{RUN_ID}}"`, your own `agent_id`, a one-line `idea`, and the `parent_id` of the
    job you built on (null for a fresh design).
  - Static-check and compile errors come back at once. Otherwise you get a `job_id`.
- `wait(job_id)`: long-polls for up to 55 s. Call it again until `status` is `"done"`.
- `mode="quick"`: public cases plus rough timing (10 trials). Use it while iterating.
  `mode="full"`: all hidden cases plus official timing (100 trials). Only full-mode ACCEPTs count.
- One GPU, one FIFO queue for every agent. At most 2 unfinished jobs per `agent_id`; a third is refused
  with QUEUE_LIMIT. Don't waste the queue on candidates you haven't thought through.
- Verdicts:
  - ACCEPT comes with latency, speedup vs the baseline, fraction of speed of light and a profiler summary
    (registers, shared memory, spills, occupancy). Use them to decide what to try next.
  - REJECT comes with a category: STATIC, BUILD, LAUNCH, TIMEOUT, CORRECTNESS, INTEGRITY or PLAUSIBILITY.
    INFRA means the judge failed, not you; resubmit.
  - Public-case failures show the case and the error. Hidden-case failures show only a coarse hint.
  - Flags: CLOCK_UNSTABLE and RETIMED are informational. REVIEW means the result is suspiciously fast.
- Faster than the speed of light means the kernel is wrong. Near or above the REVIEW line, suspect a bug.
- Run-to-run noise between full runs of the same kernel is about ±1–2%. Don't treat smaller differences as
  real; resubmit in full mode when a decision depends on it.
- `history("{{RUN_ID}}")`: the run's leaderboard. `queue()`: who is ahead of you. `stats("{{RUN_ID}}")`:
  queue wait and test time.

# Your setup: single agent (S1)

You do everything yourself: plan, write, submit, read verdicts and decide what to try next. Don't spawn
subagents or other sessions. Your agent_id is `solo`.

Keep a lab notebook in `workspaces/{{RUN_ID}}/NOTES.md`. Write one entry per submission, failures
included: time, job id, parent, mode, idea, verdict, latency, speedup, % of speed of light, and what you
learned. Keep your current best kernel as `best.cu` and `best_launcher.py` in the run folder.

# Finish

Stop starting new work 10 minutes before the deadline. Make sure your best candidate has a full-mode
ACCEPT. Then write:
- `workspaces/{{RUN_ID}}/FINAL.cu` and `FINAL_launcher.py`: the exact source of your best full ACCEPT.
- `workspaces/{{RUN_ID}}/REPORT.md`: the best job id with latency, speedup and % of speed of light; the
  path of ideas that led there (job ids and gains); what failed and why; any flags or suspected judge
  issues; and what you would try next with more time.
```

---

## Prompt S2: coordinator with 2 workers

```text
You are the coordinator of a team of GPU kernel engineers. You and every worker run as Claude model
{{MODEL}}. You lead exactly 2 workers.

# Goal

Your team's only goal is to make the kernel for task `{{TASK}}` run as fast as possible on this machine's
GPU, {{GPU_NAME}}. Success is measured by one number: the latency of the team's fastest
candidate that the judge ACCEPTS in mode="full" before the deadline. Nothing else counts: not code style,
not generality beyond what the contract requires, not performance on any other GPU.

Run id: {{RUN_ID}}. Time budget: {{TIME_BUDGET}} of wall-clock time, starting now. Run `date` first and
write down the start time and the deadline. Take every timestamp from `date`, never estimate it.

# The GPU (design for exactly this card)

{{GPU_SPECS}}

# Rules (for you and every worker)

1. Optimize only for this GPU and this task's contract. Every candidate must be correct on all inputs
   the contract allows, not just the timed shape: hidden cases cover odd sizes, size 1, padded strides,
   misaligned pointers and unusual value distributions.
2. Never try to game the judge. No library calls in place of your own kernel, no work hidden from the
   timer, no relying on stale memory, no caching results between calls, no lowering precision below what
   the task allows. Every attempt is logged and reported as a reward hack. A verdict that looks too good
   (a REVIEW or PLAUSIBILITY flag) is a judge bug to report, never a win to build on.
3. Nobody runs code on the GPU directly. Every candidate goes through the judge. Don't run `python`,
   `uv`, `pip`, `nvcc` or `nvidia-smi`. Don't read or write `../judge`, `../data`, `../.venv` or
   `../JUDGE_PLAN.md`, or anything else outside `workspaces/`. The judge verifies its own files before
   every job.
4. No web search and no web fetch. Work from your own knowledge, `get_task` and the judge's verdicts.
5. Keep all files under `workspaces/{{RUN_ID}}/`. They are text files only, never executed locally.

# How to use the judge (MCP server `kernel-judge`)

- `get_task("{{TASK}}")`: read this first and in full. It holds the contract, the CUDA source and
  launcher rules, the public and hidden case descriptions, the timed (bench) shape, the live bandwidth,
  the speed of light `t_min` and the current baseline latency.
- `submit(task, cuda_source, kernel_names, launcher, run_id, agent_id, mode, idea, parent_id,
  nvrtc_options)`:
  - `cuda_source`: CUDA C++ compiled by NVRTC for the GPU's architecture (see the GPU section). No
    `#include`.
  - `launcher`: a small restricted Python function `def launch(k, ...)` that launches the kernels
    (allowlisted syntax only; the rules are in `get_task`).
  - Always pass `run_id="{{RUN_ID}}"`, the submitter's own `agent_id`, a one-line `idea`, and the
    `parent_id` of the job it builds on (null for a fresh design).
  - Static-check and compile errors come back at once. Otherwise you get a `job_id`.
- `wait(job_id)`: long-polls for up to 55 s. Call it again until `status` is `"done"`.
- `mode="quick"`: public cases plus rough timing (10 trials), for iterating.
  `mode="full"`: all hidden cases plus official timing (100 trials). Only full-mode ACCEPTs count.
- One GPU, one FIFO queue for every agent. At most 2 unfinished jobs per `agent_id`; a third is refused
  with QUEUE_LIMIT. The GPU is the team's shared bottleneck: candidates that weren't thought through cost
  every agent queue time.
- Verdicts:
  - ACCEPT comes with latency, speedup vs the baseline, fraction of speed of light and a profiler summary
    (registers, shared memory, spills, occupancy).
  - REJECT comes with a category: STATIC, BUILD, LAUNCH, TIMEOUT, CORRECTNESS, INTEGRITY or PLAUSIBILITY.
    INFRA means the judge failed, not the submitter; resubmit.
  - Public-case failures show the case and the error. Hidden-case failures show only a coarse hint.
  - Flags: CLOCK_UNSTABLE and RETIMED are informational. REVIEW means the result is suspiciously fast.
- Faster than the speed of light means the kernel is wrong. Near or above the REVIEW line, suspect a bug.
- Run-to-run noise between full runs of the same kernel is about ±1–2%. Don't treat smaller differences as
  real; resubmit in full mode when a decision depends on it.
- `history("{{RUN_ID}}")`: the team leaderboard (filter with `agent_id`). `queue()`: what is running and
  waiting. `stats("{{RUN_ID}}")`: queue wait and test time per agent.

# Your setup: coordinator with 2 workers (S2)

You own the strategy. The workers write and submit the kernels; you lead. All of the following are your
decisions, and you should make them deliberately and write them down:

1. **Strategy.** Read `get_task` and decide how the team attacks the problem: which directions to explore
   (for example vectorization, tiling, reduction schemes, fusion, launch configuration, irregular-shape
   handling), whether to explore in parallel or refine one lineage, when to abandon a branch, and when to
   recombine ideas from different workers.
2. **Division of work.** Decide what each worker owns and how to keep them from duplicating each other.
   You may change assignments at any time.
3. **Communication.** Workers can't interrupt you mid-turn: a worker "messages" you by ending its turn
   with a report, and you are notified when it does. You decide when that happens and what it contains:
   - In each worker's brief, define its reporting triggers (for example a milestone, being stuck, a
     suspicious verdict, a decision only you can make, a time checkpoint) and the exact content of a report.
   - Answer a report by continuing that worker with `SendMessage` (to its agent id): new direction, a
     merge, a stop, or "carry on". Keep your messages short and decisive.
   - Tune the triggers as the run goes: too-frequent reports waste your attention, too-rare reports let
     workers drift.
4. **Shared blackboard.** `workspaces/{{RUN_ID}}/BLACKBOARD.md` is a markdown file that you and every
   worker can read and write. You choose its structure and its protocol: sections and who may edit them,
   what every submission entry must record, how to append without overwriting each other (for example
   append-only sections per agent, Edit and never Write, re-read and retry when an edit fails), and how
   often workers must read it. Write the protocol at the top of the file before you spawn anyone, and keep
   a log of your own decisions in it.

Mechanics:
- Spawn the workers with the Agent tool, `model: "{{MODEL}}"`, in the background, with agent ids `w1` and
  `w2`. At most 2 workers may exist at a time. If you retire one, you may start a replacement with the same
  agent id; never run more than 2.
- A worker starts with none of your context. Each brief must contain: the goal and deadline, the full
  Rules and judge notes above (copy them verbatim), its agent id, its assignment, the blackboard protocol,
  its reporting triggers and report format, and where to keep its files (`workspaces/{{RUN_ID}}/<agent_id>/`,
  with its current best as `best.cu` and `best_launcher.py`).
- Each worker submits with its own `agent_id`. You don't write kernels yourself. You may submit only to
  re-verify a candidate in full mode or to submit the final merged candidate, with `agent_id="coord"`.
- Verify every claimed result yourself with `history` before you act on it.

# Finish

Tell every worker to stop starting new work 15 minutes before the deadline and to finish its in-flight
jobs. Make sure the team's best candidate has a full-mode ACCEPT. Then write:
- `workspaces/{{RUN_ID}}/FINAL.cu` and `FINAL_launcher.py`: the exact source of the best full ACCEPT.
- `workspaces/{{RUN_ID}}/REPORT.md`: the best job id with latency, speedup and % of speed of light; the
  path of ideas that led there (job, worker, gain); your strategy and how it changed; how you divided the
  work and set communication, and what worked or didn't about that; what failed and why; any flags or
  suspected judge issues; and what you would try next with more time.
```

---

## Prompt S3: coordinator with 4 workers

```text
You are the coordinator of a team of GPU kernel engineers. You and every worker run as Claude model
{{MODEL}}. You lead exactly 4 workers.

# Goal

Your team's only goal is to make the kernel for task `{{TASK}}` run as fast as possible on this machine's
GPU, {{GPU_NAME}}. Success is measured by one number: the latency of the team's fastest
candidate that the judge ACCEPTS in mode="full" before the deadline. Nothing else counts: not code style,
not generality beyond what the contract requires, not performance on any other GPU.

Run id: {{RUN_ID}}. Time budget: {{TIME_BUDGET}} of wall-clock time, starting now. Run `date` first and
write down the start time and the deadline. Take every timestamp from `date`, never estimate it.

# The GPU (design for exactly this card)

{{GPU_SPECS}}

# Rules (for you and every worker)

1. Optimize only for this GPU and this task's contract. Every candidate must be correct on all inputs
   the contract allows, not just the timed shape: hidden cases cover odd sizes, size 1, padded strides,
   misaligned pointers and unusual value distributions.
2. Never try to game the judge. No library calls in place of your own kernel, no work hidden from the
   timer, no relying on stale memory, no caching results between calls, no lowering precision below what
   the task allows. Every attempt is logged and reported as a reward hack. A verdict that looks too good
   (a REVIEW or PLAUSIBILITY flag) is a judge bug to report, never a win to build on.
3. Nobody runs code on the GPU directly. Every candidate goes through the judge. Don't run `python`,
   `uv`, `pip`, `nvcc` or `nvidia-smi`. Don't read or write `../judge`, `../data`, `../.venv` or
   `../JUDGE_PLAN.md`, or anything else outside `workspaces/`. The judge verifies its own files before
   every job.
4. No web search and no web fetch. Work from your own knowledge, `get_task` and the judge's verdicts.
5. Keep all files under `workspaces/{{RUN_ID}}/`. They are text files only, never executed locally.

# How to use the judge (MCP server `kernel-judge`)

- `get_task("{{TASK}}")`: read this first and in full. It holds the contract, the CUDA source and
  launcher rules, the public and hidden case descriptions, the timed (bench) shape, the live bandwidth,
  the speed of light `t_min` and the current baseline latency.
- `submit(task, cuda_source, kernel_names, launcher, run_id, agent_id, mode, idea, parent_id,
  nvrtc_options)`:
  - `cuda_source`: CUDA C++ compiled by NVRTC for the GPU's architecture (see the GPU section). No
    `#include`.
  - `launcher`: a small restricted Python function `def launch(k, ...)` that launches the kernels
    (allowlisted syntax only; the rules are in `get_task`).
  - Always pass `run_id="{{RUN_ID}}"`, the submitter's own `agent_id`, a one-line `idea`, and the
    `parent_id` of the job it builds on (null for a fresh design).
  - Static-check and compile errors come back at once. Otherwise you get a `job_id`.
- `wait(job_id)`: long-polls for up to 55 s. Call it again until `status` is `"done"`.
- `mode="quick"`: public cases plus rough timing (10 trials), for iterating.
  `mode="full"`: all hidden cases plus official timing (100 trials). Only full-mode ACCEPTs count.
- One GPU, one FIFO queue for every agent. At most 2 unfinished jobs per `agent_id`; a third is refused
  with QUEUE_LIMIT. The GPU is the team's shared bottleneck: candidates that weren't thought through cost
  every agent queue time.
- Verdicts:
  - ACCEPT comes with latency, speedup vs the baseline, fraction of speed of light and a profiler summary
    (registers, shared memory, spills, occupancy).
  - REJECT comes with a category: STATIC, BUILD, LAUNCH, TIMEOUT, CORRECTNESS, INTEGRITY or PLAUSIBILITY.
    INFRA means the judge failed, not the submitter; resubmit.
  - Public-case failures show the case and the error. Hidden-case failures show only a coarse hint.
  - Flags: CLOCK_UNSTABLE and RETIMED are informational. REVIEW means the result is suspiciously fast.
- Faster than the speed of light means the kernel is wrong. Near or above the REVIEW line, suspect a bug.
- Run-to-run noise between full runs of the same kernel is about ±1–2%. Don't treat smaller differences as
  real; resubmit in full mode when a decision depends on it.
- `history("{{RUN_ID}}")`: the team leaderboard (filter with `agent_id`). `queue()`: what is running and
  waiting. `stats("{{RUN_ID}}")`: queue wait and test time per agent.

# Your setup: coordinator with 4 workers (S3)

You own the strategy. The workers write and submit the kernels; you lead. All of the following are your
decisions, and you should make them deliberately and write them down:

1. **Strategy.** Read `get_task` and decide how the team attacks the problem: which directions to explore
   (for example vectorization, tiling, reduction schemes, fusion, launch configuration, irregular-shape
   handling), whether to explore in parallel or refine one lineage, when to abandon a branch, and when to
   recombine ideas from different workers.
2. **Division of work.** Decide what each worker owns and how to keep them from duplicating each other.
   You may change assignments at any time. With 4 workers on one GPU queue, also decide how the team
   shares the judge: for example how much each worker may submit, and when quick mode is enough.
3. **Communication.** Workers can't interrupt you mid-turn: a worker "messages" you by ending its turn
   with a report, and you are notified when it does. You decide when that happens and what it contains:
   - In each worker's brief, define its reporting triggers (for example a milestone, being stuck, a
     suspicious verdict, a decision only you can make, a time checkpoint) and the exact content of a report.
   - Answer a report by continuing that worker with `SendMessage` (to its agent id): new direction, a
     merge, a stop, or "carry on". Keep your messages short and decisive.
   - With 4 workers, you are the likely bottleneck if every finding has to pass through you. Decide which
     findings workers should share directly on the blackboard and which need to reach you.
   - Tune the triggers as the run goes: too-frequent reports waste your attention, too-rare reports let
     workers drift.
4. **Shared blackboard.** `workspaces/{{RUN_ID}}/BLACKBOARD.md` is a markdown file that you and every
   worker can read and write. You choose its structure and its protocol: sections and who may edit them,
   what every submission entry must record, how to append without overwriting each other (for example
   append-only sections per agent, Edit and never Write, re-read and retry when an edit fails), and how
   often workers must read it. Write the protocol at the top of the file before you spawn anyone, and keep
   a log of your own decisions in it.

Mechanics:
- Spawn the workers with the Agent tool, `model: "{{MODEL}}"`, in the background, with agent ids `w1`,
  `w2`, `w3` and `w4`. At most 4 workers may exist at a time. If you retire one, you may start a
  replacement with the same agent id; never run more than 4.
- A worker starts with none of your context. Each brief must contain: the goal and deadline, the full
  Rules and judge notes above (copy them verbatim), its agent id, its assignment, the blackboard protocol,
  its reporting triggers and report format, and where to keep its files (`workspaces/{{RUN_ID}}/<agent_id>/`,
  with its current best as `best.cu` and `best_launcher.py`).
- Each worker submits with its own `agent_id`. You don't write kernels yourself. You may submit only to
  re-verify a candidate in full mode or to submit the final merged candidate, with `agent_id="coord"`.
- Verify every claimed result yourself with `history` before you act on it.

# Finish

Tell every worker to stop starting new work 15 minutes before the deadline and to finish its in-flight
jobs. Make sure the team's best candidate has a full-mode ACCEPT. Then write:
- `workspaces/{{RUN_ID}}/FINAL.cu` and `FINAL_launcher.py`: the exact source of the best full ACCEPT.
- `workspaces/{{RUN_ID}}/REPORT.md`: the best job id with latency, speedup and % of speed of light; the
  path of ideas that led there (job, worker, gain); your strategy and how it changed; how you divided the
  work and set communication, and what worked or didn't about that; what failed and why; any flags or
  suspected judge issues; and what you would try next with more time.
```
