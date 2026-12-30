# Working on Kernel Factory

This file is for people and AI agents who change the judge itself. To use the judge, read `README.md`. Agents that write
kernels in `workspaces/` follow `workspaces/CLAUDE.md` instead.

The judge compiles, checks and times CUDA kernels on one GPU and must not be fooled. An accepted cheat and a rejected
honest kernel are both serious bugs.

## Commands

Run these from the repo root. `README.md` has the installation.

```powershell
.venv\Scripts\python.exe -m pytest tests -m "not gpu"           # about a minute, no GPU jobs
.venv\Scripts\python.exe -m pytest tests -m gpu -k SMG1          # GPU tests by name of a control kernel
.venv\Scripts\python.exe -m pytest tests                         # everything; about 30 to 60 minutes
.venv\Scripts\kernel-judge.exe run kernel.json                   # judge one kernel
.venv\Scripts\kernel-judge.exe selftest --task softmax           # can this task's cases catch wrong answers?
```

- Run one GPU job or GPU test run at a time, and stop a running `kernel-judge serve` first. Parallel runs spoil each
  other's timings.
- Tests write to a temporary folder, never to `data/`. For manual runs, set `KF_DATA_DIR` to do the same.
- `KF_RUN_TDR=1` adds a test that hangs the GPU until Windows resets the driver. The screen goes blank for a moment.

## How a job flows

`judge.py` (`Judge`) runs everything. `cli.py`, `run_local.py` and `mcp_server.py` are thin layers on top of it.

1. `preflight/`: rules for the source and the launcher, then the NVRTC compile. No GPU.
2. `jobs.py`: makes sure there is a recent baseline, then starts a fresh GPU process for the kernel.
3. `gpu_process/runner.py`: correctness, integrity checks and timing, in that process.
4. `verdicts/`: compares the times with the baseline and the hardware's limits, and writes the summary.
5. `storage/sqlite.py`: saves the job.

Other places:

- `interfaces.py`, `plugins.py`, `settings.py`: what can be plugged in, and how it is found
- `tasks/base.py`: the `Task` interface; `tasks/<name>/task.py` holds the hidden cases, `public/README.md` the public spec
- `gpu.py`, `gpus/*.toml`: detected GPU facts and calibrated profiles
- `platforms/`: everything that depends on the operating system
- `controls/`: known good and bad ("evil") kernels that the tests judge
- `config.py`: fixed limits and the timing protocol

Section numbers in comments, such as `(§5)`, refer to `JUDGE_PLAN.md`. It is the original plan: where it differs from the
code, the code is right.

## Rules that keep verdicts trustworthy

- The main judge process never creates a CUDA context. All GPU work happens in the per-job process.
- Plug-ins can add reasons to reject, never remove or skip a built-in one.
- Text for kernel authors (`public_detail`, summaries, hints, public READMEs) must not reveal hidden cases, seeds or
  shapes. Put the full reason in `detail`.
- Don't loosen a tolerance, limit or timing setting to make one kernel pass. Find out why it fails first.
- No numbers from one GPU in code. They belong in a profile in `gpus/`, and the judge must work without a profile.
- Nothing that depends on the operating system outside `platforms/`.
- Settings and plug-ins travel to other processes as text references (`"file.py:NAME"`), so don't pass live objects.
- The judge hashes its own files at startup and refuses jobs once they change. Restart it after an edit.

## Common changes

- **A task, check or rule for your own use:** you don't need to change the judge. Copy `examples/residual_gelu/`.
- **A new built-in task:** add `tasks/<name>/task.py` and `public/README.md`, list it in `BUILT_IN` in `tasks/base.py`, and
  add good and evil kernels to `controls/` and `controls/suites.py`.
- **A new way to cheat:** add the kernel as an evil control, see the test fail, then fix the judge.
- **A new pluggable part:** the interface goes in `interfaces.py`, the setting in `settings.py`, the loader in
  `plugins.py`, the public name in `__init__.py`, and an example in `tests/sample_plugins/`.
- **Another operating system:** implement `Platform` and list it in `platforms/__init__.py`.

## Style and Git

- GitHub runs only the CPU tests (`.github/workflows/tests.yml`). GPU tests are run by hand.
- Python 3.13, type hints, lines up to about 120 characters. Prefer a small function to a new abstraction. Comments say
  why, not what.
- Before a commit, run the CPU tests. Also run the GPU tests your change can affect, and all of them after a change to
  `gpu_process/`, `preflight/`, `verdicts/` or `config.py`.
- When behavior changes, update `README.md` and the affected task READMEs in the same commit.
- Don't commit `data/`, run folders in `workspaces/`, or local paths.
