# Contributing

Thanks for helping. Bug reports, tasks, GPU profiles and fixes are all welcome.

## Report a problem

[Open an issue](https://github.com/omardardir/KernelFactory/issues). The most useful reports are kernels that the judge
gets wrong: a cheat it accepts, or an honest kernel it rejects. Please include:

- the kernel's JSON file and the verdict text
- the output of `kernel-judge gpu`
- whether it happens every time

## Change something

For a larger change, open an issue first, so we can agree on the approach before you spend time on it. A task or check
for your own use needs no change here: copy [the example](examples/residual_gelu/).

1. Fork the repo and install it as in the [README](README.md#install).
2. Read [CLAUDE.md](CLAUDE.md). It explains how the code is organized and which rules keep verdicts trustworthy. It is
   written for people as much as for AI agents.
3. Make the change, with a test. For a new way to cheat, that is a kernel the judge must reject.
4. Run the tests that need no GPU:

   ```powershell
   .venv\Scripts\python.exe -m pytest tests -m "not gpu"
   ```

5. If your change can affect what happens on the GPU, also run the GPU tests. Close other GPU programs first. The full
   run takes about 30 to 60 minutes:

   ```powershell
   .venv\Scripts\python.exe -m pytest tests -m gpu
   ```

6. Open a pull request. Say what changed and why, which GPU tests you ran, and on which card. If you have no NVIDIA GPU,
   say so, and the GPU tests will be run for you before merging.

GitHub runs only the tests that need no GPU, because its machines have none. A green check therefore says nothing about
correctness checks or timing on a real card.

## Add a profile for your GPU

This is one of the most useful contributions, because the judge has only been run on a GeForce MX450. Follow
[PORTING_TO_YOUR_GPU.md](PORTING_TO_YOUR_GPU.md), put the file in `kernel_judge/gpus/`, and include the calibration
report from `data/calibration/` in the pull request.

## License

By contributing, you agree that your work is released under the [MIT license](LICENSE).
