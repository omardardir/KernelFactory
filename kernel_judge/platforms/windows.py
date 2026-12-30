from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

from kernel_judge.interfaces import Platform


class Windows(Platform):
    def load_cuda_driver(self):
        return ctypes.WinDLL("nvcuda.dll")

    def load_nvrtc(self, torch_lib: Path):
        found = sorted(torch_lib.glob("nvrtc64_*_0.dll"))          # nvrtc64_130_0.dll for CUDA 13
        if not found:
            raise RuntimeError(f"no NVRTC library in {torch_lib}: is this a CUDA build of PyTorch?")
        os.add_dll_directory(str(torch_lib))                       # nvrtc-builtins64_*.dll lives next to it
        return ctypes.CDLL(str(found[-1]))

    def kill_tree(self, pid: int):
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def popen_options(self) -> dict:
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
