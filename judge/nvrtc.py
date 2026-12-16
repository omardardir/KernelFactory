"""ctypes binding to the NVRTC DLL bundled in torch/lib. Produces a CUBIN for sm_75.

Needs no CUDA toolkit, no CUDA context and no `import torch` (we only locate the wheel),
so it runs in the CPU-only preflight workers.
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
from dataclasses import dataclass, field
from pathlib import Path

from judge import config

_lib = None


def torch_lib_dir() -> Path:
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("torch is not installed in this environment")
    return Path(list(spec.submodule_search_locations)[0]) / "lib"


def _linux_nvrtc() -> Path:
    """Linux wheels keep NVRTC in the CUDA wheels' nvidia/ folder (or torch/lib); its builtins sit next to it."""
    site = torch_lib_dir().parent.parent
    for d in [torch_lib_dir(), *sorted((site / "nvidia").glob("**/lib"))]:
        hits = sorted(p for p in d.glob("libnvrtc.so*") if ".alt." not in p.name)
        if hits:
            return hits[0]
    raise RuntimeError(f"libnvrtc.so not found under {site}")


def _load():
    global _lib
    if _lib is not None:
        return _lib
    if os.name == "nt":
        libdir = torch_lib_dir()
        os.add_dll_directory(str(libdir))       # nvrtc-builtins64_130.dll lives next to it
        lib = ctypes.CDLL(str(libdir / "nvrtc64_130_0.dll"))
    else:
        lib = ctypes.CDLL(str(_linux_nvrtc()))
    P = ctypes.c_void_p
    lib.nvrtcGetErrorString.restype = ctypes.c_char_p
    lib.nvrtcGetErrorString.argtypes = [ctypes.c_int]
    lib.nvrtcCreateProgram.argtypes = [ctypes.POINTER(P), ctypes.c_char_p, ctypes.c_char_p,
                                       ctypes.c_int, P, P]
    lib.nvrtcCompileProgram.argtypes = [P, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.nvrtcGetProgramLogSize.argtypes = [P, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetProgramLog.argtypes = [P, ctypes.c_char_p]
    lib.nvrtcGetCUBINSize.argtypes = [P, ctypes.POINTER(ctypes.c_size_t)]
    lib.nvrtcGetCUBIN.argtypes = [P, ctypes.c_char_p]
    lib.nvrtcAddNameExpression.argtypes = [P, ctypes.c_char_p]
    lib.nvrtcGetLoweredName.argtypes = [P, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
    lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(P)]
    lib.nvrtcVersion.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    _lib = lib
    return lib


def version() -> tuple[int, int]:
    lib = _load()
    a, b = ctypes.c_int(), ctypes.c_int()
    lib.nvrtcVersion(ctypes.byref(a), ctypes.byref(b))
    return a.value, b.value


@dataclass
class CompileResult:
    ok: bool
    cubin: bytes = b""
    log: str = ""
    lowered_names: dict[str, str] = field(default_factory=dict)   # kernel name -> symbol in the CUBIN
    error: str = ""


def compile_cuda(source: str, kernel_names: list[str], options: list[str] | None = None,
                 program_name: str = "candidate.cu") -> CompileResult:
    """Compile `source` to an sm_75 CUBIN. `options` must already be allowlisted (static_rules)."""
    lib = _load()
    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), program_name.encode(), 0, None, None)
    if rc != 0:
        return CompileResult(False, error=f"nvrtcCreateProgram: {lib.nvrtcGetErrorString(rc).decode()}")
    try:
        for n in kernel_names:
            lib.nvrtcAddNameExpression(prog, n.encode())
        opts = [f"--gpu-architecture={config.GPU_ARCH}", "-std=c++17"]
        opts += [o for o in (options or []) if o != "-std=c++17"]
        arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
        rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
        n = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
        buf = ctypes.create_string_buffer(n.value)
        lib.nvrtcGetProgramLog(prog, buf)
        log = buf.value.decode(errors="replace")
        if rc != 0:
            return CompileResult(False, log=log, error=lib.nvrtcGetErrorString(rc).decode())
        lowered = {}
        for name in kernel_names:
            p = ctypes.c_char_p()
            r = lib.nvrtcGetLoweredName(prog, name.encode(), ctypes.byref(p))
            if r != 0 or not p.value:
                return CompileResult(False, log=log, error=f"kernel '{name}' not found after compilation")
            lowered[name] = p.value.decode()
        lib.nvrtcGetCUBINSize(prog, ctypes.byref(n))
        cub = ctypes.create_string_buffer(n.value)
        lib.nvrtcGetCUBIN(prog, cub)
        return CompileResult(True, cubin=cub.raw[: n.value], log=log, lowered_names=lowered)
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))
