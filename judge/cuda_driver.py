"""Minimal ctypes binding to the CUDA driver API (nvcuda.dll, or libcuda.so.1 on Linux/WSL). Used only inside runner processes,
after torch has created the primary context on this thread."""
from __future__ import annotations

import ctypes
import os

_cu = None

CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
CU_FUNC_ATTRIBUTE_NUM_REGS = 4
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8

# errors that leave the context unusable / mean the watchdog fired
CUDA_ERROR_LAUNCH_TIMEOUT = 702
STICKY = {700, 701, 702, 714, 715, 716, 717, 718, 719}


class CudaError(RuntimeError):
    def __init__(self, code: int, where: str):
        self.code = code
        self.name = error_name(code)
        super().__init__(f"{where}: {self.name} ({code})")


def lib():
    global _cu
    if _cu is None:
        _cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        P = ctypes.c_void_p
        _cu.cuGetErrorName.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        _cu.cuCtxGetCurrent.argtypes = [ctypes.POINTER(P)]
        _cu.cuCtxSynchronize.argtypes = []
        _cu.cuModuleLoadData.argtypes = [ctypes.POINTER(P), ctypes.c_char_p]
        _cu.cuModuleUnload.argtypes = [P]
        _cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(P), P, ctypes.c_char_p]
        _cu.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, P]
        _cu.cuFuncSetAttribute.argtypes = [P, ctypes.c_int, ctypes.c_int]
        _cu.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
            ctypes.POINTER(ctypes.c_int), P, ctypes.c_int, ctypes.c_size_t]
        _cu.cuLaunchKernel.argtypes = [P, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                       ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                       ctypes.c_uint, P, ctypes.POINTER(P), ctypes.POINTER(P)]
    return _cu


def error_name(code: int) -> str:
    p = ctypes.c_char_p()
    if lib().cuGetErrorName(code, ctypes.byref(p)) == 0 and p.value:
        return p.value.decode()
    return f"CUDA_ERROR_{code}"


def check(rc: int, where: str):
    if rc != 0:
        raise CudaError(rc, where)


def ctx_synchronize():
    check(lib().cuCtxSynchronize(), "cuCtxSynchronize")


def require_context():
    ctx = ctypes.c_void_p()
    check(lib().cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
    if not ctx.value:
        raise RuntimeError("no current CUDA context (create one with torch first)")
    return ctx


class Module:
    def __init__(self, cubin: bytes):
        require_context()
        self._img = ctypes.create_string_buffer(cubin, len(cubin))   # keep alive
        self.handle = ctypes.c_void_p()
        check(lib().cuModuleLoadData(ctypes.byref(self.handle), self._img), "cuModuleLoadData")

    def function(self, symbol: str) -> ctypes.c_void_p:
        f = ctypes.c_void_p()
        check(lib().cuModuleGetFunction(ctypes.byref(f), self.handle, symbol.encode()),
              f"cuModuleGetFunction({symbol})")
        return f


def func_attr(f, attr: int) -> int:
    v = ctypes.c_int()
    check(lib().cuFuncGetAttribute(ctypes.byref(v), attr, f), "cuFuncGetAttribute")
    return v.value


def occupancy(f, block_threads: int, dyn_smem: int) -> int:
    v = ctypes.c_int()
    check(lib().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(v), f, block_threads, dyn_smem),
          "cuOccupancyMaxActiveBlocksPerMultiprocessor")
    return v.value
