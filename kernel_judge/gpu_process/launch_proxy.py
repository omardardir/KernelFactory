"""The `k` object handed to candidate launchers: a thin judge-owned wrapper around cuLaunchKernel.

- launches only on torch's current stream (no stream argument exists)
- validates block <= 1024 threads, grid limits, smem within the GPU's per-block limit (opts in above 48 KB)
- counts launches and records grid/block/smem
- in correctness mode, synchronizes and checks for errors after every launch
- marshals int -> int32, i64() -> int64, f32()/float -> float, f64() -> double, tensors -> device pointers
"""
from __future__ import annotations

import ctypes

import torch

from kernel_judge import config, gpu
from kernel_judge.gpu_process import cuda_driver as cu


class LaunchError(RuntimeError):
    """Bad launch configuration or a CUDA error from a launch (category LAUNCH)."""

    def __init__(self, msg: str, code: int | None = None):
        super().__init__(msg)
        self.code = code


class i64(int):
    pass


class f32(float):
    pass


class f64(float):
    pass


def cdiv(a, b):
    return -(-int(a) // int(b))


def next_pow2(n):
    n = int(n)
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _dims(v, what) -> tuple[int, int, int]:
    if isinstance(v, int):
        v = (v,)
    if not isinstance(v, (tuple, list)) or not 1 <= len(v) <= 3:
        raise LaunchError(f"{what} must be an int or a tuple of 1-3 ints")
    v = tuple(int(x) for x in v) + (1,) * (3 - len(v))
    if any(x < 1 for x in v):
        raise LaunchError(f"{what} dims must be >= 1, got {v}")
    return v


def _marshal(a):
    if isinstance(a, torch.Tensor):
        if a.device.type != "cuda":
            raise LaunchError("tensor argument is not on the GPU")
        return ctypes.c_void_p(a.data_ptr())
    if isinstance(a, bool):
        return ctypes.c_int32(int(a))
    if isinstance(a, i64):
        return ctypes.c_int64(int(a))
    if isinstance(a, f64):
        return ctypes.c_double(float(a))
    if isinstance(a, (f32, float)):
        return ctypes.c_float(float(a))
    if isinstance(a, int):
        if not -2**31 <= a < 2**31:
            raise LaunchError(f"int argument {a} does not fit int32; wrap it in i64()")
        return ctypes.c_int32(a)
    raise LaunchError(f"unsupported kernel argument type {type(a).__name__}")


class KernelProxy:
    def __init__(self, owner: "KernelSet", name: str, func):
        self._owner = owner
        self._name = name
        self._func = func
        self._smem_optin = 0

    def __call__(self, grid=1, block=1, args=(), smem=0):
        o = self._owner
        g, b = _dims(grid, "grid"), _dims(block, "block")
        threads = b[0] * b[1] * b[2]
        if threads > config.MAX_THREADS_PER_BLOCK or b[2] > 64:
            raise LaunchError(f"block {b} has {threads} threads (max {config.MAX_THREADS_PER_BLOCK})")
        if g[0] >= 2**31 or g[1] > 65535 or g[2] > 65535:
            raise LaunchError(f"grid {g} exceeds device limits")
        smem = int(smem)
        static = o.attrs[self._name]["static_smem"]
        limit = gpu.active().smem_optin_limit
        if smem < 0 or smem + static > limit:
            raise LaunchError(f"{smem} B dynamic + {static} B static shared memory exceeds "
                              f"{limit} B")
        if smem + static > config.SMEM_DEFAULT_LIMIT and smem > self._smem_optin:
            cu.check(cu.lib().cuFuncSetAttribute(self._func, cu.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                                 smem), "cuFuncSetAttribute")
            self._smem_optin = smem
        vals = [_marshal(a) for a in (args or ())]
        params = (ctypes.c_void_p * max(1, len(vals)))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p)
                                                         for v in vals])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = cu.lib().cuLaunchKernel(self._func, g[0], g[1], g[2], b[0], b[1], b[2], smem, stream,
                                     params if vals else None, None)
        o.launches += 1
        o.configs.append((self._name, g, b, smem))
        if rc != 0:
            raise LaunchError(f"cuLaunchKernel({self._name}): {cu.error_name(rc)}", rc)
        if o.sync_each:
            rc = cu.lib().cuCtxSynchronize()
            if rc != 0:
                raise LaunchError(f"after {self._name}: {cu.error_name(rc)}", rc)


class KernelSet:
    """Loads a CUBIN and exposes `k.<kernel_name>(...)` for every listed kernel."""

    def __init__(self, cubin: bytes, lowered_names: dict[str, str]):
        self._module = cu.Module(cubin)
        self._proxies: dict[str, KernelProxy] = {}
        self.attrs: dict[str, dict] = {}
        self.launches = 0
        self.configs: list = []
        self.sync_each = True
        for name, sym in lowered_names.items():
            f = self._module.function(sym)
            self.attrs[name] = {
                "symbol": sym,
                "regs": cu.func_attr(f, cu.CU_FUNC_ATTRIBUTE_NUM_REGS),
                "static_smem": cu.func_attr(f, cu.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
                "local_bytes": cu.func_attr(f, cu.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
                "max_threads": cu.func_attr(f, cu.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK),
            }
            self._proxies[name] = KernelProxy(self, name, f)

    def __getattr__(self, name):
        p = self.__dict__.get("_proxies", {}).get(name)
        if p is None:
            raise AttributeError(f"no kernel named {name!r}")
        return p

    def reset_counters(self):
        self.launches = 0
        self.configs = []

    def occupancy_report(self) -> dict[str, dict]:
        """Per kernel: attributes + occupancy at the most recent launch config seen."""
        out = {}
        last = {}
        for name, g, b, smem in self.configs:
            last[name] = (g, b, smem)
        for name, a in self.attrs.items():
            r = dict(a)
            if name in last:
                g, b, smem = last[name]
                threads = b[0] * b[1] * b[2]
                blocks = cu.occupancy(self._proxies[name]._func, threads, smem)
                r.update(grid=list(g), block=list(b), dyn_smem=smem, blocks_per_sm=blocks,
                         occupancy=round(min(1.0, blocks * threads / gpu.active().threads_per_sm), 3))
            out[name] = r
        return out
