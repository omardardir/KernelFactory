"""How fast this GPU's memory really is: the speed limit for memory-bound tasks."""
from __future__ import annotations

import time

import torch

from kernel_judge import config, gpu, plugins
from kernel_judge.gpu_process.buffers import gpu_sync
from kernel_judge.gpu_process.clocks import assess
from kernel_judge.gpu_process.launch_proxy import KernelSet, i64
from kernel_judge.stats import summarize


STREAM_COPY_SRC = r'''
extern "C" __global__ void stream_copy(const float4* __restrict__ s, float4* __restrict__ d, long long n4) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x)
    __stcs(d + i, __ldcs(s + i));
}
// 2 reads : 1 write (the SwiGLU traffic shape): c = a + b
// Read-only: streaming reduction (one atomicAdd per warp into a tiny per-block array)
extern "C" __global__ void read_sum(const float4* __restrict__ s, float* __restrict__ part, long long n4) {
  float acc = 0.f;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) {
    float4 v = __ldcs(s + i);
    acc += (v.x + v.y) + (v.z + v.w);
  }
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(part + blockIdx.x, acc);
}
extern "C" __global__ void add2(const float4* __restrict__ a, const float4* __restrict__ b, float4* __restrict__ c,
                                long long n4) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n4; i += (long long)gridDim.x * blockDim.x) {
    float4 x = __ldcs(a + i), y = __ldcs(b + i);
    __stcs(c + i, make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w));
  }
}
'''


def bandwidth_probe(trials: int = 50) -> dict:
    """Achievable DRAM bandwidth, counting read + write bytes, from three probes:
    - torch copy_ (1 read : 1 write), 256 MB
    - float4 streaming copy kernel (1:1), best of a few grid sizes
    - float4 streaming c = a + b kernel (2 reads : 1 write, SwiGLU's traffic shape), 3 x 128 MB
    The speed limit uses the fastest. Read-heavy traffic beats a 1:1 copy on this GDDR5 bus (fewer read/write
    turnarounds), so a copy-only ceiling lets a read-heavy kernel appear to exceed 100%."""
    from kernel_judge.preflight import nvrtc
    n = 64 * 1024 * 1024
    nbytes = 2 * n * 4
    src = torch.randn(n, device="cuda")
    dst = torch.empty_like(src)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def time_it(fn):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(trials):
            s.record()
            fn()
            e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e))
        return summarize(ts)

    torch_ms = time_it(lambda: dst.copy_(src))
    out = {"torch_copy_gbs": nbytes / (torch_ms["median"] * 1e-3) / 1e9, "torch_copy_ms": torch_ms}
    r = nvrtc.compile_cuda(STREAM_COPY_SRC, ["stream_copy", "add2", "read_sum"])
    if r.ok:
        k = KernelSet(r.cubin, r.lowered_names)
        k.sync_each = False
        best = None
        for mult in (4, 8, 16, 32):
            grid = gpu.active().num_sms * mult
            ms = time_it(lambda: k.stream_copy(grid=(grid,), block=(256,), args=[src, dst, i64(n // 4)]))
            if best is None or ms["median"] < best[1]["median"]:
                best = (grid, ms)
        gpu_sync("bandwidth probe")
        if not torch.equal(src, dst):
            raise RuntimeError("streaming copy probe produced a wrong copy")
        out.update(stream_copy_gbs=nbytes / (best[1]["median"] * 1e-3) / 1e9, stream_copy_ms=best[1],
                   stream_copy_grid=best[0])
        # 2:1 probe: reuse src's two halves as a, b and dst's first half as c (3 x 128 MB)
        h = n // 2
        a_, b_, c_ = src[:h], src[h:], dst[:h]
        best = None
        for mult in (4, 8, 16, 32):
            grid = gpu.active().num_sms * mult
            ms = time_it(lambda: k.add2(grid=(grid,), block=(256,), args=[a_, b_, c_, i64(h // 4)]))
            if best is None or ms["median"] < best[1]["median"]:
                best = (grid, ms)
        gpu_sync("bandwidth probe add2")
        if not torch.equal(c_, a_ + b_):
            raise RuntimeError("add2 probe produced a wrong result")
        out.update(add2_gbs=3 * h * 4 / (best[1]["median"] * 1e-3) / 1e9, add2_ms=best[1], add2_grid=best[0])
        # read-only probe (speed limit for read-dominated tasks, Task.traffic == "read"), all 256 MB of src
        part = torch.zeros(gpu.active().num_sms * 32, device="cuda")     # one entry per block of the largest grid
        best = None
        for mult in (4, 8, 16, 32):
            grid = gpu.active().num_sms * mult
            ms = time_it(lambda: k.read_sum(grid=(grid,), block=(256,), args=[src, part, i64(n // 4)]))
            if best is None or ms["median"] < best[1]["median"]:
                best = (grid, ms)
        gpu_sync("bandwidth probe read_sum")
        out.update(read_gbs=n * 4 / (best[1]["median"] * 1e-3) / 1e9, read_ms=best[1], read_grid=best[0])
    else:
        out["stream_copy_error"] = r.error
    probes = {"torch_copy": out["torch_copy_gbs"], "stream_copy": out.get("stream_copy_gbs", 0.0),
              "add2": out.get("add2_gbs", 0.0)}
    out["source"] = max(probes, key=probes.get)
    out["gbs"] = probes[out["source"]]
    del src, dst
    torch.cuda.empty_cache()
    return out


def steady_bandwidth_probe() -> dict:
    """bandwidth_probe plus the memory clock it ran at, probed again if that clock changed on the way."""
    for _ in range(2):
        with plugins.clock_monitor() as cl:
            t0 = time.time()
            bw = bandwidth_probe()
            t1 = time.time()
        # nvidia-smi still reports idle clocks while the first probe ramps the card up
        bw["clock"] = assess(cl.window(t0 + config.WARMUP_MIN_S, t1))
        if not bw["clock"]["mem_changed"]:
            break
    return bw
