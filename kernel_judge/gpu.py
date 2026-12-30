"""The one GPU the judge runs on: what the driver reports, plus an optional calibrated profile.

    kernel-judge gpu                      show the detected GPU and the profile in use
    kernel-judge gpu --write my_gpu.toml  write a starter profile for it

Works on any CUDA GPU PyTorch supports. Hardware facts (architecture, SMs, shared memory, ...) are detected. Values
that somebody has to measure (real bandwidth, highest clock, REVIEW caps, bench shapes) come from a profile:

  - kernel_judge/gpus/*.toml is picked automatically when its `match` list holds the GPU's name
  - KF_GPU_PROFILE=<built-in name or path to a .toml>, or gpu_profile in kernel_judge.toml, picks one explicitly

Without a profile the limits are the card's paper maximums. Those are never too low, so honest kernels are not
rejected, but the plausibility rules are looser and every verdict carries the flag UNCALIBRATED_GPU.

One GPU only: the first one CUDA shows (choose another with CUDA_VISIBLE_DEVICES). Runners are pinned to it.
"""
from __future__ import annotations

import argparse
import subprocess
import tomllib
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from kernel_judge import platforms, settings

PROFILE_DIR = Path(__file__).resolve().parent / "gpus"
MIB = 1024 * 1024
MIN_FLUSH_BYTES = 32 * MIB
# FP32 cores per SM, by architecture. Newer ones have 128, which is also the safe guess for one not released yet:
# too many cores only makes the speed-of-light rule more lenient.
_CORES_PER_SM = {"sm_75": 64, "sm_80": 64}
_CORES_PER_SM_DEFAULT = 128


@dataclass(frozen=True)
class TaskSettings:
    """What a profile may set for one task."""
    bench_shapes: tuple[tuple[int, ...], ...] | None = None    # None = the task's own
    max_plausible_speedup: float | None = None                 # REVIEW cap; None = no cap
    notes: dict[str, str] = field(default_factory=dict)        # text for {{note:...}} in the public README

    @classmethod
    def from_dict(cls, d: dict) -> TaskSettings:
        shapes = d.get("bench_shapes")
        return cls(**{**d, "bench_shapes": tuple(tuple(s) for s in shapes) if shapes else None})


@dataclass(frozen=True)
class Gpu:
    name: str
    arch: str                          # NVRTC target, e.g. "sm_75"
    num_sms: int
    cores: int                         # FP32 cores, whole GPU
    max_sm_clock_mhz: float            # highest clock the card can reach: never set it too low
    smem_optin_limit: int              # bytes of shared memory per block
    threads_per_sm: int
    memory_bytes: int
    l2_flush_bytes: int                # written before every timed call; must be well above the L2 size
    copy_bw_gbs: float                 # speed limits until the first bandwidth probe lands
    read_bw_gbs: float
    uuid: str = ""                     # "" = no device behind this (a profile used on its own)
    profile: str | None = None
    summary: str = ""
    tasks: dict[str, TaskSettings] = field(default_factory=dict)
    control_speedups: dict[str, tuple[float, float]] = field(default_factory=dict)   # judge self-tests only

    @property
    def calibrated(self) -> bool:
        return self.profile is not None

    def peak_flops(self, clock_mhz: float | None = None) -> float:
        """FP32 FLOP/s at a clock (default: the highest one): one fused multiply-add per core per cycle."""
        return self.cores * 2 * (clock_mhz or self.max_sm_clock_mhz) * 1e6

    def task(self, name: str) -> TaskSettings:
        return self.tasks.get(name, TaskSettings())

    def describe(self) -> str:
        return self.summary or (f"{self.arch}, {self.num_sms} SMs, {self.cores} FP32 cores, "
                                f"{self.memory_bytes / 1024 ** 3:.0f} GB memory, "
                                f"{self.smem_optin_limit // 1024} KB shared memory per block.")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Gpu:
        return cls(**{**d, "tasks": {n: TaskSettings.from_dict(t) for n, t in d.get("tasks", {}).items()},
                      "control_speedups": {n: tuple(r) for n, r in d.get("control_speedups", {}).items()}})


# ------------------------------------------------------------------ detection

def _max_sm_clock(uuid: str) -> float | None:
    try:
        r = subprocess.run(["nvidia-smi", "-i", uuid, "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30,
                           **platforms.current().popen_options())
        return float(r.stdout.strip())
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def detect() -> dict | None:
    """Facts about the first visible GPU, as Gpu fields; None without one. Creates no CUDA context.
    max_sm_clock_mhz is None when nvidia-smi doesn't report it."""
    import torch
    if not torch.cuda.is_available():
        return None
    p = torch.cuda.get_device_properties(0)
    arch, uuid = f"sm_{p.major}{p.minor}", f"GPU-{p.uuid}"
    paper_bw = p.memory_clock_rate * 1e3 * 2 * p.memory_bus_width / 8 / 1e9        # double data rate, bits -> bytes
    return {"name": p.name, "arch": arch, "num_sms": p.multi_processor_count,
            "cores": p.multi_processor_count * _CORES_PER_SM.get(arch, _CORES_PER_SM_DEFAULT),
            "max_sm_clock_mhz": _max_sm_clock(uuid), "smem_optin_limit": p.shared_memory_per_block_optin,
            "threads_per_sm": p.max_threads_per_multi_processor, "memory_bytes": p.total_memory,
            "l2_flush_bytes": max(MIN_FLUSH_BYTES, 4 * p.L2_cache_size),
            "copy_bw_gbs": paper_bw, "read_bw_gbs": paper_bw, "uuid": uuid}


# ------------------------------------------------------------------ profiles

_PROFILE_KEYS = {"match", "summary", "gpu", "tasks", "control_speedups"}
_GPU_KEYS = {f.name for f in fields(Gpu)} - {"uuid", "profile", "summary", "tasks", "control_speedups"}


def builtin_profiles() -> list[str]:
    return sorted(p.stem for p in PROFILE_DIR.glob("*.toml"))


def profile_path(ref: str) -> Path:
    """A built-in name ("mx450") or a path to a .toml file."""
    path = PROFILE_DIR / f"{ref}.toml" if ref in builtin_profiles() else Path(ref)
    if not path.is_file():
        raise settings.SettingsError(f"GPU profile {ref!r} not found; built-in: {', '.join(builtin_profiles())}")
    return path


def read_profile(path: Path) -> dict:
    with open(path, "rb") as f:
        d = tomllib.load(f)
    unknown = sorted((set(d) - _PROFILE_KEYS) | (set(d.get("gpu", {})) - _GPU_KEYS))
    if unknown:
        raise settings.SettingsError(f"{path}: unknown settings {', '.join(unknown)}")
    return d


def external_profile() -> Path | None:
    """The profile file in use when it lives outside kernel_judge/gpus/ (integrity.py hashes it too)."""
    ref = settings.gpu_profile()
    if not ref:
        return None
    path = profile_path(ref)
    return None if path.resolve().parent == PROFILE_DIR else path


def combine(device: dict | None, path: Path | None) -> Gpu:
    """Device facts overlaid with a profile. Either may be missing, but not both."""
    prof = read_profile(path) if path else {}
    own = prof.get("gpu", {})
    if device:
        wrong = [f"{k} {own[k]} (this GPU: {device[k]})" for k in ("arch", "num_sms") if own.get(k, device[k]) != device[k]]
        if wrong:
            raise settings.SettingsError(f"profile {path} is for another GPU than {device['name']}: {', '.join(wrong)}")
    facts = {**(device or {}), **own}
    if device:
        facts["name"] = device["name"]
    missing = sorted(k for k in _GPU_KEYS if facts.get(k) is None)
    if missing:
        raise settings.SettingsError(f"GPU settings unknown: {', '.join(missing)}. Set them under [gpu] in a profile "
                         "(see PORTING_TO_YOUR_GPU.md)")
    return Gpu.from_dict({**facts, "profile": path.stem if path else None, "summary": prof.get("summary", ""),
                          "tasks": prof.get("tasks", {}), "control_speedups": prof.get("control_speedups", {})})


def resolve() -> Gpu:
    device, ref = detect(), settings.gpu_profile()
    if ref:
        return combine(device, profile_path(ref))
    if device is None:
        raise settings.SettingsError("no CUDA GPU found. To run the CPU-only parts without one, set KF_GPU_PROFILE to one of: "
                           + ", ".join(builtin_profiles()))
    for path in sorted(PROFILE_DIR.glob("*.toml")):
        if device["name"] in read_profile(path).get("match", []):
            return combine(device, path)
    return combine(device, None)


# ------------------------------------------------------------------ the GPU in use

_active: Gpu | None = None


def active() -> Gpu:
    global _active
    if _active is None:
        _active = resolve()
    return _active


def use(gpu: Gpu | None):
    """Set the GPU for this process (runners and preflight workers get it from their parent). None = detect again."""
    global _active
    _active = gpu


@contextmanager
def using(gpu: Gpu):
    before = _active
    use(gpu)
    try:
        yield gpu
    finally:
        use(before)


# ------------------------------------------------------------------ command line

def starter_profile(g: Gpu) -> str:
    return f'''# Judge settings for one GPU model. PORTING_TO_YOUR_GPU.md explains how to calibrate them.
match = ["{g.name}"]

[gpu]
arch = "{g.arch}"
num_sms = {g.num_sms}
max_sm_clock_mhz = {g.max_sm_clock_mhz:g}   # never lower than the card can reach
copy_bw_gbs = {g.copy_bw_gbs:.1f}   # replace with your measured bandwidth
read_bw_gbs = {g.read_bw_gbs:.1f}

# One block per task. All settings are optional.
# [tasks.attention]
# bench_shapes = [[4, 8, 2048, 2048, 64]]
# max_plausible_speedup = 3.2
'''


def main(argv=None):
    ap = argparse.ArgumentParser(description="Show the GPU the judge will use.")
    ap.add_argument("--write", type=Path, metavar="FILE", help="write a starter profile")
    a = ap.parse_args(argv)
    g = active()
    print(f"{g.name}: {g.describe()}")
    print(f"profile: {g.profile or 'none (paper limits, verdicts get the flag UNCALIBRATED_GPU)'}")
    print(f"max clock {g.max_sm_clock_mhz:g} MHz, peak {g.peak_flops() / 1e12:.2f} TFLOPS, bandwidth until measured "
          f"{g.copy_bw_gbs:.1f} GB/s copy / {g.read_bw_gbs:.1f} GB/s read, L2 flush {g.l2_flush_bytes // MIB} MB")
    if a.write:
        with open(a.write, "x", encoding="utf-8") as f:        # never overwrite a calibrated profile
            f.write(starter_profile(g))
        print(f"wrote {a.write}")


if __name__ == "__main__":
    from kernel_judge import gpu            # share state with the modules that import kernel_judge.gpu
    gpu.main()
