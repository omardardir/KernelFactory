"""The judge's settings: which plug-ins to load and where data goes.

Read from the file KF_SETTINGS names, else ./kernel_judge.toml, else defaults:

    data_dir = "data"                          # default: ./data
    gpu_profile = "my_gpu.toml"                # default: picked by the GPU's name (kernel_judge/gpu.py)
    tasks = ["my_tasks/conv.py:TASK"]          # plug-ins: "file.py:NAME" or "installed.module:NAME"
    source_rules = ["my_rules.py:NoGoto"]      # the interfaces are in kernel_judge/interfaces.py
    checks = ["my_checks.py:NoSpills"]
    verdict_rules = ["my_rules.py:AtLeast2x"]
    listeners = ["my_hooks.py:PostToSlack"]
    store = "my_store.py:PostgresStore"        # replaces the built-in one; also: queue, compiler, clock_monitor

Paths are relative to the settings file. The environment variables KF_DATA_DIR and KF_GPU_PROFILE win over it.
"""
from __future__ import annotations

import os
import tomllib
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

DEFAULT_FILE = "kernel_judge.toml"


class SettingsError(ValueError):
    """A mistake in the settings or in a GPU profile."""


@dataclass(frozen=True)
class Settings:
    data_dir: str = ""
    gpu_profile: str = ""
    tasks: tuple[str, ...] = ()
    source_rules: tuple[str, ...] = ()
    checks: tuple[str, ...] = ()
    verdict_rules: tuple[str, ...] = ()
    listeners: tuple[str, ...] = ()
    compiler: str = "kernel_judge.preflight.nvrtc:NvrtcCompiler"
    clock_monitor: str = "kernel_judge.gpu_process.clocks:NvidiaSmiMonitor"
    queue: str = "kernel_judge.fifo:FifoQueue"
    store: str = "kernel_judge.storage.sqlite:SqliteStore"
    base_dir: str = ""                 # relative paths and "module:NAME" plug-ins are looked up here

    def __post_init__(self):
        base = Path(self.base_dir or ".").resolve()
        put = object.__setattr__
        put(self, "base_dir", str(base))
        put(self, "data_dir", str((base / (self.data_dir or "data")).resolve()))
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name in PLUGIN_LISTS:
                if isinstance(v, str):
                    raise SettingsError(f"settings: {f.name} must be a list")
                put(self, f.name, tuple(_absolute(r, base) for r in v))
            elif f.name in PLUGIN_PARTS:
                put(self, f.name, _absolute(v, base))
        if self.gpu_profile and (base / self.gpu_profile).is_file():
            put(self, "gpu_profile", str((base / self.gpu_profile).resolve()))

    def to_dict(self) -> dict:
        return asdict(self)

    def plugins(self) -> list[str]:
        """Every plug-in the user added."""
        refs = [r for name in PLUGIN_LISTS for r in getattr(self, name)] + [getattr(self, name) for name in PLUGIN_PARTS]
        return [r for r in refs if not r.startswith("kernel_judge.")]


PLUGIN_LISTS = ("tasks", "source_rules", "checks", "verdict_rules", "listeners")
PLUGIN_PARTS = ("compiler", "clock_monitor", "queue", "store")          # exactly one of each


def _absolute(ref: str, base: Path) -> str:
    target, sep, name = ref.rpartition(":")
    if not sep or not target or not name.isidentifier():
        raise SettingsError(f'plug-in {ref!r} must look like "path/to/file.py:NAME" or "package.module:NAME"')
    return f"{(base / target).resolve()}:{name}" if target.endswith(".py") else ref


def load(path: Path | None = None) -> Settings:
    """Raises SettingsError if the file has a mistake."""
    if path is None:
        named = os.environ.get("KF_SETTINGS")
        path = Path(named or DEFAULT_FILE)
        if not named and not path.is_file():
            return Settings()
    try:
        with open(path, "rb") as f:
            d = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise SettingsError(f"can't read {path}: {e}") from e
    unknown = sorted(set(d) - ({f.name for f in fields(Settings)} - {"base_dir"}))
    if unknown:
        raise SettingsError(f"{path}: unknown settings {', '.join(unknown)}")
    return Settings(**d, base_dir=str(path.resolve().parent))


_active: Settings | None = None


def active() -> Settings:
    global _active
    if _active is None:
        _active = load()
    return _active


def use(s: Settings | None):
    """Set the settings for this process (runners and preflight workers get them from their parent). None = load again."""
    global _active
    _active = s


@contextmanager
def using(s: Settings):
    before = _active
    use(s)
    try:
        yield s
    finally:
        use(before)


def with_changes(**changes) -> Settings:
    return replace(active(), **changes)


def data_dir() -> Path:
    env = os.environ.get("KF_DATA_DIR")
    return Path(env).resolve() if env else Path(active().data_dir)


def gpu_profile() -> str:
    return os.environ.get("KF_GPU_PROFILE") or active().gpu_profile
