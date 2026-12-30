"""Finds and loads plug-ins by reference: "path/to/file.py:NAME" or "package.module:NAME".

References, not live objects, because a job runs in three processes (the judge, a preflight worker and a fresh GPU
process) and each has to load the same plug-ins. Plug-ins are trusted code: they run with the judge's permissions.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from importlib.metadata import entry_points
from pathlib import Path

from kernel_judge import settings
from kernel_judge.interfaces import Check, ClockMonitor, Compiler, JobQueue, Listener, SourceRule, Store, VerdictRule

TASK_GROUP = "kernel_judge.tasks"          # entry point group for tasks in installed packages


class PluginError(Exception):
    pass


_files: dict[str, tuple[Path, ...]] = {}   # reference -> the source files loading it brought in


def _import(target: str):
    if not target.endswith(".py"):
        base = settings.active().base_dir
        if base not in sys.path:
            sys.path.append(base)
        return importlib.import_module(target)
    path = Path(target).resolve()
    name = f"kernel_judge_plugin_{path.stem}_{hashlib.sha256(str(path).encode()).hexdigest()[:8]}"
    if name in sys.modules:
        return sys.modules[name]
    if not path.is_file():
        raise PluginError("file not found")
    if str(path.parent) not in sys.path:
        sys.path.append(str(path.parent))  # so it can import the files next to it
    spec = importlib.util.spec_from_file_location(name, path)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def load(ref: str):
    """The object a reference names. Raises PluginError, with the reason, if it can't be loaded."""
    target, _, attr = ref.rpartition(":")
    before = set(sys.modules)
    try:
        module = _import(target)
        obj = getattr(module, attr)
    except Exception as e:
        raise PluginError(f"can't load plug-in {ref!r}: {type(e).__name__}: {e}") from e
    if ref not in _files:
        root = Path(module.__file__).resolve().parent
        own = {Path(m.__file__).resolve() for m in (sys.modules[n] for n in set(sys.modules) - before)
               if getattr(m, "__file__", None)}
        _files[ref] = tuple(sorted({Path(module.__file__).resolve(), *(p for p in own if root in p.parents)}))
    return obj


def make(ref: str, interface: type | None = None):
    """The plug-in object: a class is called without arguments, anything else is used as it is."""
    obj = load(ref)
    try:
        obj = obj() if isinstance(obj, type) else obj
    except TypeError as e:                 # an abstract method is missing, or __init__ wants arguments
        raise PluginError(f"can't create plug-in {ref!r}: {e}") from e
    if interface and not isinstance(obj, interface):
        raise PluginError(f"plug-in {ref!r} is no {interface.__name__} (see kernel_judge/interfaces.py)")
    return obj


def source_rules() -> list[SourceRule]:
    return [make(r, SourceRule) for r in settings.active().source_rules]


def checks() -> list[Check]:
    found = [make(r, Check) for r in settings.active().checks]
    names = [c.name for c in found]
    taken = {"correctness", "memo", "batch", "profiler"}           # the built-in ones
    if not all(names) or len(set(names)) < len(names) or taken & set(names):
        raise PluginError(f"every check needs a name of its own, got {names}")
    return found


def verdict_rules() -> list[VerdictRule]:
    return [make(r, VerdictRule) for r in settings.active().verdict_rules]


def listeners() -> list[Listener]:
    return [make(r, Listener) for r in settings.active().listeners]


def compiler() -> Compiler:
    return make(settings.active().compiler, Compiler)


def clock_monitor() -> ClockMonitor:
    return make(settings.active().clock_monitor, ClockMonitor)


def queue() -> JobQueue:
    return make(settings.active().queue, JobQueue)


def store() -> Store:
    return make(settings.active().store, Store)


def verify():
    """Load every plug-in in the settings now, so a mistake shows up before any job runs."""
    from kernel_judge.tasks.base import task_refs
    task_refs(), source_rules(), checks(), verdict_rules(), listeners(), compiler(), clock_monitor()


def installed_tasks() -> list[str]:
    return [e.value for e in entry_points(group=TASK_GROUP)]


def source_files(refs: list[str]) -> dict[str, Path]:
    """Label -> file for the code of these plug-ins, for the integrity manifest."""
    out = {}
    for ref in refs:
        if ref not in _files:
            load(ref)
        for p in _files[ref]:
            out[f"plug-in {p}"] = p
    return out
