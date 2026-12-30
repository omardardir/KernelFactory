"""Kernel judge: compiles, checks and times candidate CUDA kernels on one GPU.

The names below are the public interface. They load on first use, so `import kernel_judge` stays fast.
"""
from importlib import import_module as _import_module

_PUBLIC = {
    "Task": "tasks.base", "Case": "tasks.base", "OutSpec": "tasks.base", "sample": "tasks.base",
    "available_tasks": "tasks.base", "load_task": "tasks.base", "Layout": "gpu_process.guards",
    "SourceRule": "interfaces", "Check": "interfaces", "VerdictRule": "interfaces", "Measurement": "interfaces",
    "Reject": "interfaces", "Compiler": "interfaces", "CompileResult": "interfaces", "ClockMonitor": "interfaces",
    "JobQueue": "interfaces", "Listener": "interfaces", "Store": "interfaces", "Judge": "judge",
    "Candidate": "candidate", "Verdict": "candidate", "Settings": "settings", "PluginError": "plugins",
}
__all__ = sorted(_PUBLIC)


def __getattr__(name: str):
    if name not in _PUBLIC:
        raise AttributeError(f"module 'kernel_judge' has no attribute {name!r}")
    return getattr(_import_module(f"kernel_judge.{_PUBLIC[name]}"), name)
