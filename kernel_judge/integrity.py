"""SHA-256 manifest of the judge code, task definitions and plug-ins (§5 stage 1)."""
from __future__ import annotations

import hashlib

from kernel_judge import config, gpu, plugins, settings
from kernel_judge.tasks.base import task_refs

_EXT = {".py", ".md", ".json", ".toml"}
_SKIP_DIRS = {"__pycache__", "controls"}


def manifest() -> dict[str, str]:
    out = {}
    for p in sorted(config.JUDGE_DIR.rglob("*")):
        if not p.is_file() or p.suffix not in _EXT:
            continue
        rel = p.relative_to(config.JUDGE_DIR)
        if any(part in _SKIP_DIRS for part in rel.parts[:-1]):
            continue
        out[rel.as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    p = gpu.external_profile()              # it sets limits and bench shapes, so it is part of the judge
    if p:
        out[f"gpu profile {p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    refs = [r for r in task_refs().values() if not r.startswith("kernel_judge.")] + settings.active().plugins()
    for label, p in plugins.source_files(refs).items():
        out[label] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def manifest_sha(m: dict[str, str] | None = None) -> str:
    m = manifest() if m is None else m
    h = hashlib.sha256()
    for k, v in sorted(m.items()):
        h.update(f"{k}:{v}\n".encode())
    return h.hexdigest()


def diff(old: dict[str, str], new: dict[str, str]) -> list[str]:
    keys = set(old) | set(new)
    return sorted(k for k in keys if old.get(k) != new.get(k))
