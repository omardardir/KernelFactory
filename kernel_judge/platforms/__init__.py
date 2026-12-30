"""The operating system the judge runs on. To support another one, implement interfaces.Platform and list it here."""
from __future__ import annotations

import sys
from functools import cache
from importlib import import_module

from kernel_judge.interfaces import Platform

SUPPORTED = {"win32": "windows:Windows"}


@cache
def current() -> Platform:
    if sys.platform not in SUPPORTED:
        raise RuntimeError(f"the judge doesn't run on {sys.platform} yet; supported: {', '.join(SUPPORTED)}")
    module, _, name = SUPPORTED[sys.platform].partition(":")
    return getattr(import_module(f"kernel_judge.platforms.{module}"), name)()
