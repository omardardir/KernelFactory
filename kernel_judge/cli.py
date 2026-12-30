"""The `kernel-judge` command. Each subcommand is the main() of one module; `kernel-judge <command> -h` lists its options."""
from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "run": ("run_local", "judge one kernel (exit code 0 = accepted)"),
    "serve": ("mcp_server", "start the MCP server that AI agents submit to"),
    "gpu": ("gpu", "show the detected GPU, or write a starter profile for it"),
    "calibrate": ("calibrate", "check timing noise and speed limits on this GPU"),
    "export": ("export", "statistics and CSV of a run"),
    "selftest": ("selftest", "check that a task's test cases can catch wrong answers"),
    "batch-sweep": ("batch_sweep", "re-check batch invariance of already judged kernels"),
}


def usage() -> str:
    return "usage: kernel-judge <command> [options]\n\n" + "\n".join(f"  {n:12s} {h}" for n, (_, h) in COMMANDS.items())


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(usage())
        return 0
    if argv[0] not in COMMANDS:
        print(f"unknown command {argv[0]!r}\n\n{usage()}", file=sys.stderr)
        return 2
    module = importlib.import_module(f"kernel_judge.{COMMANDS[argv[0]][0]}")
    sys.argv[0] = f"kernel-judge {argv[0]}"           # the name argparse shows in help and errors
    from kernel_judge.plugins import PluginError
    from kernel_judge.settings import SettingsError
    try:
        return module.main(argv[1:]) or 0
    except (PluginError, SettingsError) as e:
        print(f"kernel-judge: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
