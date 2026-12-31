"""This project's runner and publishing commands.

`execute` and `clean-exports` are the copied `cli.py`; the compare, reproduce, publish, `publications` and `data`
commands are the library's, as `commands.py` makes them. This module adds what this project asks of them first: a
report name where one is needed.

    python -m deportation.project_cli execute --report analysis-macomb --output-root ../exports
    python -m deportation.project_cli clean-exports --report analysis-macomb
    python -m deportation.project_cli compare-exports BASELINE [CANDIDATE] [--review FILE]
    python -m deportation.project_cli reproduce BASELINE [--review FILE] [--force] [--input-root DIR] [--keep]
    python -m deportation.project_cli checkout-run BASELINE
    python -m deportation.project_cli publications push|pull|list|verify|rollback|reserve ...
    python -m deportation.project_cli data push|pull ...

`execute` and `clean-exports` refuse to run without `--report`: the template defaults to a synthetic report that
this project does not have, and `clean-exports` would otherwise delete every report's folder.

    python -m deportation.project_cli build-and-publish --to oakland-test | --all
    python -m deportation.project_cli reproduce-published --from oakland-test [--dir DIR] [--keep]
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

from . import cli
from .commands import DATA, PUBLICATIONS, REPRODUCTION
from .config import load_reports

def option_value(argv: list[str], name: str) -> str | None:
    """The value given for `--name` (as `--name value` or `--name=value`), if any."""
    for index, argument in enumerate(argv):
        if argument == name:
            return argv[index + 1] if index + 1 < len(argv) else None
        if argument.startswith(name + "="):
            return argument.split("=", 1)[1]
    return None


def require_report(command: str, argv: list[str]) -> bool:
    """False, after saying so, when a command that needs `--report` was not given it (`--help` is let through)."""
    if "-h" in argv or "--help" in argv or option_value(argv, "--report"):
        return True
    root = Path(option_value(argv, "--project-root") or Path.cwd())
    try:
        known = ", ".join(report.id for report in load_reports(root.resolve(), option_value(argv, "--config") or "config/reports.toml"))
    except (OSError, ValueError, KeyError):
        known = "see config/reports.toml"
    print(f"error: {command} needs --report <id> ({known}).", file=sys.stderr)
    return False


def run_template_cli(argv: list[str]) -> int:
    """The template's `cli.main`, with `--project-root` accepted after the subcommand like the other commands."""
    command, rest = argv[0], argv[1:]
    given = [index for index, argument in enumerate(rest) if argument == "--project-root" or argument.startswith("--project-root=")]
    if given:  # the template's command takes it before the subcommand; accept it after, like the others
        index = given[0]
        width = 1 if "=" in rest[index] or index + 1 >= len(rest) else 2
        argv = [*rest[index:index + width], command, *rest[:index], *rest[index + width:]]
    return cli.main(argv)


def reproduction(command: str) -> Callable[[list[str]], int]:
    return lambda argv: REPRODUCTION.run_command(command, argv)


COMMANDS: dict[str, Callable[[list[str]], int]] = {
    "execute": run_template_cli,
    "clean-exports": run_template_cli,
    "publications": PUBLICATIONS.main,
    "data": DATA.main,
    **{command: reproduction(command) for command in REPRODUCTION.command_names},
}
NEEDS_REPORT = {"execute", "clean-exports"}  # also subcommands of `cli`'s one command, which takes their name first


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in COMMANDS:
        print(f"usage: python -m deportation.project_cli {{{','.join(COMMANDS)}}} [options] (add --help to a command)",
              file=sys.stderr)
        return 2
    command, rest = args[0], args[1:]
    if command in NEEDS_REPORT and not require_report(command, rest):
        return 2
    return COMMANDS[command]([command, *rest] if command in NEEDS_REPORT else rest)


if __name__ == "__main__":
    raise SystemExit(main())
