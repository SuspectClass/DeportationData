"""The template's runner, compare, reproduce and publish commands, run with this project's snapshot adapter.

The copied modules build the template's `SnapshotAdapter` by name. This project's reports name their guide
files differently (`project_snapshot.ProjectSnapshotAdapter`), so for the duration of a command the name is
replaced, in each module that builds one, and put back afterwards. The copied files are not edited for this.
(`snapshot` needs none of this: `commands.py` gives it the project adapter.)

    python -m deportation.project_cli execute --report analysis-macomb --output-root ../exports
    python -m deportation.project_cli clean-exports --report analysis-macomb
    python -m deportation.project_cli compare-exports BASELINE [CANDIDATE] [--review FILE]
    python -m deportation.project_cli reproduce run BASELINE [--review FILE] [--force]
    python -m deportation.project_cli reproduce checkout BASELINE
    python -m deportation.project_cli publications push|pull|list|verify|rollback|reserve ...
    python -m deportation.project_cli data push|pull ...

`execute` and `clean-exports` refuse to run without `--report`: the template defaults to a synthetic report that
this project does not have, and `clean-exports` would otherwise delete every report's folder.

Each location in `config/reports.local.toml` declares the one report it holds (`report = "<id>"`), because a location
keeps one report's publication and the template does not stop a push of one report into another's folder. A report may
have several locations (test, release, ...). A command that names a location (`--to`, `--from`, `--at`) needs no
`--report`: it is read from the location, and a `--report` that is given must agree. With no location, `--report` is
needed and the location is the one that declares it. A folder given as `--to ../somewhere` is a rehearsal and is
not checked.

    python -m deportation.project_cli build-and-publish --to oakland-test | --all
    python -m deportation.project_cli reproduce-published --from oakland-test [--dir DIR] [--keep]

`build-and-publish` and `reproduce-published` are the template's `publish_cli`, run with the same adapter.
"""
from __future__ import annotations

import contextlib
import sys
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path

from . import cli, compare, publish_cli, reproduce, runner, snapshot_adapter
from .config import load_reports
from .project_snapshot import ProjectSnapshotAdapter
from .storage import cli as publications_cli
from .storage import data_cli, locations

# Every module that builds a `SnapshotAdapter` by name: the three copied commands, and `snapshot_adapter` itself
# (`storage/data_cli.py` imports the name from there inside its `main`).
ADAPTER_MODULES = (runner, reproduce, compare, snapshot_adapter)


@contextlib.contextmanager
def project_adapter() -> Iterator[None]:
    """Make the copied commands build `ProjectSnapshotAdapter` until the block ends."""
    original = [getattr(module, "SnapshotAdapter") for module in ADAPTER_MODULES]
    for module in ADAPTER_MODULES:
        setattr(module, "SnapshotAdapter", ProjectSnapshotAdapter)
    try:
        yield
    finally:
        for module, adapter in zip(ADAPTER_MODULES, original):
            setattr(module, "SnapshotAdapter", adapter)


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


LOCATION_OPTION = {"push": "--to", "reserve": "--to", "pull": "--from",
                   "list": "--at", "snapshots": "--at", "verify": "--at", "rollback": "--at"}


def declared_locations(argv: list[str]) -> dict[str, dict]:
    """The configured locations, by name (`config/reports.toml`, then `reports.local.toml` over it, key by key)."""
    root = Path(option_value(argv, "--project-root") or Path.cwd())
    config = root / (option_value(argv, "--config") or "config/reports.toml")
    declared: dict[str, dict] = {}
    for path in (config, locations.local_overrides(config)):
        if path.is_file():
            for name, table in (tomllib.loads(path.read_text()).get("locations") or {}).items():
                declared[name] = {**declared.get(name, {}), **table}
    return declared


def locate(argv: list[str]) -> tuple[list[str], str | None]:
    """The `publications` arguments with `--report` filled in from the location, or why the command must not run.

    A named location says which report it holds; a `--report` that is given must be that one. With no location the
    report is needed, and the location is the one that declares it. A choice that is not a configured name is a
    folder (a rehearsal) or an unknown name, which the template deals with; it needs `--report`.
    """
    subcommand = next((argument for argument in argv if argument in LOCATION_OPTION), None)
    if subcommand is None:
        return argv, None
    option, report, declared = LOCATION_OPTION[subcommand], option_value(argv, "--report"), declared_locations(argv)
    choice = option_value(argv, option)
    if choice in declared:
        held = declared[choice].get("report")
        if held is None:
            return argv, (f"location {choice!r} does not say which report it holds. Add `report = \"<id>\"` to "
                          f"[locations.{choice}] in config/reports.local.toml (a location holds one report's publication).")
        if report not in (None, held):
            return argv, f"location {choice!r} holds the report {held!r}, not {report!r}; refusing to {subcommand} it."
        return (argv if report else ["--report", held, *argv]), None
    if report is None:
        known = ", ".join(sorted({str(table["report"]) for table in declared.values() if table.get("report")}))
        return argv, f"{subcommand} needs a configured location (--{option[2:]}) or --report <id> ({known or 'see config/reports.toml'})."
    if choice is not None:
        return argv, None
    holders = [name for name, table in declared.items() if table.get("report") == report]
    if len(holders) == 1:
        return [*argv, option, holders[0]], None
    if holders:
        return argv, f"several locations declare the report {report!r} ({', '.join(holders)}); choose one with {option}."
    return argv, (f"no location declares the report {report!r}. Add a [locations.<name>] with url, mode and "
                  f"report = \"{report}\" to config/reports.local.toml.")


def run_template_cli(argv: list[str]) -> int:
    """The template's `cli.main`, with `--project-root` accepted after the subcommand like the other commands."""
    command, rest = argv[0], argv[1:]
    given = [index for index, argument in enumerate(rest) if argument == "--project-root" or argument.startswith("--project-root=")]
    if given:  # the template's command takes it before the subcommand; accept it after, like the others
        index = given[0]
        width = 1 if "=" in rest[index] or index + 1 >= len(rest) else 2
        argv = [*rest[index:index + width], command, *rest[:index], *rest[index + width:]]
    return cli.main(argv)


COMMANDS: dict[str, Callable[[list[str]], int]] = {
    "execute": run_template_cli,
    "clean-exports": run_template_cli,
    "compare-exports": compare.main,
    "reproduce": reproduce.main,
    "publications": publications_cli.main,
    "data": data_cli.main,
    "build-and-publish": publish_cli.main,
    "reproduce-published": publish_cli.main,
}
SUBCOMMANDS = {"build-and-publish", "reproduce-published"}  # their module takes the command name first
NEEDS_REPORT = {"execute", "clean-exports"}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in COMMANDS:
        print(f"usage: python -m deportation.project_cli {{{','.join(COMMANDS)}}} [options] (add --help to a command)",
              file=sys.stderr)
        return 2
    command, rest = args[0], args[1:]
    if command in NEEDS_REPORT and not require_report(command, rest):
        return 2
    if command == "publications" and not {"-h", "--help"} & set(rest) and any(a in LOCATION_OPTION for a in rest):
        rest, problem = locate(rest)
        if problem:
            print(f"error: {problem}", file=sys.stderr)
            return 2
    with project_adapter():
        # `execute` and `clean-exports` are subcommands of the template's one command
        return COMMANDS[command]([command, *rest] if command in NEEDS_REPORT | SUBCOMMANDS else rest)


if __name__ == "__main__":
    raise SystemExit(main())
