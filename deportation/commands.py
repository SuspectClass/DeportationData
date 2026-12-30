"""The command groups this project takes from the library. `snapshot` is `poe snapshot`.

Change a command by overriding it in the group's subclass here.
"""
from civic_notebook_tools.commands.command_line import CommandLine
from civic_notebook_tools.snapshot.cli import SnapshotCommands

from .project_snapshot import ProjectSnapshotAdapter


class ProjectSnapshot(SnapshotCommands):
    adapter_class = ProjectSnapshotAdapter


COMMANDS = CommandLine([ProjectSnapshot()])


def snapshot(argv: list[str] | None = None) -> int:
    return COMMANDS.run_group("snapshot", argv)


if __name__ == "__main__":
    raise SystemExit(COMMANDS.main())
