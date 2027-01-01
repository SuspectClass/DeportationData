"""The command groups this project takes from the library: `snapshot`, `publications` and `data`, each the poe task of
the same name; `execute` and `clean-exports`; `compare-exports`, `reproduce`, `checkout-run`, `build-and-publish` and
`reproduce-published`; `gdrive-login` with `gdrive-token`; `materialize`, `sync`, `notebook` and `vscode`; and
`hygiene`, `versions` and `worktree-remove`.

Change a command by overriding it in the group's subclass here.
"""
from dataclasses import replace
import sys

from civic_notebook_tools.commands.command_line import CommandLine
from civic_notebook_tools.devtools.commands import DevToolCommands
from civic_notebook_tools.gdrive.commands import GoogleDriveCommands
from civic_notebook_tools.notebooks.commands import NotebookCommands
from civic_notebook_tools.provenance.run_manifest import read_manifest
from civic_notebook_tools.reproduction.commands import ReproductionCommands
from civic_notebook_tools.runner.commands import RunCommands
from civic_notebook_tools.snapshot.cli import SnapshotCommands
from civic_notebook_tools.storage.cli import PublicationCommands, default_source
from civic_notebook_tools.storage.data_cli import DataCommands
from civic_notebook_tools.storage.publication import PublishError

from .config import SOURCES_FILE, Registry
from .project_snapshot import ProjectSnapshotAdapter
from .publishing import PUBLISHING
from .runner import ProjectRunner


class ProjectSnapshot(SnapshotCommands):
    adapter_class = ProjectSnapshotAdapter


class ProjectData(DataCommands):
    def run_push(self, args, location, project_root, entry, data_dir, exports) -> int:
        """Refuse a run that does not list the input sources table whenever the data folder holds one.

        The library's own check goes by the report's `input_sources` setting instead, so it is not given that.
        """
        run = args.source or default_source(exports)
        manifest = read_manifest(run)
        if (manifest is not None and manifest.get("report_id") in (None, entry.id)
                and (data_dir / SOURCES_FILE).is_file() and SOURCES_FILE not in manifest.get("inputs", {})):
            raise PublishError(f"{run} was sealed before runs listed {SOURCES_FILE} among their inputs, "
                               "so it does not say which inputs are links, or carry that file (a run will not start "
                               "without it): pushing it would upload every input, large ones included. "
                               "Run the report again, then push.")
        return super().run_push(args, location, project_root, replace(entry, input_sources=None), data_dir, exports)


class ProjectRun(RunCommands):
    runner_class = ProjectRunner


class ProjectNotebooks(NotebookCommands):
    registry_class = Registry


class ProjectReproduction(ReproductionCommands):
    adapter_class = ProjectSnapshotAdapter


PUBLICATIONS = PublicationCommands(PUBLISHING)
DATA = ProjectData(PUBLISHING)
REPRODUCTION = ProjectReproduction(PUBLISHING, publications=PUBLICATIONS, data=DATA)
COMMANDS = CommandLine([ProjectSnapshot(), ProjectRun(), PUBLICATIONS, DATA, GoogleDriveCommands(PUBLISHING), REPRODUCTION,
                        ProjectNotebooks(), DevToolCommands()])


def snapshot(argv: list[str] | None = None) -> int:
    return COMMANDS.run_group("snapshot", argv)


def main(argv: list[str] | None = None) -> int:
    """`GROUP ...` runs one group as a program named after it, so its usage line starts with that name."""
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] in COMMANDS.commands:
        return COMMANDS.run_group(args[0], args[1:])
    return COMMANDS.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
