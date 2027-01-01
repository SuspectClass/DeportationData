# Copied from ScottDataNotebookTemplate on 2026-12-21, with one local change: files matching `ignore_patterns.IGNORE_PATTERNS` are left out of what lists a run's files, and `materialize` writes beside the report's own source (template commit 8e82072).
# https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/2b60bbf413791487b421e2c86ce54b7eace69ef5/src/notebook_project/cli.py
"""Small CLI behind Poe tasks; paths resolve relative to --project-root."""
import argparse
from pathlib import Path
import subprocess
import sys
from .config import load_report
from .runner import materialize


def hygiene(root: Path) -> None:
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    forbidden = {"data", "exports", ".runs", ".notebook-baselines", ".snapshots", ".venv"}
    bad = [p for p in paths if p and (Path(p).parts[0] in forbidden or p.endswith(".ipynb") or Path(p).name.startswith(".env"))]
    if bad:
        raise ValueError(f"Generated/private paths are tracked: {bad}")


VERSIONED_PACKAGES = ("papermill", "jupytext", "nbformat", "nbconvert", "ipykernel", "ipython", "matplotlib", "pandas", "pillow")
VERSIONED_TOOLS = (("pandoc", "--version"), ("poetry", "--version"), ("git", "--version"))


def versions() -> dict[str, str]:
    """The tool and package versions a run depends on, for bug reports and validation records."""
    import importlib.metadata
    found = {"python": sys.version.split()[0]}
    for package in VERSIONED_PACKAGES:
        try:
            found[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            found[package] = "not installed"
    for tool, flag in VERSIONED_TOOLS:
        try:
            found[tool] = subprocess.run([tool, flag], capture_output=True, text=True, check=True).stdout.splitlines()[0]
        except (OSError, subprocess.CalledProcessError, IndexError):
            found[tool] = "not available"
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="Explicit project root; defaults to invocation directory")
    commands = parser.add_subparsers(dest="command", required=True)
    summaries = {
        "materialize": "Create the local .ipynb working copy from the tracked source (never overwrites)",
        "hygiene": "Check that generated or private files are not tracked by Git",
        "versions": "Print the Python, package and tool versions a run depends on",
    }
    for command, summary in summaries.items():
        sub = commands.add_parser(command, help=summary, description=summary)
        if command == "materialize":
            sub.add_argument("--config", default="config/reports.toml")
            sub.add_argument("--report", default="synthetic-voting")
            sub.add_argument("--destination", type=Path, help="Default: beside the report's source, as .ipynb")
    args = parser.parse_args(argv)
    root = args.project_root.resolve()
    try:
        if args.command == "hygiene":
            hygiene(root)
        elif args.command == "versions":
            print("\n".join(f"{name}: {value}" for name, value in versions().items()))
        elif args.command == "materialize":
            report = load_report(root, args.config, args.report)
            destination = root / (args.destination or Path(report.source).with_suffix(".ipynb"))
            materialize(root / report.source, destination)
            print(destination)
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
