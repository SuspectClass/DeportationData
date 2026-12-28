"""Set up VS Code for a checkout: `python -m deportation.vscode_setup [--project-root DIR]`.

Written for this project from the template's `vscode` command (template commit 8e82072, `cli.py`): the settings, the
extension list, the messages and the handling of an existing settings file are the template's. Only the entry point
differs (the template's `cli.py` is not used here, so this is a module of its own, run by the `vscode` Poe task).
"""
import argparse
import json
import sys
from pathlib import Path

# Ruff and Mypy report problems, as configured in pyproject.toml. Pylance keeps completion and hover only.
VSCODE_SETTINGS = {
    "python.analysis.ignore": ["*"],
    "ruff.importStrategy": "fromEnvironment",
    "mypy-type-checker.importStrategy": "fromEnvironment",
}
VSCODE_EXTENSIONS = ("ms-python.python", "ms-toolsai.jupyter", "caenrigen.jupytext-sync", "charliermarsh.ruff", "ms-python.mypy-type-checker")


def vscode(root: Path) -> None:
    """Add this project's settings to .vscode/settings.json, keeping any others."""
    path = root / ".vscode" / "settings.json"
    settings = {}
    if path.exists():
        try:
            settings = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise SystemExit(
                f"{path} is not plain JSON ({error}); it is unchanged. "
                "Remove its comments and trailing commas, then run this again."
            )
    # The environment running this task is the one VS Code should use, wherever Poetry created it.
    settings = {**settings, **VSCODE_SETTINGS, "python.defaultInterpreterPath": sys.executable}
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
    print("Install the VS Code extensions: " + ", ".join(VSCODE_EXTENSIONS))
    print(f"Then run 'Python: Select Interpreter' ({sys.executable}) and 'Developer: Reload Window'.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set up VS Code for this checkout (.vscode/settings.json)")
    parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="Explicit project root; defaults to invocation directory")
    vscode(parser.parse_args(argv).project_root.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
