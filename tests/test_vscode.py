# Copied from ScottDataNotebookTemplate on 2026-12-27, unchanged apart from this header, the module (`cli` -> `vscode_setup`) and the `main` call, which has no `vscode` subcommand here.
# https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/8e82072/tests/test_vscode.py
import json
import sys

import pytest

from deportation import vscode_setup


def test_vscode_keeps_other_settings(tmp_path):
    path = tmp_path / ".vscode" / "settings.json"
    path.parent.mkdir()
    path.write_text('{"editor.rulers": [120]}')
    vscode_setup.vscode(tmp_path)
    assert json.loads(path.read_text()) == {
        "editor.rulers": [120], **vscode_setup.VSCODE_SETTINGS, "python.defaultInterpreterPath": sys.executable}


def test_vscode_leaves_a_file_it_cannot_parse(tmp_path):
    path = tmp_path / ".vscode" / "settings.json"
    path.parent.mkdir()
    path.write_text("// mine\n{}")
    with pytest.raises(SystemExit):
        vscode_setup.vscode(tmp_path)
    assert path.read_text() == "// mine\n{}"


def test_the_command_writes_new_settings_under_the_project_root(tmp_path, capsys):
    assert vscode_setup.main(["--project-root", str(tmp_path)]) == 0
    assert json.loads((tmp_path / ".vscode" / "settings.json").read_text()) == {
        **vscode_setup.VSCODE_SETTINGS, "python.defaultInterpreterPath": sys.executable}
    output = capsys.readouterr().out
    assert sys.executable in output
    assert all(extension in output for extension in vscode_setup.VSCODE_EXTENSIONS)
