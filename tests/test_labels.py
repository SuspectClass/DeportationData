# Copied from ScottDataNotebookTemplate on 2026-12-21, unchanged apart from this header and the package name in imports (notebook_project -> deportation).
# https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/2b60bbf413791487b421e2c86ce54b7eace69ef5/tests/test_labels.py
from pathlib import Path

from deportation import labels
from deportation.runner import commit_summary
from deportation.run_manifest import MANIFEST_FILE


def test_rows_are_aligned_folders_are_absolute_and_empty_rows_are_skipped(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = labels.lines(("Run", Path("a/../b")), ("Exports (baseline)", "text"), ("Review", None))
    assert out == f"Run:                 {tmp_path.resolve()}/b\nExports (baseline):  text"


def test_a_runs_commit_and_whether_the_tree_was_clean_are_summarised(tmp_path):
    (tmp_path / MANIFEST_FILE).write_text('{"git": {"commit": "b7e47ac1234", "clean": true}}')
    assert commit_summary(tmp_path) == "b7e47ac (clean)"
    (tmp_path / MANIFEST_FILE).write_text('{"git": {"commit": "b7e47ac1234", "clean": false}}')
    assert commit_summary(tmp_path) == "b7e47ac (unclean)"
    (tmp_path / MANIFEST_FILE).write_text("{}")
    assert commit_summary(tmp_path) is None
