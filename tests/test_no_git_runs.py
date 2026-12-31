"""A run made without Git (`execute --no-git`) records its commit as null; the commands that read it must cope.

Project-written from the template's tests for commit 1bae677, whose own test files need helpers this project's
tests do not have.
"""
import json

from civic_notebook_tools.reproduction.compare import compare_provenance, describe
from civic_notebook_tools.reproduction.reproduce import Facts, check_checkout, checkout_run

UNKNOWN = {"commit": None, "clean": None, "changed_files": []}


def manifest(git):
    return {"git": git, "lock_sha256": "a" * 64, "parameters": {}, "python": "3.14 x", "pandoc": "3", "inputs": {}}


def test_runs_made_without_git_are_compared_and_their_commit_is_not_called_the_same():
    known = {"commit": "b" * 40, "clean": True, "changed_files": []}
    for a, b in ((manifest(UNKNOWN), manifest(UNKNOWN)), (manifest(known), manifest(UNKNOWN))):
        rows = {row.name: row for row in compare_provenance(a, b)}
        assert not rows["code commit"].same and not rows["clean tree"].same
        assert "unknown" in str(rows["code commit"])
    rows = {row.name: row for row in compare_provenance(manifest(known), manifest(known))}
    assert rows["code commit"].same and rows["clean tree"].same


def test_a_run_made_without_git_is_described_as_unknown(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(
        {**manifest(UNKNOWN), "status": "complete", "run_id": "r1"}))
    assert "commit unknown" in describe(tmp_path)


def test_a_run_made_without_git_is_refused_with_a_reason(tmp_path, capsys):
    (tmp_path / "manifest.json").write_text('{"git": {"commit": null}, "inputs": {}}')
    problems = check_checkout({"git": {"commit": None}, "inputs": {}}, Facts(commit=None, clean=None), tmp_path)
    assert any("records no Git commit" in problem for problem in problems)
    assert checkout_run(tmp_path, root=tmp_path, sync=lambda root: None) == 2
    assert "nothing to check out" in capsys.readouterr().err
