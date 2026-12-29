"""The project wrapper around the template's runner, compare, reproduce and publish commands, on the fake project.

Notebook execution is faked by the `project` fixture of `test_project_snapshot` (no real data, no network).
"""
import json
import subprocess

import pytest

from deportation import compare, reproduce, runner, snapshot_adapter
from deportation.project_cli import ADAPTER_MODULES, COMMANDS, main, project_adapter
from deportation.project_snapshot import ProjectSnapshotAdapter
from deportation.snapshot_adapter import SnapshotAdapter
from tests.test_project_snapshot import GUIDE, project  # noqa: F401  (the fixture)


@pytest.fixture(autouse=True)
def no_lock_check(monkeypatch):
    monkeypatch.setattr("deportation.runner.require_locked_environment", lambda root: None)


@pytest.fixture
def repo(project):  # noqa: F811
    """The fake project as a Git repository with a clean tree, as a sealed run needs (what a run writes is ignored)."""
    root, state = project
    (root / ".gitignore").write_text("exports/\nout/\n")
    for command in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "x"]):
        subprocess.run(["git", *command], cwd=root, check=True)
    return root, state


def run_report(root, output="exports", extra=()):
    code = main(["execute", "--project-root", str(root), "--report", "analysis-fake", "--output-root", output, *extra])
    return code, root / output / "analysis-fake"


def test_the_adapter_is_swapped_in_every_module_that_builds_one_and_put_back():
    assert {module.__name__ for module in ADAPTER_MODULES} == {
        "deportation.runner", "deportation.reproduce", "deportation.compare", "deportation.snapshot_adapter"}
    with project_adapter():
        assert all(module.SnapshotAdapter is ProjectSnapshotAdapter for module in ADAPTER_MODULES)
        from deportation.snapshot_adapter import SnapshotAdapter as late  # what storage/data_cli.py does inside main
        assert late is ProjectSnapshotAdapter
    assert all(module.SnapshotAdapter is SnapshotAdapter for module in ADAPTER_MODULES)


def test_the_adapter_is_put_back_when_the_command_fails():
    with pytest.raises(RuntimeError):
        with project_adapter():
            raise RuntimeError("boom")
    assert runner.SnapshotAdapter is SnapshotAdapter is reproduce.SnapshotAdapter is compare.SnapshotAdapter
    assert snapshot_adapter.SnapshotAdapter is SnapshotAdapter


def test_the_commands_run_with_the_project_adapter(monkeypatch):
    seen = {}

    def spy(*args, **kwargs):
        seen["compare"], seen["runner"], seen["reproduce"] = compare.SnapshotAdapter, runner.SnapshotAdapter, reproduce.SnapshotAdapter
        raise compare.CompareError("stop")

    monkeypatch.setattr(compare, "compare_exports", spy)
    assert main(["compare-exports", "--project-root", ".", "a", "b"]) == 2
    assert set(seen.values()) == {ProjectSnapshotAdapter}
    assert compare.SnapshotAdapter is SnapshotAdapter


@pytest.mark.parametrize("command", ["execute", "clean-exports"])
def test_a_command_that_needs_a_report_fails_clearly_without_one(command, project, capsys):  # noqa: F811
    root, _ = project
    assert main([command, "--project-root", str(root)]) == 2
    error = capsys.readouterr().err
    assert f"{command} needs --report <id> (analysis-fake)" in error
    assert not (root / "exports").exists()


def test_help_needs_no_report(capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["execute", "--help"])
    assert stopped.value.code == 0 and "--output-root" in capsys.readouterr().out


def test_an_unknown_command_is_refused(capsys):
    assert main(["frobnicate"]) == 2 and main([]) == 2
    assert "usage: python -m deportation.project_cli" in capsys.readouterr().err


def test_execute_seals_the_report_folder_with_the_projects_guide_names(project, capsys):  # noqa: F811
    root, _ = project
    code, folder = run_report(root)
    assert code == 0 and "Run successful" in capsys.readouterr().out
    manifest = json.loads((folder / "manifest.json").read_text())
    assert (manifest["status"], manifest["kind"], manifest["report_id"]) == ("complete", "run", "analysis-fake")
    assert sorted(manifest["artifacts"]) == sorted(["ANALYSIS-FAKE.md", "ANALYSIS-FAKE.docx", f"{GUIDE}.md", f"{GUIDE}.docx", "counts.tsv"])
    assert set(manifest["inputs"]) == {"data.csv", "data/input_sources.csv"}  # the table is an input too
    assert (folder / f"{GUIDE}.docx").is_file()


def test_execute_refuses_a_notebook_that_names_the_guide_the_registrys_way(project, capsys):  # noqa: F811
    root, state = project
    state["guide"] = "ANALYSIS-FAKE-data-and-methods"
    code, _ = run_report(root)
    assert code == 2 and f"{GUIDE}.md" in capsys.readouterr().err
    manifest = json.loads((root / "exports/analysis-fake/manifest.json").read_text())
    assert manifest["status"] == "failed"


def test_a_rerun_replaces_the_folder_in_place_and_clean_exports_removes_it(project, capsys):  # noqa: F811
    root, state = project
    assert run_report(root)[0] == 0
    state["count"] = 2
    code, folder = run_report(root)
    assert code == 0 and "Count: 2" in (folder / "ANALYSIS-FAKE.md").read_text()
    assert [path.name for path in (root / "exports").iterdir()] == ["analysis-fake"]  # one folder, no copies
    capsys.readouterr()
    assert main(["clean-exports", "--project-root", str(root), "--report", "analysis-fake"]) == 0
    assert "Removed" in capsys.readouterr().out and not folder.exists()


def test_compare_exports_finds_equal_runs_equal_and_a_changed_report_different(repo, capsys):
    root, state = repo
    _, first = run_report(root, "out/one")
    _, second = run_report(root, "out/two")
    capsys.readouterr()
    assert main(["compare-exports", "--project-root", str(root), str(first), str(second)]) == 0
    assert "Result:" in (output := capsys.readouterr().out) and "identical" in output
    state["count"] = 2
    _, third = run_report(root, "out/three")
    capsys.readouterr()
    assert main(["compare-exports", "--project-root", str(root), str(first), str(third)]) == 1
    assert "ANALYSIS-FAKE.md" in capsys.readouterr().out


def test_reproduce_reruns_with_the_recorded_settings_and_compares(repo, capsys, monkeypatch):
    root, state = repo
    _, published = run_report(root, "out/published", ["--parameters", '{"VALUE": 41}'])
    capsys.readouterr()
    monkeypatch.setattr("deportation.reproduce.require_locked_environment", lambda root: None)
    assert main(["reproduce", "--project-root", str(root), "run", str(published)]) == 0
    output = capsys.readouterr().out
    assert "Rerunning with the run's settings: {" in output and "'VALUE': 41" in output
    assert "identical" in output.rstrip().splitlines()[-1]
    assert "Removed the rerun" in output  # a temporary folder, deleted after an identical result
    state["count"] = 2  # the code no longer gives the published answer
    assert main(["reproduce", "--project-root", str(root), "run", str(published)]) == 1
    assert "different" in capsys.readouterr().out


def test_reproduce_does_not_rerun_from_a_checkout_the_run_was_not_made_from(repo, capsys, monkeypatch):
    root, _ = repo
    _, published = run_report(root, "out/published")
    monkeypatch.setattr("deportation.reproduce.require_locked_environment", lambda root: None)
    (root / "fake_report.py").write_text("# changed\n")  # an uncommitted change
    capsys.readouterr()
    assert main(["reproduce", "--project-root", str(root), "run", str(published)]) == 2
    assert "a rerun would prove nothing" in capsys.readouterr().err
    assert not (root / "exports/reproduced").exists()


# A location says which report it holds: `publications` reads the report from it, and refuses a mismatch.
@pytest.fixture
def located(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "reports.toml").write_text("")
    (tmp_path / "config" / "reports.local.toml").write_text(
        '[locations.macomb-test]\nurl = "gdrive:a"\nreport = "analysis-macomb"\n'
        '[locations.macomb-release]\nurl = "gdrive:d"\nreport = "analysis-macomb"\n'
        '[locations.oakland-test]\nurl = "gdrive:b"\nreport = "analysis-cafe"\n'
        '[locations.pax-test]\nurl = "gdrive:c"\n')
    ran: list[list[str]] = []
    monkeypatch.setitem(COMMANDS, "publications", lambda argv: ran.append(argv) or 0)
    return tmp_path, ran


def publications(root, *args):
    return main(["publications", "--project-root", str(root), *args])


def test_a_named_location_supplies_the_report(located):
    root, ran = located
    assert publications(root, "push", "--to", "macomb-release") == 0
    assert publications(root, "verify", "--at", "oakland-test") == 0
    assert publications(root, "pull", "--from", "macomb-test", "--to", "../pulled/x") == 0
    assert publications(root, "--report", "analysis-macomb", "push", "--to", "macomb-test") == 0  # agreeing is fine
    assert [argv[argv.index("--report") + 1] for argv in ran] == ["analysis-macomb", "analysis-cafe", "analysis-macomb", "analysis-macomb"]


def test_the_location_is_the_one_that_declares_the_report_when_it_is_unique(located):
    root, ran = located
    assert publications(root, "--report", "analysis-cafe", "verify") == 0
    assert ran[0][-2:] == ["--at", "oakland-test"]


@pytest.mark.parametrize("args, text", [
    (["--report", "analysis-macomb", "push", "--to", "oakland-test"], "holds the report 'analysis-cafe'"),
    (["--report", "analysis-1", "push", "--to", "pax-test"], "does not say which report"),
    (["push", "--to", "pax-test"], "does not say which report"),
    (["--report", "analysis-1", "push"], "no location declares the report 'analysis-1'"),
    (["--report", "analysis-macomb", "push"], "several locations declare the report 'analysis-macomb'"),
    (["push", "--to", "../rehearsal"], "needs a configured location"),
    (["push"], "needs a configured location"),
])
def test_a_wrong_or_unclaimed_location_is_refused_before_anything_runs(located, capsys, args, text):
    root, ran = located
    assert publications(root, *args) == 2
    assert text in capsys.readouterr().err
    assert ran == []


def test_a_folder_is_a_rehearsal_and_help_is_not_blocked(located):
    root, ran = located
    assert publications(root, "--report", "analysis-macomb", "push", "--to", "../rehearsal") == 0
    assert publications(root, "push", "--help") == 0
    assert len(ran) == 2


# `build-and-publish` checks first, then cleans, runs and pushes.


@pytest.mark.parametrize("command", ["build-and-publish", "reproduce-published"])
def test_the_publish_commands_get_their_name_and_the_project_adapter(command, monkeypatch):
    """The template's `publish_cli.main` picks the command from the first argument."""
    seen = []
    monkeypatch.setitem(COMMANDS, command, lambda argv: seen.append((argv, runner.SnapshotAdapter)) or 0)
    assert main([command, "--to", "somewhere"]) == 0
    assert seen == [([command, "--to", "somewhere"], ProjectSnapshotAdapter)]
