"""The project wrapper around the template's runner, compare, reproduce and publish commands, on the fake project.

Notebook execution is faked by the `project` fixture of `test_project_snapshot` (no real data, no network).
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from deportation import compare, reproduce, runner, snapshot_adapter
from deportation.config import Report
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
    assert len(list((root / "exports/reproduced").iterdir())) == 1  # the rerun went beside the report's own exports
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
@pytest.fixture
def builder(located, monkeypatch):
    root, _ = located
    calls: list[list[str]] = []
    for name in ("clean-exports", "execute", "publications"):
        monkeypatch.setitem(COMMANDS, name, lambda argv, name=name: calls.append([name, *argv]) or 0)
    fake = [Report(id=i, source="x", slug="X", title="t", input_root="..", required_templates=[], output_root="../exports")
            for i in ("analysis-macomb", "analysis-cafe", "analysis-1")]
    monkeypatch.setattr("deportation.project_cli.load_reports", lambda root, config="": fake)
    monkeypatch.setattr("deportation.project_cli.git_state", lambda root: {"clean": True, "changed_files": []})
    monkeypatch.setattr("deportation.project_cli.google_ready", lambda: True)
    return root, calls


def build(root, *args):
    return main(["build-and-publish", "--project-root", str(root), *args])


def test_build_and_publish_builds_the_locations_report_then_pushes_to_it(builder):
    root, calls = builder
    assert build(root, "--to", "oakland-test") == 0
    assert [call[0] for call in calls] == ["clean-exports", "execute", "publications", "publications"]
    assert all("analysis-cafe" in call for call in calls)  # the report came from the location
    assert calls[1][calls[1].index("--output-root"):] == ["--output-root", "../exports"]
    assert calls[2][-3:] == ["push", "--to", "oakland-test"]
    assert calls[3][-3:] == ["verify", "--at", "oakland-test"]  # then the location is checked against what was published


def test_skip_build_only_pushes_and_dry_run_runs_nothing(builder, capsys):
    root, calls = builder
    assert build(root, "--to", "macomb-release", "--skip-build") == 0
    assert [call[0] for call in calls] == ["publications", "publications"] and calls[0][-1] == "macomb-release"
    calls.clear()
    assert build(root, "--to", "macomb-release", "--dry-run") == 0
    assert calls == [] and capsys.readouterr().out.count("would run: poe") == 4


def test_a_failing_step_stops_the_rest_and_says_which(builder, monkeypatch, capsys):
    root, calls = builder
    monkeypatch.setitem(COMMANDS, "execute", lambda argv: 3)
    assert build(root, "--to", "macomb-test") == 3
    assert "stopped at execute" in capsys.readouterr().err
    assert [call[0] for call in calls] == ["clean-exports"]


def test_a_location_that_differs_from_what_was_just_published_is_reported(builder, monkeypatch, capsys):
    root, calls = builder
    monkeypatch.setitem(COMMANDS, "publications", lambda argv: calls.append(["publications", *argv]) or (1 if "verify" in argv else 0))
    assert build(root, "--to", "macomb-test") == 1
    error = capsys.readouterr().err
    assert "stopped at publications verify" in error and "differ from what was just published" in error
    assert "stopped at publications push" not in error


@pytest.mark.parametrize("args, change, text", [
    (["--to", "pax-test"], None, "does not say which report"),                     # nothing deleted
    (["--report", "analysis-1"], None, "no location declares the report 'analysis-1'"),
    (["--to", "macomb-test", "--report", "analysis-cafe"], None, "holds the report 'analysis-macomb'"),
    (["--to", "../rehearsal"], None, "build-and-publish needs a configured location"),
    (["--report", "nonesuch", "--to", "../rehearsal"], None, "unknown report"),
    (["--to", "macomb-test"], ("google_ready", False), "poetry install --with storage"),
    (["--to", "macomb-test"], ("git_state", {"clean": False, "changed_files": ["README.md"]}),
     "tree is not clean, so the run could not be published: README.md"),
])
def test_problems_are_found_before_anything_is_deleted(builder, monkeypatch, capsys, args, change, text):
    root, calls = builder
    if change:
        name, value = change
        monkeypatch.setattr(f"deportation.project_cli.{name}", (lambda: value) if name == "google_ready" else (lambda root: value))
    assert build(root, *args) == 2
    assert text in capsys.readouterr().err
    assert calls == []


# `reproduce-published` pulls a publication and reruns it from this checkout, which it never moves.
@pytest.fixture
def reproducer(located, monkeypatch):
    root, _ = located
    calls: list[list[str]] = []
    state = {"code": 0, "commit": "abc1234", "published": "abc1234"}

    def publications(argv):
        calls.append(["publications", *argv])
        if "pull" in argv:
            destination = Path(argv[argv.index("--to") + 1])
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "manifest.json").write_text(json.dumps({"git": {"commit": state["published"]}}))
        return 0

    def reproduce(argv):
        calls.append(["reproduce", *argv])
        (root / "exports" / "reproduced" / "rerun").mkdir(parents=True, exist_ok=True)
        return state["code"]

    def temporary(prefix):
        (root / "pulled-tmp").mkdir()
        return str(root / "pulled-tmp")

    monkeypatch.setitem(COMMANDS, "publications", publications)
    monkeypatch.setitem(COMMANDS, "reproduce", reproduce)
    monkeypatch.setattr("deportation.project_cli.tempfile.mkdtemp", temporary)
    monkeypatch.setattr("deportation.project_cli.git_state", lambda root: {"commit": state["commit"], "clean": True, "changed_files": []})
    return root, calls, state


def reproduce_published(root, *args):
    return main(["reproduce-published", "--project-root", str(root), *args])


def test_an_identical_rerun_leaves_nothing_behind(reproducer):
    root, calls, _ = reproducer
    assert reproduce_published(root, "--from", "oakland-test") == 0
    assert [call[0] for call in calls] == ["publications", "reproduce"]
    assert "analysis-cafe" in calls[0] and calls[1][1:3] == ["run", str(root / "pulled-tmp")]  # the report came from the location
    assert not (root / "pulled-tmp").exists() and not (root / "exports" / "reproduced" / "rerun").exists()


def test_keep_keeps_the_pulled_copy_and_the_rerun_and_dir_alone_does_not(reproducer):
    root, calls, _ = reproducer
    assert reproduce_published(root, "--from", "oakland-test", "--keep") == 0
    assert (root / "pulled-tmp").exists() and (root / "exports" / "reproduced" / "rerun").exists()
    assert reproduce_published(root, "--from", "oakland-test", "--dir", str(root / "mine"), "--keep") == 0
    assert (root / "mine" / "manifest.json").exists()
    shutil.rmtree(root / "mine")
    assert reproduce_published(root, "--from", "oakland-test", "--dir", str(root / "mine")) == 0
    assert not (root / "mine").exists()  # named, but not kept without --keep


def test_a_folder_that_is_not_empty_is_refused_before_anything_is_pulled(reproducer, capsys):
    root, calls, _ = reproducer
    (root / "taken").mkdir()
    (root / "taken" / "x").write_text("x")
    assert reproduce_published(root, "--from", "oakland-test", "--dir", str(root / "taken")) == 2
    assert "is not empty" in capsys.readouterr().err and calls == []


def test_a_publication_from_another_commit_is_rerun_anyway_with_a_note_and_the_checkout_is_not_moved(reproducer, capsys):
    root, calls, state = reproducer
    state["published"] = "def5678"
    assert reproduce_published(root, "--from", "oakland-test") == 0
    err = capsys.readouterr().err
    assert "made at commit def5678" in err and "git switch --detach def5678" in err and "was not moved" in err
    assert calls[-1][0] == "reproduce" and calls[-1][-1] == "--force"
    assert not (root / "pulled-tmp").exists()  # identical result: cleaned up as usual


def test_a_checkout_at_the_same_commit_is_rerun_without_force(reproducer, capsys):
    root, calls, _ = reproducer
    assert reproduce_published(root, "--from", "oakland-test") == 0
    assert "--force" not in calls[-1] and "made at commit" not in capsys.readouterr().err


def test_a_rerun_that_differs_is_kept_and_its_code_returned(reproducer, capsys):
    root, calls, state = reproducer
    state["code"] = 1
    assert reproduce_published(root, "--from", "oakland-test") == 1
    assert (root / "pulled-tmp").exists() and (root / "exports" / "reproduced" / "rerun").exists()
    assert "differs" in capsys.readouterr().err


def test_a_location_with_no_report_is_refused_before_anything_is_pulled(reproducer, capsys):
    root, calls, _ = reproducer
    assert reproduce_published(root, "--from", "pax-test") == 2
    assert "does not say which report" in capsys.readouterr().err and calls == []


def test_check_reproduce_runs_after_the_push_and_says_the_push_stands_if_it_fails(builder, monkeypatch, capsys):
    root, calls = builder
    monkeypatch.setitem(COMMANDS, "reproduce-published", lambda argv: calls.append(["reproduce-published", *argv]) or 0)
    assert build(root, "--to", "oakland-test", "--check-reproduce", "--keep") == 0
    assert [call[0] for call in calls] == ["clean-exports", "execute", "publications", "publications", "reproduce-published"]
    assert calls[4][-3:] == ["--from", "oakland-test", "--keep"]  # after the push and the check of the location
    calls.clear()
    assert build(root, "--to", "oakland-test", "--check-reproduce", "--dry-run") == 0
    assert calls == [] and capsys.readouterr().out.count("would run: poe") == 5
    monkeypatch.setitem(COMMANDS, "reproduce-published", lambda argv: 1)
    assert build(root, "--to", "oakland-test", "--check-reproduce") == 1
    assert "already on the location" in capsys.readouterr().err


@pytest.fixture
def with_data(reproducer, monkeypatch):
    """A publication that says where its input data is: the data pull and the rerun on it are faked."""
    root, calls, state = reproducer
    publications = COMMANDS["publications"]

    def pointing(argv):
        code = publications(argv)
        if "pull" in argv:
            (Path(argv[argv.index("--to") + 1]) / "publication.json").write_text(json.dumps({"data": {"url": "gdrive:abc", "record_id": "r"}}))
        return code

    def data(argv):
        calls.append(["data", *argv])
        Path(argv[argv.index("--to") + 1]).mkdir(parents=True)
        return state.get("data_code", 0)

    seen = {}

    def rerun(pulled, *, project_root, force, adapter, run):
        seen.update(pulled=pulled, force=force, input=adapter.input_directory(adapter.reports[0]), run=run)
        (root / "exports" / "reproduced" / "rerun").mkdir(parents=True, exist_ok=True)
        return state["code"]

    class StubAdapter:
        reports = ["the report"]

        def __init__(self, *args, **kwargs):
            pass

        def configure_input_dir(self, path):
            self.path = path

        def input_directory(self, report):
            return self.path

    monkeypatch.setitem(COMMANDS, "publications", pointing)
    monkeypatch.setitem(COMMANDS, "data", data)
    monkeypatch.setattr("deportation.project_cli.ProjectSnapshotAdapter", StubAdapter)  # what `project_adapter` swaps in
    monkeypatch.setattr("deportation.project_cli.compare.sealed_manifest", lambda folder: {"report_config": "config/reports.toml", "report_id": "analysis-fake"})
    monkeypatch.setattr("deportation.project_cli.reproduce.reproduce", rerun)
    return root, calls, state, seen


def test_a_publication_that_says_where_its_data_is_is_rerun_on_that_data_and_all_is_cleaned_up(with_data):
    root, calls, _, seen = with_data
    assert reproduce_published(root, "--from", "oakland-test") == 0
    pull = next(call for call in calls if call[0] == "data")
    assert pull[pull.index("--from") + 1] == "gdrive:abc" and pull[pull.index("--for-publication") + 1] == str(root / "pulled-tmp")
    data_dir = root / "pulled-tmp-data"
    assert pull[pull.index("--to") + 1] == str(data_dir) and seen["input"] == data_dir
    assert not (root / "pulled-tmp").exists() and not data_dir.exists()


def test_the_pulled_data_is_kept_with_the_pulled_copy_when_asked_or_when_the_rerun_differs(with_data, capsys):
    root, _, state, _ = with_data
    assert reproduce_published(root, "--from", "oakland-test", "--keep") == 0
    assert (root / "pulled-tmp-data").is_dir() and "the pulled data" in capsys.readouterr().out


def test_a_data_pull_that_fails_stops_the_rerun_and_keeps_what_was_pulled(with_data, capsys):
    root, calls, state, seen = with_data
    state["data_code"] = 1
    assert reproduce_published(root, "--from", "oakland-test") == 1
    assert seen == {} and (root / "pulled-tmp").exists()


def test_a_publication_with_no_data_pointer_says_so_and_reads_this_checkouts_data(reproducer, capsys):
    root, calls, _ = reproducer
    assert reproduce_published(root, "--from", "oakland-test") == 0
    assert "does not say where its input data is published" in capsys.readouterr().err
    assert [call[0] for call in calls] == ["publications", "reproduce"]


def test_a_tmpdir_that_cannot_be_used_stops_the_command_before_anything_is_pulled(reproducer, monkeypatch, capsys):
    root, calls, _ = reproducer
    monkeypatch.setenv("TMPDIR", str(root / "unmounted"))
    assert reproduce_published(root, "--from", "oakland-test") == 2
    assert "cannot be used" in capsys.readouterr().err and calls == []
    assert reproduce_published(root, "--from", "oakland-test", "--dir", str(root / "mine")) == 0  # --dir needs no temporary folder
