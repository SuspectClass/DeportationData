"""The report registry (template feature `registry`) as this project uses it.

Project-owned: the template's own registry tests need its runner and snapshot adapter, which this
project does not have yet. These cover the same loading, path and worktree rules on the real
`config/reports.toml`.
"""

import os
import subprocess
from pathlib import Path

import pytest

from deportation.config import (
    CODE_DIR, expand_inputs, load_report, load_reports, location_base, location_path, output_directory,
    relative_path, safe_name, safe_slug, shared_root,
)

ROOT = Path(CODE_DIR)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    monkeypatch.delenv("NOTEBOOK_PROJECT_ROOT", raising=False)
    # A Git hook (pre-push runs these tests) sets GIT_DIR and friends; left in place, the
    # throwaway repositories below would act on this project's own repository.
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)


def test_the_registry_lists_the_reports_whose_notebooks_are_tracked():
    reports = load_reports(ROOT)
    assert [report.id for report in reports] == ["analysis-1", "analysis-cafe", "analysis-macomb", "analysis-novi", "analysis-willow-run", "analysis-michigan-responses", "analysis-oakland-vs-washtenaw-responses"]
    for report in reports:
        assert (ROOT / report.source).is_file()


def test_every_report_checks_where_its_inputs_came_from():
    """The setting is per report, so a new report without it would run unchecked."""
    assert {report.input_sources for report in load_reports(ROOT)} == {"data/input_sources.csv"}


def test_each_report_writes_to_the_folder_its_notebook_already_uses():
    # Each notebook names its report id (REPORT_ID) and writes to that report's own folder.
    for report in load_reports(ROOT):
        source = (ROOT / report.source).read_text()
        # on the runner contract: OUTPUT_ROOT is the report's own folder
        assert f'REPORT_ID = "{report.id}"' in source
        assert output_directory(ROOT, report).parts[-2:] == ("exports", report.id)


def test_notebook_parameters_are_the_runners_and_nothing_is_configured():
    from deportation.config import effective_parameters
    for report in load_reports(ROOT):
        # REPRODUCE_PUBLICATION is the one parameter the runner sets (from [storage] guide_location); it is "" here
        assert effective_parameters(ROOT, report) == {"REPRODUCE_PUBLICATION": ""}


def test_unknown_report_is_an_error():
    with pytest.raises(ValueError, match="Unknown report"):
        load_report(ROOT, report_id="nope")


@pytest.mark.parametrize("path", ["/abs", "../up", "a/../b", "a\\b", ""])
def test_unsafe_relative_paths_are_rejected(path):
    with pytest.raises(ValueError):
        relative_path(path)


def test_a_location_may_leave_the_project_but_not_be_absolute():
    assert location_path("../exports") == Path("../exports")
    for path in ("/abs", ""):
        with pytest.raises(ValueError):
            location_path(path)


@pytest.mark.parametrize("name", ["Upper", "1abc", "a b", "a/b"])
def test_semantic_names_are_lowercase_words(name):
    with pytest.raises(ValueError):
        safe_name(name)


def test_duplicate_ids_are_rejected_in_a_registry_saved_in_the_list_form(tmp_path):
    (tmp_path / "config").mkdir()
    entry = ('[[reports]]\nid = "a"\nsource = "a.py"\nslug = "a"\ntitle = "A"\n'
             'input_root = ".."\nrequired_templates = []\n')
    (tmp_path / "config" / "reports.toml").write_text(entry + entry)
    with pytest.raises(ValueError, match="Duplicate"):
        load_reports(tmp_path)


def test_a_report_is_a_table_named_by_its_id(tmp_path):
    (tmp_path / "config").mkdir()
    body = 'source = "{id}.py"\nslug = "{id}"\ntitle = "T"\ninput_root = ".."\nrequired_templates = []\n'
    (tmp_path / "config" / "reports.toml").write_text(f"[reports.a]\n{body.format(id='a')}\n[reports.b]\n{body.format(id='b')}")
    assert [report.id for report in load_reports(tmp_path)] == ["a", "b"]
    assert load_report(tmp_path, report_id="b").source == "b.py"


def test_the_list_form_a_capture_or_past_run_saved_is_still_read(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "reports.toml").write_text(
        '[[reports]]\nid = "a"\nsource = "a.py"\nslug = "a"\ntitle = "A"\ninput_root = ".."\nrequired_templates = []\n')
    assert load_report(tmp_path, report_id="a").source == "a.py"


def test_a_table_that_names_another_id_is_rejected(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "reports.toml").write_text(
        '[reports.a]\nid = "b"\nsource = "a.py"\nslug = "a"\ntitle = "A"\ninput_root = ".."\nrequired_templates = []\n')
    with pytest.raises(ValueError, match="Report 'a' has a different id: 'b'"):
        load_reports(tmp_path)


def test_two_reports_cannot_share_an_output_slug(tmp_path):
    (tmp_path / "config").mkdir()
    body = 'source = "x.py"\nslug = "same"\ntitle = "T"\ninput_root = ".."\nrequired_templates = []\n'
    (tmp_path / "config" / "reports.toml").write_text(f"[reports.a]\n{body}\n[reports.b]\n{body}")
    with pytest.raises(ValueError, match="Duplicate"):
        load_reports(tmp_path)


def test_expand_inputs_handles_names_patterns_and_missing_files(tmp_path):
    (tmp_path / "a.csv").write_text("x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.csv").write_text("x")
    assert expand_inputs(tmp_path, ["a.csv", "sub/*.csv"]) == [tmp_path / "a.csv", tmp_path / "sub" / "b.csv"]
    with pytest.raises(FileNotFoundError, match="missing"):
        expand_inputs(tmp_path, ["a.csv", "nope.csv"])


def git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True)


def test_a_worktree_measures_locations_that_leave_the_project_from_the_main_checkout(tmp_path):
    main = tmp_path / "workspace" / "code"
    main.mkdir(parents=True)
    (main / "f").write_text("x")
    git(main, "init", "-q")
    git(main, "add", ".")
    git(main, "commit", "-qm", "init")
    worktree = tmp_path / "elsewhere" / "wt"
    git(main, "worktree", "add", "-q", str(worktree))
    assert shared_root(main) == main.resolve()
    assert shared_root(worktree) == main.resolve()
    assert location_base(worktree, "../exports") == main.resolve()  # shared with the main checkout
    assert location_base(worktree, "exports") == worktree.resolve()  # inside the project: the worktree's own


def test_the_override_names_the_main_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTEBOOK_PROJECT_ROOT", str(tmp_path))
    assert shared_root(ROOT) == tmp_path.resolve()


def test_a_slug_may_have_capitals_but_a_name_may_not():
    assert safe_slug("ANALYSIS-1") == "ANALYSIS-1" and safe_slug("analysis_1") == "analysis_1"
    assert safe_name("analysis-1") == "analysis-1"
    with pytest.raises(ValueError):
        safe_name("ANALYSIS-1")
    for bad in ("", "1-analysis", "-A", "A/B", "A B", "A.md", "..", "A\\B"):
        with pytest.raises(ValueError):
            safe_slug(bad)


def test_the_registry_accepts_an_upper_case_slug_and_still_requires_a_lower_case_id(tmp_path):
    entry = ('[reports.{id}]\nsource = "n.py"\nslug = "{slug}"\ntitle = "T"\ninput_root = "data"\n'
             'required_templates = ["a"]\n')
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "reports.toml").write_text(entry.format(id="analysis-1", slug="ANALYSIS-1"))
    assert load_report(tmp_path, report_id="analysis-1").slug == "ANALYSIS-1"
    (tmp_path / "config" / "reports.toml").write_text(entry.format(id="ANALYSIS-1", slug="ANALYSIS-1"))
    with pytest.raises(ValueError, match="Unsafe semantic name"):
        load_report(tmp_path, report_id="ANALYSIS-1")
