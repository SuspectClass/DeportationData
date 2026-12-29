"""The project's snapshot adapter on a tiny fake project (notebook execution is faked; no real data)."""
import json
import zipfile
from pathlib import Path

import nbformat
import pytest

from civic_notebook_tools.provenance import input_sources
from deportation import project_snapshot
from civic_notebook_tools.provenance.input_files import InputFiles
from civic_notebook_tools.provenance.run_manifest import file_digest
from deportation.project_snapshot import ProjectSnapshotAdapter, main
from deportation.snapshot_adapter import SnapshotAdapter

CONFIG = '''[reports.analysis-fake]
source = "fake_report.py"
slug = "ANALYSIS-FAKE"
title = "Fake report"
input_root = "inputs"
input_sources = "data/input_sources.csv"
required_templates = []
guide_sections = ["introduction"]

[snapshot]
png = "pixels"
tsv = "unordered"
timeout = 30
'''
GUIDE = "Fake_Data_and_Methods_Guide"


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/reports.toml").write_text(CONFIG)
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs/data.csv").write_text("id\n001\n")
    (tmp_path / "inputs/data").mkdir()
    (tmp_path / "inputs/data/input_sources.csv").write_text(
        "source_file,release,download_url,landing_url,captured_utc,capture_basis,sha256\n"  # the columns may be few
        f"data.csv,v1,https://example.org/data.csv,https://example.org,2026-09-19T15:55:47+00:00,downloaded by hand,"
        f"{file_digest(tmp_path / 'inputs/data.csv')}\n")
    (tmp_path / "fake_report.py").write_text('# %% tags=["parameters"]\nVALUE = 40\n')
    (tmp_path / "poetry.lock").write_text("fixture lock")
    monkeypatch.setitem(project_snapshot.GUIDE_STEMS, "analysis-fake", GUIDE)
    monkeypatch.setattr("civic_notebook_tools.provenance.seal.require_locked_environment", lambda root: None)
    state = {"guide": GUIDE, "count": 1}

    def execute(source, destination, *, parameters, **kwargs):
        out = parameters["OUTPUT_ROOT"]
        InputFiles(parameters["INPUT_ROOT"], out).file("data.csv")  # what the notebook does
        out = Path(out)
        (out / "ANALYSIS-FAKE.md").write_text(f"# Fake\nCount: {state['count']}\n")
        (out / f"{state['guide']}.md").write_text("# Guide\n")
        for stem in ("ANALYSIS-FAKE", state["guide"]):
            with zipfile.ZipFile(out / f"{stem}.docx", "w") as archive:
                archive.writestr("word/document.xml", "<document>x</document>")
        (out / "counts.tsv").write_text(f"Count\n{state['count']}\n7\n")
        notebook = nbformat.read(source, as_version=4)
        notebook.metadata.papermill = {"parameters": parameters}
        for cell in notebook.cells:
            if cell.cell_type == "code":
                cell.execution_count = 1
        nbformat.write(notebook, destination)

    monkeypatch.setattr("deportation.baseline_runner.pm.execute_notebook", execute)
    return tmp_path, state


def capture(root, name):
    adapter = ProjectSnapshotAdapter(root)
    destination = root / ".snapshots" / name
    adapter.capture(destination, adapter.default_kernel_name)
    return adapter, destination


def test_the_guide_is_expected_under_the_projects_name_not_the_registrys(project):
    root, _ = project
    adapter = ProjectSnapshotAdapter(root)
    assert adapter.required_exports == ("ANALYSIS-FAKE.md", "ANALYSIS-FAKE.docx", f"{GUIDE}.md", f"{GUIDE}.docx")
    assert adapter.required_exports_for_run("analysis-fake/default") == adapter.required_exports
    assert "ANALYSIS-FAKE-data-and-methods.md" in SnapshotAdapter(root).required_exports  # the template's own


def test_capture_seals_each_report_and_verifies(project):
    root, _ = project
    adapter, snapshot = capture(root, "first")
    exports = snapshot / "analysis-fake/default/exports"
    manifest = json.loads((exports / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["report_id"] == "analysis-fake"
    assert set(manifest["inputs"]) == {"data.csv", "data/input_sources.csv"}  # the table is an input of the run too
    assert manifest["inputs"]["data/input_sources.csv"] == file_digest(root / "inputs/data/input_sources.csv")
    assert set(manifest["input_sources"]) == {"data.csv"}  # and has no row of its own
    assert f"{GUIDE}.docx" in manifest["artifacts"]
    assert adapter.verify(snapshot)


def test_a_notebook_that_names_the_guide_the_registrys_way_is_refused(project):
    root, state = project
    state["guide"] = "ANALYSIS-FAKE-data-and-methods"
    with pytest.raises(RuntimeError, match=f"{GUIDE}.md"):
        capture(root, "first")


def test_compare_finds_equal_runs_equal_and_a_changed_report_different(project):
    root, state = project
    adapter, first = capture(root, "first")
    _, second = capture(root, "second")
    assert adapter.compare(first, second)["equal"]
    state["count"] = 2
    _, third = capture(root, "third")
    assert not adapter.compare(first, third)["equal"]


def test_tsv_row_order_is_not_a_difference(project):
    root, _ = project
    adapter, first = capture(root, "first")
    _, second = capture(root, "second")
    path = second / "analysis-fake/default/exports/counts.tsv"
    path.write_text("Count\n7\n1\n")
    for_manifest = json.loads((second / "manifest.json").read_text())
    for_manifest["runs"]["analysis-fake/default"]["artifact_sha256"]["exports/counts.tsv"] = adapter.sha256(path)
    (second / "manifest.json").write_text(json.dumps(for_manifest))
    assert adapter.compare(first, second)["equal"]


def test_the_kernel_can_be_chosen_with_the_old_environment_variable(project, monkeypatch):
    root, _ = project
    assert ProjectSnapshotAdapter(root).kernel_env_var == "DEPORTATION_PAPERMILL_KERNEL"
    assert SnapshotAdapter(root).kernel_env_var == "SNAPSHOT_KERNEL"


def test_main_runs_the_command_with_the_project_adapter_and_puts_the_template_one_back(project):
    root, _ = project
    assert main(["--project-root", str(root), "capture", ".snapshots/via-main"]) == 0
    assert (root / ".snapshots/via-main/analysis-fake/default/exports/manifest.json").is_file()
    from deportation import snapshot_cli
    assert snapshot_cli.SnapshotAdapter is SnapshotAdapter


def test_a_run_records_where_its_inputs_came_from_in_its_manifest_and_refuses_an_unknown_input(project):
    root, _ = project
    adapter, destination = capture(root, "with-sources")
    exports = destination / "analysis-fake" / "default" / "exports"
    manifest = json.loads((exports / "manifest.json").read_text())
    assert manifest["input_sources"]["data.csv"]["release"] == "v1" and "sha256" not in manifest["input_sources"]["data.csv"]
    assert manifest["status"] == "complete" and "input_sources.tsv" not in manifest["artifacts"]
    (root / "inputs/data/input_sources.csv").write_text(",".join(input_sources.COLUMNS) + "\n")
    with pytest.raises(ValueError, match="has no row for data.csv"):
        capture(root, "without-sources")
