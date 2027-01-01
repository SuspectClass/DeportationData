"""Tests for the project adapter around the library's exporter (project-written)."""

import re
import zipfile
from dataclasses import replace

import nbformat
import pytest
from IPython.core.interactiveshell import InteractiveShell

from deportation.report_adapter import ProjectInteractiveReport, export_project_layout
from tests.conftest import FIGURES

SETUP = "from civic_notebook_tools.authoring.report_display import markdown"


@pytest.fixture
def upper(report):
    return replace(report, slug="ANALYSIS-1")


def export(executed, destination, report, **options):
    return export_project_layout(nbformat.read(executed, as_version=4), destination, report, **options)


def test_figures_are_linked_by_bare_name_beside_the_markdown(executed, upper, tmp_path):
    destination = tmp_path / "out"
    export(executed, destination, upper)
    markdown = (destination / "ANALYSIS-1.md").read_text(encoding="utf-8")
    for name in FIGURES:
        assert f"![Alt text for {name}]({name}.png)" in markdown
        assert (destination / f"{name}.png").is_file()
    assert "media/" not in markdown
    assert not (destination / "media").exists()
    assert list(destination.rglob("media")) == []


def test_the_markdown_ends_with_exactly_one_newline(executed, upper, tmp_path):
    export(executed, tmp_path / "out", upper)
    markdown = (tmp_path / "out" / "ANALYSIS-1.md").read_text(encoding="utf-8")
    assert markdown.endswith("\n") and not markdown.endswith("\n\n")


def test_files_are_named_from_the_slug_as_given_and_nothing_else_is_left_behind(executed, upper, tmp_path):
    destination = tmp_path / "out"
    export(executed, destination, upper)
    names = {path.name for path in destination.iterdir()}
    assert {"ANALYSIS-1.md", "ANALYSIS-1.docx", "ANALYSIS-1-data-and-methods.md",
            "ANALYSIS-1-data-and-methods.docx"} <= names
    assert names == {"ANALYSIS-1.md", "ANALYSIS-1.docx", "ANALYSIS-1-data-and-methods.md",
                     "ANALYSIS-1-data-and-methods.docx", *(f"{name}.png" for name in FIGURES)}


def test_the_guide_can_keep_this_projects_names(executed, upper, tmp_path):
    destination = tmp_path / "out"
    export(executed, destination, upper, guide_stem="Pax_Data_and_Methods_Guide")
    assert (destination / "Pax_Data_and_Methods_Guide.md").read_text().startswith("# Test guide title")
    assert (destination / "Pax_Data_and_Methods_Guide.docx").is_file()
    assert not (destination / "ANALYSIS-1-data-and-methods.md").exists()


def test_the_docx_images_keep_their_alt_text(executed, upper, tmp_path):
    export(executed, tmp_path / "out", upper)
    with zipfile.ZipFile(tmp_path / "out" / "ANALYSIS-1.docx") as archive:
        document = archive.read("word/document.xml").decode()
        assert any(name.startswith("word/media/") for name in archive.namelist())
    assert set(re.findall(r'<wp:docPr[^>]*descr="([^"]*)"', document)) == {f"Alt text for {name}" for name in FIGURES}


def test_a_later_export_replaces_the_files_of_the_same_names(executed, upper, tmp_path):
    destination = tmp_path / "out"
    destination.mkdir()
    (destination / "ANALYSIS-1.md").write_text("old")
    (destination / "election_participation.png").write_bytes(b"old")
    (destination / "notes.txt").write_text("mine")
    export(executed, destination, upper)
    assert (destination / "ANALYSIS-1.md").read_text() != "old"
    assert (destination / "election_participation.png").read_bytes() != b"old"
    assert (destination / "notes.txt").read_text() == "mine"


def test_the_library_exporters_checks_still_apply(executed, upper, tmp_path):
    notebook = nbformat.read(executed, as_version=4)
    notebook.cells = [cell for cell in notebook.cells if cell.cell_type != "code" or not cell.outputs]
    with pytest.raises(ValueError, match="Missing required rendered content"):
        export_project_layout(notebook, tmp_path / "out", upper)
    assert not [path for path in (tmp_path / "out").iterdir()]


def test_an_interactive_session_writes_the_same_layout(tmp_path, upper):
    shell = InteractiveShell.instance()
    path = tmp_path / "demo.ipynb"
    nbformat.write(nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell("T", metadata={"tags": ["markdown-template:intro", "report_internal"]}),
        nbformat.v4.new_code_cell(SETUP, id="setup"),
        nbformat.v4.new_code_cell("markdown('Hello', 'intro')", id="intro")]), path)
    report = replace(upper, required_templates=["intro"], guide_sections=[])
    session = ProjectInteractiveReport(path, shell=shell)
    try:
        shell.run_cell(SETUP, cell_id="setup")
        shell.run_cell("markdown('Hello', 'intro')", cell_id="intro")
        assert session.write(report, tmp_path / "out") == []
    finally:
        session.close()
    assert (tmp_path / "out" / "ANALYSIS-1.md").read_text(encoding="utf-8").strip() == "Hello"


def test_figures_keep_matplotlibs_software_text_chunk(executed, upper, tmp_path):
    import matplotlib

    export(executed, tmp_path / "out", upper)
    for name in FIGURES:
        data = (tmp_path / "out" / f"{name}.png").read_bytes()
        assert f"Software\x00Matplotlib version{matplotlib.__version__}, https://matplotlib.org/".encode() in data
        assert b"notebook-report" not in data


def test_a_partial_export_from_a_session_uses_this_projects_layout(tmp_path, upper):
    shell = InteractiveShell.instance()
    path = tmp_path / "demo.ipynb"
    cells = [nbformat.v4.new_markdown_cell("T", metadata={"tags": [f"markdown-template:{name}", "report_internal"]})
             for name in ("intro", "later")]
    cells += [nbformat.v4.new_code_cell(source, id=name) for name, source in
              (("setup", SETUP), ("intro", "markdown('Hello', 'intro')"), ("later", "markdown('More', 'later')"))]
    nbformat.write(nbformat.v4.new_notebook(cells=cells), path)
    report = replace(upper, required_templates=["intro", "later"], guide_sections=[])
    session = ProjectInteractiveReport(path, shell=shell)
    try:
        shell.run_cell(SETUP, cell_id="setup")
        shell.run_cell("markdown('Hello', 'intro')", cell_id="intro")
        with pytest.raises(ValueError, match="Cells not run"):
            session.export(report, project_root=tmp_path, preview=False, guide_stem="Guide")
        destination = session.export(report, project_root=tmp_path, allow_partial=True, preview=False)
    finally:
        session.close()
    assert destination == tmp_path.resolve() / "exports" / report.id
    text = (destination / "ANALYSIS-1.md").read_text(encoding="utf-8")
    assert text.startswith("> **Partial preview, not a finished report.**") and "Hello" in text
    assert (destination / "ANALYSIS-1.docx").is_file()
