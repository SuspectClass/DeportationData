# Copied from ScottDataNotebookTemplate on 2026-12-21, unchanged apart from this header and the package name in imports (notebook_project -> deportation).
# https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/2b60bbf413791487b421e2c86ce54b7eace69ef5/tests/conftest.py
import os

import matplotlib
matplotlib.use("Agg")
import nbformat
import pytest
from deportation.config import Report
from civic_notebook_tools.authoring.report_display import MIME

# What the fixture notebook renders (nothing declares them: the exporter writes each where it is rendered).
TABLES = ("election_summary", "precinct_summary")
FIGURES = ("election_participation", "precinct_participation")


@pytest.fixture
def report():
    """A report built in code, with the required templates and guide sections of the template's example config."""
    return Report(
        id="synthetic-voting", source="notebooks/example_report.py", slug="synthetic-voting",
        title="Synthetic voting participation", input_root="examples/data",
        required_templates=["summary", "overview", "precincts", "conclusion"],
        guide_sections=["introduction", "inputs", "elections", "precincts", "reproduction"])


@pytest.fixture
def executed(tmp_path, report):
    cells = [nbformat.v4.new_markdown_cell("# Test report"),
             nbformat.v4.new_markdown_cell("PRIVATE_INTERNAL", metadata={"tags": ["report_internal"]})]
    for name in report.required_templates:
        cells.append(nbformat.v4.new_markdown_cell("{value}", metadata={"tags": [f"markdown-template:{name}"]}))
        cell = nbformat.v4.new_code_cell("render()", execution_count=1)
        cell.outputs = [nbformat.v4.new_output("display_data", data={MIME: {"kind": "markdown", "name": name, "text": f"Rendered {name}"}})]
        cells.append(cell)
    for name in TABLES:
        cell = nbformat.v4.new_code_cell("table()", execution_count=2)
        cell.outputs = [nbformat.v4.new_output("display_data", data={MIME: {"kind": "table", "name": name, "text": "| Count |\n| --- |\n| 40 |", "tsv": "Count\n40\n"}})]
        cells.append(cell)
    import base64
    import io
    import matplotlib.pyplot as plt
    for name in FIGURES:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        stream = io.BytesIO()
        fig.savefig(stream, format="png")
        plt.close(fig)
        cell = nbformat.v4.new_code_cell("plot()", execution_count=3)
        cell.outputs = [nbformat.v4.new_output("display_data", data={MIME: {"kind": "figure", "name": name, "alt": f"Alt text for {name}", "png": base64.b64encode(stream.getvalue()).decode()}})]
        cells.append(cell)
    for name in report.guide_sections:
        cell = nbformat.v4.new_code_cell("guide()", execution_count=4)
        cell.outputs = [nbformat.v4.new_output("display_data", data={MIME: {"kind": "guide", "name": name, "text": f"Guide detail {name}" if name != report.guide_sections[0] else f"# Test guide title\n\nGuide detail {name}"}})]
        cells.append(cell)
    diagnostic = nbformat.v4.new_code_cell("print('QA')", execution_count=4)
    diagnostic.outputs = [nbformat.v4.new_output("stream", name="stdout", text="PRIVATE_QA_OUTPUT")]
    cells.append(diagnostic)
    path = tmp_path / "saved notebook.ipynb"
    nbformat.write(nbformat.v4.new_notebook(cells=cells), path)
    return path


@pytest.fixture(autouse=True)
def isolate_git_environment(monkeypatch):
    """Keep every test's Git calls away from this project's own repository.

    A Git hook (pre-push runs these tests) sets GIT_DIR and friends. Left in place, tests that
    create throwaway repositories would act on the real one: they changed its configuration and
    emptied the index of the working copy.
    """
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
