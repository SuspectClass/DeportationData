"""A notebook's own parameter defaults must name its report (`runner.check_notebook_defaults`), and `materialize` writes beside its source.

Project-written: the template's tests for this need its sample project (`tests/sample_project.py`), which this
project does not have. These build a small project in a temporary folder.
"""
import pytest

from deportation.config import load_report
from deportation.runner import check_notebook_defaults

CONFIG = """
[reports.first]
source = "first.py"
slug = "first"
title = "First"
input_root = "data"
output_root = "exports"
required_templates = []

[reports.second]
source = "second.py"
slug = "second"
title = "Second"
input_root = "data"
output_root = "exports"
required_templates = []

[reports.second-late]
source = "second.py"
slug = "second-late"
title = "Second, later"
input_root = "data"
output_root = "exports"
required_templates = []
"""


@pytest.fixture
def project(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "reports.toml").write_text(CONFIG)
    return tmp_path


def parameters(project, cell):
    (project / "second.py").write_text(f'# %% tags=["parameters"]\n{cell}\n')


def check(project, report="second"):
    check_notebook_defaults(project, "config/reports.toml", load_report(project, "config/reports.toml", report))


@pytest.mark.parametrize("cell, message", [
    ('REPORT_ID = "first"', "REPORT_ID is 'first', expected one of 'second', 'second-late'"),
    ('TEMPLATE_NOTEBOOK_PATH = "first.ipynb"', "expected 'second.ipynb'"),
    ('OUTPUT_ROOT = "exports/first"', "expected 'exports/second'"),
])
def test_a_copied_notebook_with_the_first_notebooks_defaults_is_refused(project, cell, message):
    parameters(project, cell)
    with pytest.raises(ValueError, match=message):
        check(project)


def test_a_notebook_with_its_own_defaults_passes(project):
    parameters(project, 'REPORT_ID = "second"\nOUTPUT_ROOT = "exports/second"\nTEMPLATE_NOTEBOOK_PATH = "second.ipynb"')
    check(project)
    check(project, "second-late")  # a variant of the report shares the notebook


def test_defaults_left_as_none_are_not_checked(project):
    """This project's notebooks leave them None; a run supplies them."""
    parameters(project, 'REPORT_ID = "second"\nOUTPUT_ROOT = None\nTEMPLATE_NOTEBOOK_PATH = None')
    check(project)


def test_materialize_writes_beside_the_reports_own_source(project, monkeypatch):
    """Not to one fixed name: a second report's copy would take the first's, and `jupytext --sync` would then
    write it over the first notebook's source."""
    import sys

    from deportation import cli

    parameters(project, 'REPORT_ID = "second"')
    monkeypatch.setattr(sys, "argv", ["notebook-project", "--project-root", str(project), "materialize", "--report", "second"])
    assert cli.main() == 0
    assert (project / "second.ipynb").is_file()
    assert not (project / "notebooks").exists()
