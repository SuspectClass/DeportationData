"""Integration test for the main analysis notebook.

The test follows the NoviDems Papermill pattern: it executes the notebook in a
fresh kernel, redirects generated artifacts to a temporary directory, and
fails if any cell raises an exception.
"""

from pathlib import Path
import re

import nbformat
import pandas as pd
import pytest
import jupytext

papermill = pytest.importorskip("papermill")


CODE_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_SOURCES = (
    (CODE_DIR / "pax_report.py", "pax_report.ipynb"),
    (CODE_DIR / "oakland_cafe_report.py", "oakland_cafe_report.ipynb"),
)
OUTPUT_NAMES = (
    "oakland_arrest_journeys.tsv",
    "four_county_jail_admissions.tsv",
    "facility_daily_population.tsv",
    "oakland_detainers.tsv",
)
PAX_OUTPUT_NAMES = (
    "oakland_jail_starts.tsv",
    "four_jail_arrest_origins.tsv",
    "willow_run_source_assessment.tsv",
    "county_jail_north_lake_lags.tsv",
    "county_jail_capacity_population.tsv",
    "ANALYSIS-1.md",
    "Pax_Data_and_Methods_Guide.md",
    "Pax_Data_and_Methods_Guide.docx",
)
CAFE_OUTPUT_NAMES = (
    "oakland_detainer_requests.tsv",
    "oakland_arrests.tsv",
    "oakland_detention_stints.tsv",
    "oakland_arrest_detainer_matches.tsv",
    "ANALYSIS-CAFE.md",
    "Oakland_County_Data_and_Methods_Guide.md",
    "Oakland_County_Data_and_Methods_Guide.docx",
)


def _missing_inputs() -> list[str]:
    """Return required inputs absent from this local checkout."""
    from deportation.config import DATASET_FILES, REFERENCE_FILES

    return [
        f"{name}: {path}"
        for name, path in {**DATASET_FILES, **REFERENCE_FILES}.items()
        if not Path(path).is_file()
    ]


@pytest.mark.integration
def test_standalone_report_notebooks_execute_without_errors(tmp_path: Path) -> None:
    """Execute both standalone notebooks without touching the real exports."""
    missing_sources = [str(source) for source, _ in NOTEBOOK_SOURCES if not source.exists()]
    if missing_sources:
        pytest.fail("Jupytext notebook sources not found: " + "; ".join(missing_sources))

    missing = _missing_inputs()
    if missing:
        pytest.skip("Required local source files are unavailable: " + "; ".join(missing))

    output_root = tmp_path / "exports"
    for source, notebook_name in NOTEBOOK_SOURCES:
        input_notebook = tmp_path / notebook_name
        executed_notebook = tmp_path / f"{Path(notebook_name).stem}.executed.ipynb"
        nbformat.write(jupytext.read(str(source)), input_notebook)

        papermill.execute_notebook(
            str(input_notebook),
            str(executed_notebook),
            parameters={
                "OUTPUT_ROOT": str(output_root),
                "TEMPLATE_NOTEBOOK_PATH": str(input_notebook),
            },
            kernel_name="python3",
            cwd=str(CODE_DIR),
            progress_bar=False,
            log_output=False,
        )

        assert executed_notebook.exists()
        executed = nbformat.read(executed_notebook, as_version=4)
        errors = []
        for index, cell in enumerate(executed.cells):
            for output in cell.get("outputs", []):
                if output.output_type == "error":
                    errors.append((index, output.ename, output.evalue))
        assert not errors, f"{notebook_name} contained error outputs: {errors}"

    for name in OUTPUT_NAMES:
        assert (output_root / name).exists(), f"Missing core export: {name}"
    for name in PAX_OUTPUT_NAMES:
        assert (output_root / "analysis-1" / name).exists(), f"Missing Pax output: {name}"
    for name in CAFE_OUTPUT_NAMES:
        assert (output_root / "analysis-cafe" / name).exists(), f"Missing CAFE output: {name}"

    # Both documents reuse the notebook's question headings. Technical rules
    # belong to the guide, while findings and interpretation remain in the report.
    for folder, report_name, guide_name, question_count in (
        ("analysis-1", "ANALYSIS-1", "Pax_Data_and_Methods_Guide", 5),
        ("analysis-cafe", "ANALYSIS-CAFE", "Oakland_County_Data_and_Methods_Guide", 6),
    ):
        report = (output_root / folder / f"{report_name}.md").read_text()
        guide = (output_root / folder / f"{guide_name}.md").read_text()
        headings = re.findall(r"^## [1-6]\. .+$", report, flags=re.MULTILINE)
        assert len(headings) == question_count
        for heading in headings:
            assert guide.count(heading + "\n") == 1
        assert "**Spreadsheet check.**" not in report
        assert "#### Column derivations" in guide
    cafe_report = (output_root / "analysis-cafe" / "ANALYSIS-CAFE.md").read_text()
    cafe_guide = (output_root / "analysis-cafe" / "Oakland_County_Data_and_Methods_Guide.md").read_text()
    assert "operational measure" not in cafe_report
    assert "operational measure" in cafe_guide
    assert "The report's `Other` group combines" not in cafe_report
    assert "The report's `Other` group combines" in cafe_guide

    # A detainer match is not evidence that the arrest occurred at the jail.
    cafe_arrests = pd.read_csv(output_root / "analysis-cafe" / "oakland_arrests.tsv", sep="\t")
    included = cafe_arrests.loc[cafe_arrests["journey_status"].eq("Included")]
    named_jail = included["event_landmark"].fillna("").str.upper().str.contains("OAKLAND COUNTY JAIL")
    pd.testing.assert_series_equal(
        included["start_location"].eq("Oakland County Jail"), named_jail, check_names=False,
    )
    assert not included["entry_location"].str.contains("Non-Jail|Detainer", regex=True).any()
    assert included["journey_outcome"].notna().all()
    report = (output_root / "analysis-cafe" / "ANALYSIS-CAFE.md").read_text()
    assert f'| **Total** | **{len(included):,}** |' in report
