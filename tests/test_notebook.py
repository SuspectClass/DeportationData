"""Integration test for the main analysis notebook.

The test follows the NoviDems Papermill pattern: it executes the notebook in a
fresh kernel, redirects generated artifacts to a temporary directory, and
fails if any cell raises an exception.
"""

from pathlib import Path

import nbformat
import pytest
import jupytext

papermill = pytest.importorskip("papermill")


CODE_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_SOURCE = CODE_DIR / "deportation_data_analysis.py"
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
)
CAFE_OUTPUT_NAMES = (
    "oakland_detainer_requests.tsv",
    "oakland_arrests.tsv",
    "oakland_detention_stints.tsv",
    "oakland_arrest_detainer_matches.tsv",
    "ANALYSIS-CAFE.md",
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
def test_analysis_notebook_executes_without_errors(tmp_path: Path) -> None:
    """Execute the complete notebook without touching the real exports."""
    if not NOTEBOOK_SOURCE.exists():
        pytest.fail(f"Jupytext notebook source not found: {NOTEBOOK_SOURCE}")

    missing = _missing_inputs()
    if missing:
        pytest.skip("Required local source files are unavailable: " + "; ".join(missing))

    output_root = tmp_path / "exports"
    input_notebook = tmp_path / "deportation_data_analysis.ipynb"
    executed_notebook = tmp_path / "deportation_data_analysis.executed.ipynb"
    nbformat.write(jupytext.read(str(NOTEBOOK_SOURCE)), input_notebook)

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
    assert not errors, f"Notebook contained error outputs: {errors}"

    for name in OUTPUT_NAMES:
        assert (output_root / name).exists(), f"Missing core export: {name}"
    for name in PAX_OUTPUT_NAMES:
        assert (output_root / "analysis-1" / name).exists(), f"Missing Pax output: {name}"
    for name in CAFE_OUTPUT_NAMES:
        assert (output_root / "analysis-cafe" / name).exists(), f"Missing CAFE output: {name}"
