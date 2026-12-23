"""Apply the notebook report exporter to the Novi report filename layout."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import nbformat

from .data_methods_export import finish_docx
# TODO: `write_report` no longer exists; port the reports that use this to the runner contract (see the branch's issue).
from .report_export import write_report  # type: ignore[attr-defined]

NOVI_PD_FIGURE_ALT = {
    "novi_pd_detainer_requests_by_month.png": "Monthly Novi Police Department detainer requests",
    "novi_pd_detainer_disposition_groups.png": "Novi Police Department detainer disposition groups",
    "novi_pd_honored_detainers_criminality_by_month.png": "Monthly criminality classifications for requests that resulted in ICE custody",
    "novi_pd_arrests_by_month.png": "ICE arrest records showing Novi Police Department custody, by month",
    "novi_pd_arrests_by_evidence.png": "ICE arrest records showing Novi Police Department custody, by type of evidence",
    "novi_pd_arrest_detention_journeys_sankey.png": "Novi Police Department custody-to-ICE-detention journeys",
}
NOVI_CITY_FIGURE_ALT = {
    "novi_city_arrests_by_month.png": "Novi ICE arrest records by month",
    "novi_city_arrests_by_landmark_type.png": "ICE arrest records in Novi by recorded landmark type",
    "novi_city_arrest_detention_journeys_sankey.png": "Novi arrest-to-ICE-detention journeys",
}


def write_novi_report(
    notebook_path: str | Path,
    output_dir: str | Path,
    *,
    report_stem: str,
    figure_alt: dict[str, str],
) -> tuple[Path, Path]:
    """Render a Novi notebook to ``report_stem`` Markdown and Word files."""
    notebook_path = Path(notebook_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    markdown_path = output_dir / f"{report_stem}.md"
    docx_path = output_dir / f"{report_stem}.docx"

    with tempfile.TemporaryDirectory(prefix=".novi-report-export-", dir=output_dir) as temporary:
        temporary_dir = Path(temporary)
        export_notebook = nbformat.read(notebook_path, as_version=4)
        for cell in export_notebook.cells:
            if cell.cell_type != "code":
                continue
            # Keep report Markdown and semantic figure outputs, while filtering
            # notebook-only tables, logs, and QA results from the report.
            cell.outputs = [
                output for output in cell.outputs
                if "text/markdown" in output.get("data", {})
                or (
                    "image/png" in output.get("data", {})
                    and output.get("metadata", {}).get("filename") in figure_alt
                )
            ]
        sanitized_notebook_path = temporary_dir / "novi-report-export-input.ipynb"
        nbformat.write(export_notebook, sanitized_notebook_path)
        rendered_markdown_path, _ = write_report(sanitized_notebook_path, temporary_dir)
        markdown = rendered_markdown_path.read_text(encoding="utf-8")
        for image_name, alt_text in figure_alt.items():
            image_link = f"![{alt_text}]({image_name})"
            markdown = markdown.replace(
                f"![](Novi_Flock_Analysis_files/{image_name})",
                image_link,
            )
        markdown = re.sub(r"[ \t]+\n", "\n", markdown)
        markdown = re.sub(r"\n{3,}", "\n\n", markdown).rstrip() + "\n"
        markdown_path.write_text(markdown, encoding="utf-8")
        pandoc = shutil.which("pandoc")
        if pandoc is None:
            raise RuntimeError("Pandoc is required to create the report .docx.")
        figure_names = "|".join(re.escape(name) for name in figure_alt)
        markdown_for_docx = re.sub(
            rf"!\[[^\]]*\]\(({figure_names})\)", r"![](\1)", markdown
        )
        docx_markdown_path = temporary_dir / f"{report_stem}.md"
        docx_markdown_path.write_text(markdown_for_docx, encoding="utf-8")
        subprocess.run(
            [
                pandoc,
                str(docx_markdown_path),
                "--from=markdown+raw_html+pipe_tables+table_captions",
                "--to=docx",
                "--resource-path",
                str(output_dir),
                "--output",
                str(docx_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        finish_docx(docx_path, figure_descriptions=figure_alt)

    return markdown_path, docx_path
