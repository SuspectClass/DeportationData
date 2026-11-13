"""Apply the notebook report exporter to the Macomb report filename layout."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import nbformat

from .data_methods_export import finish_docx
from .report_export import write_report

REPORT_FIGURE_ALT = {
    "macomb_detainer_requests_by_month.png": "Monthly Macomb County Jail detainer requests",
    "macomb_detainer_disposition_groups.png": "Macomb County Jail detainer disposition groups",
    "macomb_honored_detainers_criminality_by_month.png": "Monthly criminality classifications for requests that resulted in ICE custody",
    "macomb_county_arrests_by_month.png": "Macomb County ICE arrest records by month",
    "macomb_arrests_by_location.png": "ICE arrest records by recorded location in Macomb County",
    "macomb_arrest_detention_journeys_sankey.png": "Macomb County arrest-to-ICE-detention journeys",
}


def write_macomb_report(notebook_path: str | Path, output_dir: str | Path) -> tuple[Path, Path]:
    """Render a Macomb notebook to ANALYSIS-MACOMB Markdown and Word files."""
    notebook_path = Path(notebook_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report_stem = "ANALYSIS-MACOMB"
    markdown_path = output_dir / f"{report_stem}.md"
    docx_path = output_dir / f"{report_stem}.docx"

    with tempfile.TemporaryDirectory(prefix=".macomb-report-export-", dir=output_dir) as temporary:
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
                    and output.get("metadata", {}).get("filename") in REPORT_FIGURE_ALT
                )
            ]
        sanitized_notebook_path = temporary_dir / "macomb-report-export-input.ipynb"
        nbformat.write(export_notebook, sanitized_notebook_path)
        rendered_markdown_path, _ = write_report(sanitized_notebook_path, temporary_dir)
        markdown = rendered_markdown_path.read_text(encoding="utf-8")
        for image_name, alt_text in REPORT_FIGURE_ALT.items():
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
            raise RuntimeError("Pandoc is required to create ANALYSIS-MACOMB.docx.")
        markdown_for_docx = re.sub(
            r"!\[[^\]]*\]\((macomb_[^)]+\.png)\)", r"![](\1)", markdown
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
        finish_docx(docx_path, figure_descriptions=REPORT_FIGURE_ALT)

    return markdown_path, docx_path
