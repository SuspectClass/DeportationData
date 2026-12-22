"""Apply the notebook report exporter to the Macomb report filename layout."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path

import nbformat
from nbconvert import MarkdownExporter
from nbconvert.preprocessors import Preprocessor, TagRemovePreprocessor

from .data_methods_export import finish_docx

REPORT_FIGURE_ALT = {
    "macomb_detainer_requests_by_month.png": "Monthly Macomb County Jail detainer requests",
    "macomb_detainer_disposition_groups.png": "Macomb County Jail detainer disposition groups",
    "macomb_honored_detainers_criminality_by_month.png": "Monthly criminality classifications for requests that resulted in ICE custody",
    "macomb_county_arrests_by_month.png": "Macomb County ICE arrest records by month",
    "macomb_arrests_by_location.png": "ICE arrest records by recorded location in Macomb County",
    "macomb_arrest_detention_journeys_sankey.png": "Macomb County arrest-to-ICE-detention journeys",
}


class _RemoveMarkdownTemplatePreprocessor(Preprocessor):
    """Keep editable Markdown templates in the notebook, not the report."""

    def preprocess(self, nb, resources):
        nb.cells = [
            cell for cell in nb.cells
            if not any(
                tag.startswith("markdown-template:")
                for tag in cell.get("metadata", {}).get("tags", [])
            )
        ]
        return nb, resources


class _TableParser(HTMLParser):
    """Read the simple row, cell, and caption structure emitted by Styler."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.caption = ""
        self._row = None
        self._cell = None
        self._in_caption = False

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "tr":
            self._row = []
        elif tag in {"th", "td"} and self._row is not None:
            self._cell = []
        elif tag == "caption":
            self._in_caption = True
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {"th", "td"} and self._cell is not None and self._row is not None:
            self._row.append("".join(self._cell))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None
        elif tag == "caption":
            self._in_caption = False

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)
        elif self._in_caption:
            self.caption += data


def _html_table_to_markdown(table_html):
    parser = _TableParser()
    parser.feed(table_html)
    if not parser.rows:
        return table_html
    width = max(map(len, parser.rows))
    rows = [row + [""] * (width - len(row)) for row in parser.rows]

    def cell(value):
        return re.sub(r"\s+", " ", value).strip().replace("|", r"\|")

    header, *body = rows
    lines = [
        "| " + " | ".join(cell(value) for value in header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in body)
    if parser.caption.strip():
        lines.append(": " + re.sub(r"\s+", " ", parser.caption).strip())
    return "\n".join(lines)


def _write_report(notebook_path, output_dir):
    """Write a portable Markdown report and make the DOCX from that Markdown."""
    notebook_path = Path(notebook_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    exporter = MarkdownExporter()
    exporter.exclude_input = True
    remove_internal_cells = TagRemovePreprocessor()
    remove_internal_cells.remove_cell_tags = {"report_internal"}
    exporter.register_preprocessor(remove_internal_cells, enabled=True)
    exporter.register_preprocessor(_RemoveMarkdownTemplatePreprocessor(), enabled=True)
    notebook = nbformat.read(notebook_path, as_version=4)
    markdown, resources = exporter.from_notebook_node(notebook)

    media_dir_name = "Novi_Flock_Analysis_files"
    media_dir = output_dir / media_dir_name
    media_dir.mkdir(parents=True, exist_ok=True)
    for name, data in resources.get("outputs", {}).items():
        (media_dir / Path(name).name).write_bytes(data)

    # Notebook plot outputs use the generic alt text "png". Since each chart
    # already carries its own figure title, make the image decorative here so
    # Pandoc does not turn "png" into a visible figure caption in Word.
    markdown = re.sub(
        r"!\[png\]\(([^)]+)\)",
        lambda match: f"![]({media_dir_name}/{Path(match.group(1)).name})",
        markdown,
    )
    # HTML table styling is notebook-specific and otherwise bloats the Markdown.
    markdown = re.sub(r"(?is)<style\b[^>]*>.*?</style\s*>", "", markdown)
    # Convert rendered Styler tables to pipe tables so Markdown readers show
    # them natively and Pandoc creates real, captioned Word tables.
    markdown = re.sub(
        r"(?is)<table\b[^>]*>.*?</table\s*>",
        lambda match: _html_table_to_markdown(match.group(0)),
        markdown,
    )

    markdown_path = output_dir / "Novi_Flock_Analysis.md"
    markdown_path.write_text(markdown, encoding="utf-8")
    docx_path = output_dir / "Novi_Flock_Analysis.docx"
    pandoc = shutil.which("pandoc")
    if pandoc is None:
        raise RuntimeError("Pandoc is required to create Novi_Flock_Analysis.docx.")
    subprocess.run(
        [
            pandoc,
            str(markdown_path),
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
    return markdown_path, docx_path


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
        rendered_markdown_path, _ = _write_report(sanitized_notebook_path, temporary_dir)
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
