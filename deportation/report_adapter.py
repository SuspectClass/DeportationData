"""Project adapter around the template's exporter (`report_export.py`, `interactive_report.py`).

Project-owned; the template files it wraps are unmodified. It runs the template's exporter into a
temporary folder inside the destination, then lays the files out the way this project's reports
always have been:

- figures are linked by bare file name, with the PNG beside the Markdown (no `media/` folder);
- the Markdown ends with exactly one newline;
- the report files are named from the slug as given (`ANALYSIS-1.md`, upper case allowed);
- the Data and Methods Guide keeps this project's file names (`guide_stem`), when one is given;
- the `tables/` TSV files the template writes are left out (they are taken later).

The Word files are the template's, made from its Markdown (the same images and alt text; only the
link text differs from what is written here).
"""

from __future__ import annotations

import re
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import nbformat

from . import interactive_report
from .config import Report
from .report_export import export_notebook

_MEDIA_LINK = re.compile(r"\]\(media/([^)/]+)\)")


def _replace(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(source, target)  # replaces an existing file of the same name


def export_project_layout(notebook: nbformat.NotebookNode, destination: Path, report: Report, *,
                          guide_stem: str | None = None, partial: bool = False) -> list[str]:
    """Write ``report``'s files from ``notebook`` into ``destination`` in this project's layout.

    Same contract as the template's ``export_notebook`` (including what ``partial`` returns), plus
    ``guide_stem``: the file name, without extension, for the Data and Methods Guide instead of
    ``<slug>-data-and-methods``.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".report-export-", dir=destination) as name:
        produced = Path(name)
        missing = export_notebook(notebook, produced, report, partial=partial)
        markdown = (produced / f"{report.slug}.md").read_text(encoding="utf-8")
        markdown = _MEDIA_LINK.sub(r"](\1)", markdown).rstrip() + "\n"
        (produced / f"{report.slug}.md").write_text(markdown, encoding="utf-8")
        for image in sorted((produced / "media").glob("*")):
            _replace(image, destination / image.name)
        for suffix in (".md", ".docx"):
            _replace(produced / f"{report.slug}{suffix}", destination / f"{report.slug}{suffix}")
            guide = produced / f"{report.slug}-data-and-methods{suffix}"
            if guide.is_file():
                _replace(guide, destination / f"{guide_stem or guide.stem}{suffix}")
    return missing


@contextmanager
def _template_exporter_replaced(guide_stem: str | None) -> Iterator[None]:
    """Make the template's `InteractiveReport` call `export_project_layout` for the duration."""
    original = interactive_report.export_notebook

    def export(notebook, destination, report, *, partial=False):
        return export_project_layout(notebook, destination, report, guide_stem=guide_stem, partial=partial)

    interactive_report.export_notebook = export
    try:
        yield
    finally:
        interactive_report.export_notebook = original


class ProjectInteractiveReport(interactive_report.InteractiveReport):
    """The template's `InteractiveReport`, writing this project's file layout.

    Created the same way (its constructor is the template's). ``guide_stem`` is passed to
    `write` and `export`, as for `export_project_layout`.
    """

    def write(self, report: Report, destination, *, allow_partial: bool = False,
              guide_stem: str | None = None) -> list[str]:
        with _template_exporter_replaced(guide_stem):
            return super().write(report, destination, allow_partial=allow_partial)

    def export(self, report: Report, *, project_root, allow_partial: bool = False, preview: bool = True,
               guide_stem: str | None = None) -> Path:
        with _template_exporter_replaced(guide_stem):
            return super().export(report, project_root=project_root, allow_partial=allow_partial, preview=preview)


__all__ = ["ProjectInteractiveReport", "export_project_layout"]
