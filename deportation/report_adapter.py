"""Project adapter around the library's exporter (`civic_notebook_tools.export`).

It runs the library's exporter into a
temporary folder inside the destination, then lays the files out the way this project's reports
always have been:

- figures are linked by bare file name, with the PNG beside the Markdown (no `media/` folder);
- the Markdown ends with exactly one newline;
- the report files are named from the slug as given (`ANALYSIS-1.md`, upper case allowed);
- the Data and Methods Guide keeps this project's file names (`guide_stem`), when one is given;
- the PNG files keep matplotlib's own `Software` text (the library's figure manager sets it to
  `notebook-report`), so the pictures are byte for byte what this project's reports always had;
- the `tables/` TSV files the exporter writes are left out (they are taken later).

The Word files are the library's, made from its Markdown (the same images and alt text; only the
link text differs from what is written here).
"""

from __future__ import annotations

import base64
import re
import shutil
import struct
import tempfile
import zlib
from copy import deepcopy
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import matplotlib
import nbformat
from civic_notebook_tools.authoring.report_display import MIME
from civic_notebook_tools.export.interactive_report import InteractiveReport
from civic_notebook_tools.export.report import DocumentReport
from civic_notebook_tools.export.report_export import export_notebook

from .config import Registry

_MEDIA_LINK = re.compile(r"\]\(media/([^)/]+)\)")


_TEMPLATE_SOFTWARE = b"Software\x00notebook-report"


def _with_matplotlib_software(png: bytes) -> bytes:
    """``png`` with its `Software` text chunk set to what matplotlib writes by default."""
    software = f"Software\x00Matplotlib version{matplotlib.__version__}, https://matplotlib.org/".encode("latin-1")
    out, position = [png[:8]], 8
    while position < len(png):
        (length,) = struct.unpack(">I", png[position:position + 4])
        kind, data = png[position + 4:position + 8], png[position + 8:position + 8 + length]
        if kind == b"tEXt" and data == _TEMPLATE_SOFTWARE:
            data = software
            out.append(struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data)))
        else:
            out.append(png[position:position + 12 + length])
        position += 12 + length
    return b"".join(out)


def _figures_as_matplotlib_wrote_them(notebook: nbformat.NotebookNode) -> nbformat.NotebookNode:
    notebook = deepcopy(notebook)
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            payload = output.get("data", {}).get(MIME)
            if payload and payload.get("kind") == "figure":
                payload["png"] = base64.b64encode(
                    _with_matplotlib_software(base64.b64decode(payload["png"]))).decode("ascii")
    return notebook


def _replace(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(source, target)  # replaces an existing file of the same name


def export_project_layout(notebook: nbformat.NotebookNode, destination: Path, report: DocumentReport, *,
                          guide_stem: str | None = None, partial: bool = False) -> list[str]:
    """Write ``report``'s files from ``notebook`` into ``destination`` in this project's layout.

    Same contract as the library's ``export_notebook`` (including what ``partial`` returns), plus
    ``guide_stem``: the file name, without extension, for the Data and Methods Guide instead of
    ``<slug>-data-and-methods``.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".report-export-", dir=destination) as name:
        produced = Path(name)
        missing = export_notebook(_figures_as_matplotlib_wrote_them(notebook), produced, report, partial=partial)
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


class ProjectInteractiveReport(InteractiveReport):
    """The library's `InteractiveReport`, writing this project's file layout.

    Created the same way (its constructor is the library's). ``guide_stem`` is passed to
    `write` and `export`, as for `export_project_layout`.
    """

    registry_class = Registry
    _guide_stem: str | None = None  # the `guide_stem` of the `write` or `export` under way

    def export_documents(self, notebook, destination: Path, report: DocumentReport, *, partial: bool) -> list[str]:
        return export_project_layout(notebook, destination, report, guide_stem=self._guide_stem, partial=partial)

    @contextmanager
    def _guide_named(self, guide_stem: str | None) -> Iterator[None]:
        self._guide_stem = guide_stem
        try:
            yield
        finally:
            self._guide_stem = None

    def write(self, report: DocumentReport, destination, *, allow_partial: bool = False,
              guide_stem: str | None = None) -> list[str]:
        with self._guide_named(guide_stem):
            return super().write(report, destination, allow_partial=allow_partial)

    def export(self, report: DocumentReport, *, project_root, allow_partial: bool = False, preview: bool = True,
               guide_stem: str | None = None) -> Path:
        with self._guide_named(guide_stem):
            return super().export(report, project_root=project_root, allow_partial=allow_partial, preview=preview)


__all__ = ["ProjectInteractiveReport", "export_project_layout"]
