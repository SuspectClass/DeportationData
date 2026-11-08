"""Render tagged Markdown templates from the notebook being executed."""

from __future__ import annotations

from pathlib import Path
from string import Formatter
from typing import Mapping, cast


def render_markdown_template(
    tag: str,
    values: Mapping[str, object] | None = None,
    *,
    notebook_path: str | Path,
) -> str:
    """Render the unique Markdown cell tagged ``markdown-template:<tag>``.

    ``notebook_path`` is explicit so interactive notebook runs and Papermill
    runs read the exact notebook being executed.
    """
    notebook_path = Path(notebook_path)
    if notebook_path.suffix != ".ipynb":
        raise ValueError(f"Template source must be an executed notebook: {notebook_path}")
    import nbformat

    notebook = nbformat.read(notebook_path, as_version=4)

    target = f"markdown-template:{tag}"
    matches = [
        cell for cell in notebook.cells
        if target in cell.metadata.get("tags", [])
    ]
    if len(matches) != 1 or matches[0].cell_type != "markdown":
        raise ValueError(
            f"Expected one Markdown cell tagged {target!r} in {notebook_path}; "
            f"found {len(matches)}"
        )

    template = matches[0].source
    supplied = dict(values or {})
    required = {
        field_name
        for _, field_name, _, _ in Formatter().parse(template)
        if field_name is not None
    }
    missing = required.difference(supplied)
    if missing:
        raise KeyError(f"Template {target!r} is missing values: {sorted(missing)}")
    return cast(str, template.format_map(supplied))
