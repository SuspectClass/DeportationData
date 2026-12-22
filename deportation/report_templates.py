"""Render tagged Markdown templates from the notebook being executed."""

from __future__ import annotations

from pathlib import Path
from string import Formatter
from typing import Mapping, cast


def templates_from_notebook(notebook) -> dict[str, str]:
    """Return the notebook's ``markdown-template:<name>`` cells as {name: source}.

    Same function as the template's, so the template's exporter can use this module until
    ``report_templates.py`` itself is taken.
    """
    templates: dict[str, str] = {}
    for cell in notebook.cells:
        for tag in cell.metadata.get("tags", []):
            if tag.startswith("markdown-template:"):
                name = tag.split(":", 1)[1]
                if not name or name in templates or cell.cell_type != "markdown":
                    raise ValueError(f"Expected unique Markdown template: {name!r}")
                templates[name] = cell.source
    return templates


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


def render_tagged_markdown_cells(
    tag_prefix: str,
    values: Mapping[str, object] | None = None,
    *,
    notebook_path: str | Path,
) -> list[str]:
    """Render Markdown cells tagged ``<tag_prefix>:<order>-<name>``.

    Cells are sorted by their numeric order so guide sections can live beside
    the analysis they describe while exporting as one ordered document.
    """
    notebook_path = Path(notebook_path)
    if notebook_path.suffix != ".ipynb":
        raise ValueError(f"Template source must be an executed notebook: {notebook_path}")
    import nbformat

    notebook = nbformat.read(notebook_path, as_version=4)
    tagged = []
    for cell in notebook.cells:
        tags = [tag for tag in cell.metadata.get("tags", []) if tag.startswith(f"{tag_prefix}:")]
        if not tags:
            continue
        if cell.cell_type != "markdown" or len(tags) != 1:
            raise ValueError(f"Each {tag_prefix!r} tag must identify one Markdown cell")
        order = tags[0].split(":", 1)[1].split("-", 1)[0]
        if not order.isdigit():
            raise ValueError(f"Invalid {tag_prefix!r} tag order: {tags[0]}")
        tagged.append((int(order), tags[0], cell.source))

    if not tagged:
        raise ValueError(f"No Markdown cells tagged with {tag_prefix!r} in {notebook_path}")
    if len({order for order, _, _ in tagged}) != len(tagged):
        raise ValueError(f"Duplicate section order in {tag_prefix!r} tags")
    supplied = dict(values or {})
    rendered = []
    for _, tag, template in sorted(tagged):
        required = {
            field_name
            for _, field_name, _, _ in Formatter().parse(template)
            if field_name is not None
        }
        missing = required.difference(supplied)
        if missing:
            raise KeyError(f"Template {tag!r} is missing values: {sorted(missing)}")
        rendered.append(cast(str, template.format_map(supplied)))
    return rendered
