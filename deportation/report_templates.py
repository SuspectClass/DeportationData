"""Render tagged Markdown templates from the notebook being executed."""

from __future__ import annotations

import re
from pathlib import Path
from string import Formatter
from typing import Mapping, cast

import nbformat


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


# The template's guide rendering (`render_tagged_markdown_cells` in the template's
# `report_templates.py` at 2b60bbf), copied under another name because the function of that
# name above (sections ordered by a numeric tag prefix) is still used by two notebooks.
# Replace both with the template's file once every notebook uses `data-guide:<name>` tags.
_ROOT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LOOKUPS = re.compile(r"(\.[A-Za-z][A-Za-z0-9_]*|\[[^\]]*\])*")  # .attribute (no leading underscore) or [index]
_SECTION_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")


def _check_placeholders(template: str, values: Mapping[str, object], label: str) -> None:
    try:
        fields = list(Formatter().parse(template))
    except ValueError as error:  # unbalanced braces and similar
        raise ValueError(f"{label}: malformed placeholder ({error})") from error
    for _, field, spec, _ in fields:
        if field is None:
            continue
        root = _ROOT.match(field)
        if root is None or root.group() not in values or not _LOOKUPS.fullmatch(field[root.end():]):
            raise ValueError(f"{label}: missing or unsupported placeholder {field!r}")
        if spec:  # replacement fields can nest inside a format specification
            _check_placeholders(spec, values, label)


def render(template: str, values: Mapping[str, object], label: str) -> str:
    """Format ``template`` with ``values``, checking every placeholder first."""
    _check_placeholders(template, values, label)
    try:
        return Formatter().vformat(template, (), values)
    except (KeyError, AttributeError, IndexError, TypeError, ValueError) as error:
        raise ValueError(f"{label}: could not render ({type(error).__name__}: {error})") from error


def _named_tags(cell, prefix: str) -> list[str]:
    return [tag.split(":", 1)[1] for tag in cell.metadata.get("tags", []) if tag.startswith(f"{prefix}:")]


def render_guide_sections(tag_prefix: str, values: Mapping[str, object], *,
                          notebook_path: str | Path,
                          slot_prefix: str = "guide-slot") -> list[tuple[str, str]]:
    """Render the Markdown cells tagged ``<tag_prefix>:<name>`` as guide sections.

    Returns (section name, rendered Markdown) in notebook order, so a section sits beside
    the analysis it documents. A Markdown cell tagged ``<slot_prefix>:<name>`` places the
    section of that name there instead of where its own cell is. Names are unique; a slot
    with no section fails. Uses the restricted placeholder contract.
    """
    cells = nbformat.read(notebook_path, as_version=4).cells
    sections: dict[str, str] = {}
    slots: set[str] = set()
    layout: list[tuple[str, str]] = []  # ("section" | "slot", name), in notebook order
    for cell in cells:
        for kind, prefix in (("section", tag_prefix), ("slot", slot_prefix)):
            tags = _named_tags(cell, prefix)
            if not tags:
                continue
            if len(tags) != 1 or cell.cell_type != "markdown" or not _SECTION_NAME.fullmatch(tags[0]):
                raise ValueError(f"Expected one {prefix}:<name> tag on a Markdown cell, with a name like 'inputs'")
            name = tags[0]
            if kind == "section":
                if name in sections:
                    raise ValueError(f"Duplicate guide section: {name}")
                sections[name] = render(cell.source, values, f"Guide {tag_prefix}:{name}")
            else:
                if name in slots:
                    raise ValueError(f"Duplicate guide slot: {name}")
                slots.add(name)
            layout.append((kind, name))
    if not sections:
        raise ValueError(f"No guide sections tagged {tag_prefix!r}")
    if unmatched := sorted(slots - set(sections)):
        raise ValueError(f"Guide slots with no section: {unmatched}")
    return [(name, sections[name]) for kind, name in layout if (kind == "slot") == (name in slots)]
