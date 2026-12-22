"""Tests for tagged Markdown templates used by the report notebooks."""

import nbformat
import pytest

from deportation.report_templates import render_markdown_template


def write_notebook(tmp_path, cells):
    notebook = nbformat.v4.new_notebook(cells=cells)
    path = tmp_path / "templates.ipynb"
    nbformat.write(notebook, path)
    return path


def markdown_template(source, tag="markdown-template:example"):
    return nbformat.v4.new_markdown_cell(source, metadata={"tags": [tag]})


def test_render_markdown_template_substitutes_values(tmp_path):
    notebook_path = write_notebook(
        tmp_path,
        [markdown_template("Hello **{name}**: {count} records.")],
    )

    result = render_markdown_template(
        "example", {"name": "Oakland", "count": 3}, notebook_path=notebook_path
    )

    assert result == "Hello **Oakland**: 3 records."


def test_render_markdown_template_fails_for_missing_value(tmp_path):
    notebook_path = write_notebook(
        tmp_path, [markdown_template("Hello {name}.")]
    )

    with pytest.raises(KeyError, match="missing values:.*name"):
        render_markdown_template("example", {}, notebook_path=notebook_path)


def test_render_markdown_template_fails_for_missing_tag(tmp_path):
    notebook_path = write_notebook(
        tmp_path, [markdown_template("Hello {name}.", tag="markdown-template:other")]
    )

    with pytest.raises(ValueError, match="Expected one Markdown cell.*found 0"):
        render_markdown_template(
            "example", {"name": "Oakland"}, notebook_path=notebook_path
        )


def test_render_markdown_template_fails_for_duplicate_tag(tmp_path):
    notebook_path = write_notebook(
        tmp_path,
        [markdown_template("First {name}."), markdown_template("Second {name}.")],
    )

    with pytest.raises(ValueError, match="Expected one Markdown cell.*found 2"):
        render_markdown_template(
            "example", {"name": "Oakland"}, notebook_path=notebook_path
        )


def test_templates_from_notebook_returns_unique_markdown_templates():
    from deportation.report_templates import templates_from_notebook

    notebook = nbformat.v4.new_notebook(cells=[
        markdown_template("One", "markdown-template:a"),
        markdown_template("Two", "markdown-template:b"),
    ])
    assert templates_from_notebook(notebook) == {"a": "One", "b": "Two"}
    notebook.cells.append(markdown_template("Again", "markdown-template:a"))
    with pytest.raises(ValueError, match="unique"):
        templates_from_notebook(notebook)


def test_render_tagged_markdown_cells_follow_notebook_order_and_place_slots(tmp_path):
    from deportation.report_templates import render_tagged_markdown_cells

    def guide(name, source, prefix="data-guide"):
        return nbformat.v4.new_markdown_cell(source, metadata={"tags": [f"{prefix}:{name}"]})

    notebook_path = write_notebook(tmp_path, [
        guide("second", "Second {count:,}"), guide("first", "First"), guide("late", "Late", "guide-slot"),
        guide("late", "Placed after first", "data-guide"),
    ])
    sections = render_tagged_markdown_cells("data-guide", {"count": 1234}, notebook_path=notebook_path)
    assert [name for name, _ in sections] == ["second", "first", "late"]
    assert sections[0][1] == "Second 1,234"


def test_render_tagged_markdown_cells_reject_duplicates_and_unsupported_placeholders(tmp_path):
    from deportation.report_templates import render_tagged_markdown_cells

    cell = lambda name, source: nbformat.v4.new_markdown_cell(source, metadata={"tags": [f"data-guide:{name}"]})  # noqa: E731
    with pytest.raises(ValueError, match="Duplicate guide section"):
        render_tagged_markdown_cells("data-guide", {}, notebook_path=write_notebook(tmp_path, [cell("a", "x"), cell("a", "y")]))
    with pytest.raises(ValueError, match="unsupported placeholder"):
        render_tagged_markdown_cells("data-guide", {"x": 1}, notebook_path=write_notebook(tmp_path, [cell("a", "{x.__class__}")]))
