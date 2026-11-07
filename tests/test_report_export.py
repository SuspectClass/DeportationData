"""Tests for deferred Markdown support in the notebook report exporter."""

import nbformat
import pytest

from deportation.report_export import DEFERRED_MARKDOWN_MIME, resolve_deferred_markdown


def deferred_notebook(text='Resolved summary'):
    return nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell('# Executive summary {count}', metadata={
            'tags': ['markdown-template:executive-summary']}),
        nbformat.v4.new_markdown_cell('# Findings'),
        nbformat.v4.new_code_cell('# Final preview', metadata={'tags': ['report_internal']}, outputs=[
            nbformat.v4.new_output('display_data', data={
                'text/markdown': text, DEFERRED_MARKDOWN_MIME: {'executive-summary': text},
            }),
        ]),
    ])


def test_deferred_summary_uses_final_text_at_original_position():
    notebook = deferred_notebook()
    resolve_deferred_markdown(notebook)
    assert notebook.cells[0].source == 'Resolved summary'
    assert 'markdown-template:executive-summary' not in notebook.cells[0].metadata.tags
    assert notebook.cells[1].source == '# Findings'
    # Explicit current values override saved previews during interactive export.
    current_notebook = deferred_notebook()
    resolve_deferred_markdown(current_notebook, {'executive-summary': 'Current summary'})
    assert current_notebook.cells[0].source == 'Current summary'


def test_deferred_commentary_off_clears_old_summary():
    notebook = deferred_notebook()
    resolve_deferred_markdown(notebook)
    commentary_off_notebook = deferred_notebook()
    resolve_deferred_markdown(commentary_off_notebook, {'executive-summary': ''})
    assert commentary_off_notebook.cells[0].source == ''


def test_deferred_summary_requires_finalization_and_unique_slots():
    notebook = deferred_notebook()
    notebook.cells[-1].outputs = []
    with pytest.raises(ValueError, match='run notebook finalization'):
        resolve_deferred_markdown(notebook)
    notebook.cells.append(nbformat.v4.new_markdown_cell('', metadata={
        'tags': ['markdown-template:executive-summary']}))
    with pytest.raises(ValueError, match='unique'):
        resolve_deferred_markdown(notebook, {'executive-summary': 'Resolved'})


def test_deferred_summary_rejects_duplicate_previews():
    notebook = deferred_notebook()
    notebook.cells[-1].outputs *= 2
    with pytest.raises(ValueError, match='Duplicate'):
        resolve_deferred_markdown(notebook)


def test_internal_tag_takes_precedence_over_deferred_slot():
    notebook = deferred_notebook()
    notebook.cells[0].metadata.tags.append('report_internal')
    resolve_deferred_markdown(notebook)
    assert notebook.cells[0].source == '# Executive summary {count}'
