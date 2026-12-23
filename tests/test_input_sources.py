"""`input_sources.csv`: where each input came from, checked against what a run read."""
import pytest

from deportation import input_sources
from deportation.input_sources import COLUMNS


def write_rows(root, *rows):
    (root / "input_sources.csv").write_text("\n".join([",".join(COLUMNS), *rows]) + "\n")


def row(name="parquet/a.parquet", digest="a" * 64, captured="2026-09-19T15:55:47+00:00"):
    return f"{name},Aug 2026,https://example.org/a,https://example.org,{captured},downloaded by hand,{digest}"


def test_the_rows_for_the_inputs_a_run_read_are_returned_and_other_rows_are_ignored(tmp_path):
    write_rows(tmp_path, row(), row("data/b.csv", "b" * 64))
    rows = input_sources.describe(tmp_path, {"parquet/a.parquet": "a" * 64})
    assert [r["source_file"] for r in rows] == ["parquet/a.parquet"] and rows[0]["release"] == "Aug 2026"


def test_the_exports_get_a_tsv_with_the_same_columns(tmp_path):
    write_rows(tmp_path, row())
    out = tmp_path / "exports"
    out.mkdir()
    input_sources.write(out, input_sources.describe(tmp_path, {"parquet/a.parquet": "a" * 64}))
    lines = (out / "input_sources.tsv").read_text().splitlines()
    assert lines[0].split("\t") == COLUMNS and lines[1].split("\t")[0] == "parquet/a.parquet"


@pytest.mark.parametrize("rows, recorded, text", [
    (None, {"parquet/a.parquet": "a" * 64}, "is missing"),
    ([row()], {"parquet/other.parquet": "a" * 64}, "has no row for parquet/other.parquet"),
    ([row(digest="c" * 64)], {"parquet/a.parquet": "a" * 64}, "is not the file input_sources.csv describes"),
    ([row(digest="")], {"parquet/a.parquet": "a" * 64}, "no hash"),
    ([row(), row()], {"parquet/a.parquet": "a" * 64}, "two rows for parquet/a.parquet"),
    ([row(captured="2026-09-19T15:55:47")], {"parquet/a.parquet": "a" * 64}, "needs an offset"),
    ([row(captured="last Tuesday")], {"parquet/a.parquet": "a" * 64}, "not an ISO 8601 time"),
])
def test_problems_are_refused_with_what_to_do(tmp_path, rows, recorded, text):
    if rows is not None:
        write_rows(tmp_path, *rows)
    with pytest.raises(ValueError, match=text):
        input_sources.describe(tmp_path, recorded)


def test_the_wrong_columns_are_refused(tmp_path):
    (tmp_path / "input_sources.csv").write_text("source_file,url\nx,y\n")
    with pytest.raises(ValueError, match="must have exactly the columns"):
        input_sources.load(tmp_path)


def test_blank_download_details_are_allowed_for_a_file_made_by_hand(tmp_path):
    write_rows(tmp_path, "data/b.csv,,,,,made by hand," + "b" * 64)
    assert input_sources.describe(tmp_path, {"data/b.csv": "b" * 64})[0]["download_url"] == ""
