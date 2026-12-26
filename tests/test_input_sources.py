"""`input_sources.csv`: where each input came from, checked against what a run read."""
import pytest

from deportation import input_sources
from deportation.input_sources import COLUMNS
from deportation.run_manifest import file_digest, read_manifest, write_manifest


def sources_path(root):
    (root / "data").mkdir(exist_ok=True)
    return root / "data" / "input_sources.csv"


def write_rows(root, *rows):
    sources_path(root).write_text("\n".join([",".join(COLUMNS), *rows]) + "\n")


def row(name="parquet/a.parquet", digest="a" * 64, captured="2026-09-19T15:55:47+00:00", kind="", url="https://example.org/a"):
    values = {"source_file": name, "type": kind, "title": "A file", "publisher": "A publisher", "description": "What it is",
              "release": "Aug 2026", "download_url": url, "landing_url": "https://example.org", "captured_utc": captured,
              "capture_basis": "downloaded by hand", "processing": "", "license": "Public", "notes": "a note", "sha256": digest}
    assert list(values) == COLUMNS  # one value for every known column, in order
    return ",".join(values.values())


def test_the_rows_for_the_inputs_a_run_read_are_returned_and_other_rows_are_ignored(tmp_path):
    write_rows(tmp_path, row(), row("data/b.csv", "b" * 64))
    rows = input_sources.describe(tmp_path, {"parquet/a.parquet": "a" * 64})
    assert [r["source_file"] for r in rows] == ["parquet/a.parquet"] and rows[0]["release"] == "Aug 2026"


def test_the_manifest_gets_each_inputs_origin_but_not_its_hash_again(tmp_path):
    write_rows(tmp_path, row())
    out = tmp_path / "exports"
    out.mkdir()
    write_manifest(out, {"status": "complete", "inputs": {"parquet/a.parquet": "a" * 64}})
    input_sources.record(out, input_sources.describe(tmp_path, {"parquet/a.parquet": "a" * 64}))
    manifest = read_manifest(out)
    assert manifest["status"] == "complete" and manifest["inputs"] == {"parquet/a.parquet": "a" * 64}
    assert manifest["input_sources"] == {"parquet/a.parquet": {
        "type": "stored", "title": "A file", "publisher": "A publisher", "description": "What it is", "release": "Aug 2026",
        "download_url": "https://example.org/a", "landing_url": "https://example.org",
        "captured_utc": "2026-09-19T15:55:47+00:00", "capture_basis": "downloaded by hand", "processing": "",
        "license": "Public", "notes": "a note"}}


def test_recording_without_a_manifest_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="no manifest"):
        input_sources.record(tmp_path, [])


@pytest.mark.parametrize("rows, recorded, text", [
    (None, {"parquet/a.parquet": "a" * 64}, "is missing"),
    ([row()], {"parquet/other.parquet": "a" * 64}, "has no row for parquet/other.parquet"),
    ([row(digest="c" * 64)], {"parquet/a.parquet": "a" * 64}, "is not the file data/input_sources.csv describes"),
    ([row(digest="")], {"parquet/a.parquet": "a" * 64}, "no hash"),
    ([row(), row()], {"parquet/a.parquet": "a" * 64}, "two rows for parquet/a.parquet"),
    ([row(captured="2026-09-19T15:55:47")], {"parquet/a.parquet": "a" * 64}, "needs an offset"),
    ([row().replace("downloaded by hand", "")], {"parquet/a.parquet": "a" * 64}, "has no capture_basis"),
    ([row(captured="last Tuesday")], {"parquet/a.parquet": "a" * 64}, "not an ISO 8601 time"),
])
def test_problems_are_refused_with_what_to_do(tmp_path, rows, recorded, text):
    if rows is not None:
        write_rows(tmp_path, *rows)
    with pytest.raises(ValueError, match=text):
        input_sources.describe(tmp_path, recorded)


def test_a_link_needs_an_https_download_url_and_other_types_are_refused(tmp_path):
    recorded = {"parquet/a.parquet": "a" * 64}
    write_rows(tmp_path, row(kind="link"))
    assert input_sources.describe(tmp_path, recorded)[0]["type"] == "link"
    write_rows(tmp_path, row(kind="link", url=""))
    with pytest.raises(ValueError, match="is a link, so its download_url must be an https"):
        input_sources.describe(tmp_path, recorded)
    write_rows(tmp_path, row(kind="link", url="http://example.org/a"))
    with pytest.raises(ValueError, match="must be an https"):
        input_sources.describe(tmp_path, recorded)
    write_rows(tmp_path, row(kind="symlink"))
    with pytest.raises(ValueError, match="use stored or link"):
        input_sources.describe(tmp_path, recorded)


def test_a_missing_required_column_is_refused(tmp_path):
    sources_path(tmp_path).write_text("source_file,url\nx,y\n")
    with pytest.raises(ValueError, match="lacks the required column.*capture_basis, sha256"):
        input_sources.load(tmp_path)


def test_optional_columns_may_be_missing_and_unknown_ones_are_ignored_in_any_order(tmp_path):
    sources_path(tmp_path).write_text("sha256,my_own_column,capture_basis,source_file\n" + "a" * 64 + ",x,by hand,data/a.csv\n")
    rows = input_sources.load(tmp_path)
    assert rows["data/a.csv"]["release"] == "" and "my_own_column" not in rows["data/a.csv"]
    assert input_sources.describe(tmp_path, {"data/a.csv": "a" * 64})[0]["capture_basis"] == "by hand"


@pytest.mark.parametrize("header", ["Capture_Basis", "download url", "sha256 ", "landing-url", "notess", "Type", "typ"])
def test_a_misspelled_column_is_refused_rather_than_ignored(tmp_path, header):
    sources_path(tmp_path).write_text(f"source_file,capture_basis,sha256,{header}\nx,y,z,w\n")
    with pytest.raises(ValueError, match="looks like a misspelling"):
        input_sources.load(tmp_path)


def test_blank_download_details_are_allowed_for_a_file_made_by_hand(tmp_path):
    sources_path(tmp_path).write_text("source_file,capture_basis,sha256\ndata/b.csv,made by hand," + "b" * 64 + "\n")  # only the required columns
    assert input_sources.describe(tmp_path, {"data/b.csv": "b" * 64})[0]["download_url"] == ""


def test_the_table_is_listed_among_the_inputs_with_its_hash_and_needs_a_manifest(tmp_path):
    write_rows(tmp_path, row())
    out = tmp_path / "exports"
    out.mkdir()
    write_manifest(out, {"status": "unsealed", "inputs": {"parquet/a.parquet": "a" * 64}})
    input_sources.add_to_inputs(out, tmp_path)
    assert read_manifest(out)["inputs"] == {"parquet/a.parquet": "a" * 64,
                                            "data/input_sources.csv": file_digest(sources_path(tmp_path))}
    with pytest.raises(RuntimeError, match="no manifest"):
        input_sources.add_to_inputs(tmp_path / "nowhere", tmp_path)
