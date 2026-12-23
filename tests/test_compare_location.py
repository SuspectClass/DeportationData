"""`compare-location`: what is in a publication location as it stands, compared with a report's exports (fake project)."""
import pytest

from deportation import location_compare
from deportation.config import load_reports, output_directory
from deportation.project_cli import main
from deportation.storage.base import Entry
from tests.test_project_snapshot import project  # noqa: F401  (the fixture)


@pytest.fixture
def folders(project):  # noqa: F811
    """The fake report's exports, and a location folder holding the same files (plus a manifest a publish adds)."""
    root, _ = project
    exports = output_directory(root, load_reports(root)[0])
    for folder in (exports, root / "there"):
        folder.mkdir(parents=True)
        (folder / "ANALYSIS-FAKE.md").write_text("# Fake\nCount: 1\n")
        (folder / "counts.tsv").write_text("Count\n1\n7\n")
    (root / "there" / "manifest.json").write_text("{}")
    return root, exports, root / "there"


def compare(root, source, *args):
    return main(["compare-location", "--project-root", str(root), "--from", str(source), *args])


def test_identical_files_are_reported_as_identical_and_nothing_is_written_to_the_location(folders, capsys):
    root, exports, there = folders
    before = sorted(path.name for path in there.rglob("*"))
    assert compare(root, there, "--report", "analysis-fake", "--dir", str(root / "out")) == 0
    out = capsys.readouterr().out
    assert "identical: 2" in out and "changed: 0" in out and "only in the location: 0" in out
    assert (root / "out" / "review.html").is_file() and (root / "out" / "location" / "manifest.json").is_file()
    assert sorted(path.name for path in there.rglob("*")) == before


def test_changed_and_one_sided_files_are_listed_and_the_review_shows_them(folders, capsys):
    root, exports, there = folders
    (there / "counts.tsv").write_text("Count\n1\n9\n")          # changed
    (there / "by-hand.txt").write_text("a note")               # only in the location
    (exports / "new.tsv").write_text("A\n1\n")                 # only in the exports
    assert compare(root, there, "--report", "analysis-fake", "--dir", str(root / "out")) == 0
    out = capsys.readouterr().out
    assert "changed: 1" in out and "only in the location: 1" in out and "only in the exports: 1" in out
    assert "exports/counts.tsv" in out and "exports/by-hand.txt" in out and "exports/new.tsv" in out
    assert "counts.tsv" in (root / "out" / "review.html").read_text()


def test_a_named_location_supplies_the_report(folders, capsys):
    root, exports, there = folders
    (root / "config" / "reports.local.toml").write_text(f'[locations.mine]\nurl = "{there}"\nreport = "analysis-fake"\n')
    assert main(["compare-location", "--project-root", str(root), "--from", "mine", "--dir", str(root / "out")]) == 0
    assert "identical: 2" in capsys.readouterr().out


@pytest.mark.parametrize("setup, args, text", [
    ("no exports", [], "does not exist; run the report first"),
    ("other report", [], "holds the report 'analysis-other'"),
    ("not empty", ["--dir", "taken"], "is not empty"),
    ("not a folder", [], "is not a folder"),
])
def test_problems_are_refused_before_anything_is_downloaded(folders, capsys, setup, args, text):
    root, exports, there = folders
    source = str(there)
    if setup == "no exports":
        for path in exports.iterdir():
            path.unlink()
        exports.rmdir()
    elif setup == "other report":
        (root / "config" / "reports.local.toml").write_text(f'[locations.mine]\nurl = "{there}"\nreport = "analysis-other"\n')
        source, args = "mine", ["--report", "analysis-fake"]
    elif setup == "not empty":
        (root / "taken").mkdir()
        (root / "taken" / "x").write_text("x")
        args = ["--dir", str(root / "taken")]
    elif setup == "not a folder":
        source = str(root / "nonesuch")
    if "--report" not in args:
        args = [*args, "--report", "analysis-fake"]
    assert compare(root, source, *args) == 2
    assert text in capsys.readouterr().err
    assert not (root / "out").exists()


def test_google_documents_are_skipped_and_listed_not_downloaded(tmp_path, capsys):
    class Folder:
        def __init__(self):
            self.entries = lambda: [Entry("ANALYSIS-MACOMB", 0, {}), Entry("counts.tsv", 4, {"md5": "x"})]
            self.read = lambda path: b"a\n1\n"

    names, skipped = location_compare.download(Folder(), tmp_path / "there")
    assert names == ["counts.tsv"] and skipped == ["ANALYSIS-MACOMB"]
    assert not (tmp_path / "there" / "ANALYSIS-MACOMB").exists()
    lines = location_compare.summary({"entries": [], "ignored_package_metadata": [], "equivalent_packages": []}, 1, 1, skipped)
    assert any("ANALYSIS-MACOMB" in line for line in lines) and any("Google documents, not compared" in line for line in lines)


def test_a_location_with_no_files_to_compare_is_reported_not_a_crash(folders, capsys):
    root, exports, there = folders
    for path in there.iterdir():
        path.unlink()
    assert compare(root, there, "--report", "analysis-fake", "--dir", str(root / "out")) == 0
    out = capsys.readouterr().out
    assert "holds no files to compare" in out and "only in the exports: 2" in out
    assert (root / "out" / "review.html").is_file()
