"""Compare what is in a publication location, as it stands, with a report's exports.

A location that holds hand-made files has no `manifest.json` or `publication.json`, so neither `publications pull` nor
the snapshot comparison can read it. This downloads such a folder as it is and lays both sides out as the captures
the snapshot tool compares, so its review (`review.html`) shows what a publish would change.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .baseline_runner import BaselineRunner
from .project_snapshot import ProjectSnapshotAdapter
from .storage.base import Storage

SEALS = ("manifest.json", "publication.json")  # a publish adds these; they are not part of the comparison


def download(storage: Storage, destination: Path) -> tuple[list[str], list[str]]:
    """Every file in the folder, written as found under `destination` (nothing is written to the folder).

    Returns the files downloaded and the paths of native Google documents, which Drive gives no checksum and no file
    content (they can only be exported), so they are not downloaded.
    """
    destination.mkdir(parents=True, exist_ok=True)  # an empty folder, or one of only Google documents, still has a download
    names, skipped = [], []
    for entry in storage.entries():
        if not entry.hashes:
            skipped.append(entry.path)
            continue
        target = destination / entry.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(storage.read(entry.path))
        names.append(entry.path)
    return sorted(names), sorted(skipped)


def as_capture(files: Path, report: str, capture: Path) -> Path:
    """Lay a folder of report files out as a capture of `report`, without the files a publish adds."""
    shutil.copytree(files, capture / report / "default" / "exports", ignore=shutil.ignore_patterns(*SEALS))
    (capture / "manifest.json").write_text(json.dumps({"runs": {f"{report}/default": {}}}))
    return capture


def review(root: Path, config: str, baseline: Path, candidate: Path, html: Path) -> dict:
    """The snapshot tool's comparison of `baseline` (the location) with `candidate` (the exports), and its HTML review.

    These are the core functions the adapter's `compare` and `html_report` call, without the adapter's `verify` of
    each side's saved evidence: neither side here is a capture, only files laid out like one.
    """
    adapter = ProjectSnapshotAdapter(root, config, None)
    result: dict = dict(BaselineRunner.compare(adapter, baseline, candidate))
    result["html"] = BaselineRunner.html_report(adapter, baseline, candidate, html, result=result)["html"]
    return result


def summary(result: dict, location_files: int, export_files: int, skipped: list[str] | None = None) -> list[str]:
    """What the comparison found, in words (the baseline is the location, the candidate the exports)."""
    entries = result["entries"]
    only_there = [entry["path"] for entry in entries if entry["status"] == "removed"]
    only_here = [entry["path"] for entry in entries if entry["status"] == "added"]
    changed = [entry["path"] for entry in entries if entry["status"] == "changed"]
    timestamps = len(result["ignored_package_metadata"]) + len(result["equivalent_packages"])
    same = location_files - len(only_there) - len(changed) - timestamps
    lines = [f"{location_files} files in the location, {export_files} in the exports:"
             + (" (the location holds no files to compare; a publish would add all of the exports)" if not location_files else ""),
             f"  identical: {same}; Office files differing only in embedded timestamps: {timestamps}; "
             f"changed: {len(changed)}; only in the location: {len(only_there)}; only in the exports: {len(only_here)}"]
    for title, paths in (("changed", changed), ("only in the location (a publish leaves these, and lists them)", only_there),
                         ("only in the exports (a publish adds these)", only_here)):
        lines += [f"  {title}:", *[f"    {path}" for path in paths]] if paths else []
    if skipped:
        lines += ["  Google documents, not compared (they have no file content; a publish leaves them alone, and refuses "
                  "to overwrite one of the same name):", *[f"    {path}" for path in skipped]]
    return lines
