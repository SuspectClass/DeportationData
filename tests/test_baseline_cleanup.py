"""Retention checks for destructive snapshot cleanup."""

import json
from pathlib import Path

import pytest

from deportation.baseline_adapter import DeportationBaselineAdapter


class LocalRunner(DeportationBaselineAdapter):
    def __init__(self, root):
        self.root = root

    @property
    def baseline_root(self):
        return self.root


def capture(root, index):
    path = root / f"snapshot-{index}"
    path.mkdir()
    (path / "manifest.json").write_text(json.dumps({
        "captured_at_utc": f"2026-11-{index + 1:02}T00:00:00+00:00",
    }))
    (path / "executed.ipynb").write_text("notebook")
    return path


def test_cleanup_retains_latest_five_and_pointer_targets(tmp_path):
    snapshots = [capture(tmp_path, i) for i in range(10)]
    for name, index in ((".current", 0), (".latest", 1), ("current", 2)):
        (tmp_path / name).symlink_to(snapshots[index].name)
    unrelated = tmp_path / "unfinished"
    unrelated.mkdir()
    (tmp_path / "review.html").write_text("review")
    outside = tmp_path.parent / f"{tmp_path.name}-external"
    outside.mkdir()
    (tmp_path / "external").symlink_to(outside)
    runner = LocalRunner(tmp_path)
    preview = runner.cleanup(dry_run=True)
    assert {Path(p).name for p in preview["removed"]} == {"snapshot-3", "snapshot-4"}
    assert all(p.exists() for p in snapshots)
    result = runner.cleanup()
    assert result["removed"] == preview["removed"]
    assert all(p.exists() == (i not in (3, 4)) for i, p in enumerate(snapshots))
    assert unrelated.exists() and outside.exists()
    assert (tmp_path / "external").is_symlink()
    assert (tmp_path / "review.html").exists()
    assert runner.cleanup()["removed"] == []


def test_invalid_manifest_aborts_before_deletion(tmp_path):
    snapshots = [capture(tmp_path, i) for i in range(7)]
    (snapshots[-1] / "manifest.json").write_text("invalid")
    with pytest.raises(ValueError):
        LocalRunner(tmp_path).cleanup()
    assert all(p.exists() for p in snapshots)


def test_missing_root_is_noop(tmp_path):
    assert LocalRunner(tmp_path / "missing").cleanup()["removed"] == []
