"""Each report has one `publish-<name>` task that rebuilds it and pushes it to its own Drive location.

The tasks are only read here (never run: running one deletes the report's exports folder and publishes).
"""
import tomllib
from pathlib import Path

from deportation.config import load_reports

ROOT = Path(__file__).resolve().parent.parent


def publish_tasks() -> dict[str, list[str]]:
    tasks = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["poe"]["tasks"]
    return {name: [step["ref"] for step in task["sequence"]] for name, task in tasks.items() if name.startswith("publish-")}


def test_every_report_has_one_publish_task_that_cleans_runs_and_pushes_that_report():
    reports = {entry.id for entry in load_reports(ROOT, "config/reports.toml")}
    by_report = {}
    for name, steps in publish_tasks().items():
        ids = {step.split("--report ")[1].split()[0] for step in steps}
        assert len(ids) == 1, f"{name} mixes reports: {steps}"
        by_report.setdefault(ids.pop(), []).append((name, steps))
    assert set(by_report) == reports
    for report, found in by_report.items():
        assert len(found) == 1, f"{report} has more than one publish task"
        (name, steps), = found
        assert [step.split()[0] for step in steps] == ["clean-exports", "execute", "publications"], name
        assert "--output-root ../exports" in steps[1] and steps[2].endswith(f"push --to {name.removeprefix('publish-')}"), name


def test_each_report_publishes_to_its_own_location():
    locations = [steps[2].split("--to ")[1] for steps in publish_tasks().values()]
    assert len(locations) == len(set(locations)) == len(load_reports(ROOT, "config/reports.toml"))
