# Copied from ScottDataNotebookTemplate on 2026-12-21, unchanged apart from this header and `guide_location(config, report_id)`: a report names its own guide location (`guide_location` in its `[[reports]]` entry, which `reports.local.toml` may override; issue #33).
# https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/2b60bbf413791487b421e2c86ce54b7eace69ef5/src/notebook_project/storage/guide.py
"""The publication a guide tells readers to reproduce, found before a run starts.

    [[reports]]
    id = "analysis-1"
    guide_location = "drive"    # the location whose publication the guide's reproduce command points at

`reports.local.toml` may repeat a report's `[[reports]]` entry (by `id`) to change its `guide_location` on this
computer, for example to try a run against a test location. It may change nothing else of a report.

For a location updated in place (mode `update`), its `publication.json` keeps one address however often it is
pushed to. A location that makes a new folder per push (mode `new`) names the snapshot it will make next, through a
reservation (`reservations.py`). On Google Drive an address exists only once the file does, so
`poe publications reserve` creates an empty one first.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from . import local
from .base import LocationError
from .locations import Location, load_locations, local_overrides, open_for_pull, open_for_push, open_reserved, storage_setting
from .reservations import find, is_unused, require_state_file
from .publication import PUBLICATION


PARAMETER = "REPRODUCE_PUBLICATION"  # the notebook parameter that holds `guide_publication`


LOCAL_REPORT_KEYS = {"id", "guide_location"}  # what reports.local.toml may change of a report


def _reports(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("rb") as stream:
        return tomllib.load(stream).get("reports") or []


def guide_location(config: Path, report_id: str) -> str | None:
    """The name of the location the guide's reproduce command points at, if the report has one.

    It is the report's `guide_location` in `config/reports.toml`, unless `config/reports.local.toml` gives that
    report (by id) another; a report with none uses the template's project-wide `[storage] guide_location`, if set. The local file may change nothing else of a report, so a published run is still made
    from what the tracked configuration says.
    """
    tracked = _reports(config)
    known = {entry.get("id") for entry in tracked}
    name = next((entry.get("guide_location") for entry in tracked if entry.get("id") == report_id), None)
    for entry in _reports(local_overrides(config)):
        if unknown := sorted(set(entry) - LOCAL_REPORT_KEYS):
            raise LocationError(f"reports.local.toml may change only {', '.join(sorted(LOCAL_REPORT_KEYS - {'id'}))} of a "
                                f"report, not {', '.join(unknown)} (report {entry.get('id')!r})")
        if entry.get("id") not in known:
            raise LocationError(f"reports.local.toml names report {entry.get('id')!r}, which is not in config/reports.toml")
        if entry["id"] == report_id and entry.get("guide_location") is not None:
            name = entry["guide_location"]
    if name is None:
        name = storage_setting(config, "guide_location")  # the template's project-wide setting, for a report that has none
    return None if name is None else str(name)


def snapshot_publication(config: Path, project_root: Path, report_id: str, location: Location) -> str:
    """The publication of the snapshot a location will make next: the one its reservation holds (see
    `reservations.py`). Refuses if there is none, or a push has used it."""
    advice = (f"{location.name} has no unused reservation for its next snapshot: run "
              f"`poe publications reserve --to {location.name}`, or remove guide_location from the report")
    state = require_state_file(config, project_root)
    reservation = find(state, report_id, location.name)
    if reservation is None or reservation.used or reservation.url != location.url:
        raise LocationError(advice)
    storage, _ = open_reserved(location, project_root, reservation.folder)
    if not is_unused(storage):
        raise LocationError(advice + " (the reserved folder already holds a publication)")
    return reservation.publication


def guide_publication(config: Path, project_root: Path, report_id: str) -> str:
    """What the reproduce script is given to find that location's publication, or "" if the report names none.
    Refuses, before anything long is started, if the address does not exist yet."""
    name = guide_location(config, report_id)
    if name is None:
        return ""
    locations, _ = load_locations(config)
    if name not in locations:
        raise LocationError(f"guide_location of report {report_id!r} names {name!r}, which is not defined under [locations]")
    location = locations[name]
    if location.mode == "new":
        return snapshot_publication(config, project_root, report_id, location)
    advice = (f"{name} has no publication or reservation yet: run `poe publications reserve --to {name}`, "
              "or remove guide_location from the report")
    try:
        storage, _ = open_for_pull(location, project_root, report_id)
    except LocationError as error:
        if local.parse_url(location.url) is None:
            raise LocationError(advice) from error
        storage, _ = open_for_push(location, project_root, report_id)  # a folder on this computer needs no reserving
    entry = storage.stat(PUBLICATION)
    reference = storage.reference(entry.id if entry else PUBLICATION) if entry or not storage.assigns_ids_on_create else None
    if reference is None:
        raise LocationError(advice)
    return reference
