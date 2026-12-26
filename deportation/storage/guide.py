# Copied from ScottDataNotebookTemplate on 2026-12-21, unchanged apart from this header and `guide_location(config, report_id)`, which also accepts a table of report id -> location (issue #33).
# https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/2b60bbf413791487b421e2c86ce54b7eace69ef5/src/notebook_project/storage/guide.py
"""The publication a guide tells readers to reproduce, found before a run starts.

    [storage]
    guide_location = "drive"    # the location whose publication the guide's reproduce command points at

or, with several reports, one location for each (a report with no entry has no reproduce command):

    [storage.guide_location]
    analysis-1 = "pax"

For a location updated in place (mode `update`), its `publication.json` keeps one address however often it is
pushed to. A location that makes a new folder per push (mode `new`) names the snapshot it will make next, through a
reservation (`reservations.py`). On Google Drive an address exists only once the file does, so
`poe publications reserve` creates an empty one first.
"""

from __future__ import annotations

from pathlib import Path

from . import local
from .base import LocationError
from .locations import Location, load_locations, open_for_pull, open_for_push, open_reserved, storage_value
from .reservations import find, is_unused, require_state_file
from .publication import PUBLICATION


PARAMETER = "REPRODUCE_PUBLICATION"  # the notebook parameter that holds `guide_publication`


def guide_location(config: Path, report_id: str) -> str | None:
    """The name of the location the guide's reproduce command points at, if the report has one.

    A project with several reports gives each its own, as a table keyed by report id (a report with no entry has
    no reproduce command); a plain string names one location for every report, as in the template:

        [storage.guide_location]
        analysis-1 = "pax"
    """
    value = storage_value(config, "guide_location")
    if isinstance(value, dict):
        named = value.get(report_id)
        return None if named is None else str(named)
    return None if value is None else str(value)


def snapshot_publication(config: Path, project_root: Path, report_id: str, location: Location) -> str:
    """The publication of the snapshot a location will make next: the one its reservation holds (see
    `reservations.py`). Refuses if there is none, or a push has used it."""
    advice = (f"{location.name} has no unused reservation for its next snapshot: run "
              f"`poe publications reserve --to {location.name}`, or remove guide_location from [storage]")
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
        raise LocationError(f"[storage] guide_location names {name!r}, which is not defined under [locations]")
    location = locations[name]
    if location.mode == "new":
        return snapshot_publication(config, project_root, report_id, location)
    advice = (f"{name} has no publication or reservation yet: run `poe publications reserve --to {name}`, "
              "or remove guide_location from [storage]")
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
