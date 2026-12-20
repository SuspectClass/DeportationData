"""Fetch OpenSky arrivals and departures at Willow Run (KYIP) for every flight day in the HRF extract.

Usage::

    OPENSKY_CREDENTIALS=/path/to/credentials.json python scripts/fetch_opensky_flights.py

Resumable: days already in the cache are skipped, and the script stops cleanly when the daily credit
allowance runs low. Run it again after the allowance resets. Output goes to ``data/yip/opensky/``.
"""

from __future__ import annotations

import datetime as dt
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deportation.opensky import OpenSkyClient, fetch_airport_days  # noqa: E402

DATA_DIR = ROOT.parent / "data" / "yip"
CACHE_DIR = DATA_DIR / "opensky"
AIRPORT = "KYIP"


def flight_days() -> list[dt.date]:
    segments = pd.read_csv(DATA_DIR / "yip_outbound_route_segments_by_day_2026.csv", parse_dates=["date"])
    return sorted({d.date() for d in segments["date"]})


def main() -> int:
    credentials = os.environ.get("OPENSKY_CREDENTIALS")
    if not credentials:
        print("Set OPENSKY_CREDENTIALS to the path of your credentials.json", file=sys.stderr)
        return 2
    days = flight_days()
    print(f"{len(days)} flight days in the extract; cache: {CACHE_DIR}")
    fetched, skipped = fetch_airport_days(OpenSkyClient(credentials), AIRPORT, days, CACHE_DIR)
    print(f"Fetched {fetched} files, skipped {skipped} already cached.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
