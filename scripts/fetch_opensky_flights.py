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
BATCH_MIN = 20
TRANSFERS_PATH = ROOT.parent / "exports" / "analysis-willow-run" / "willow_run_daily_transfers.tsv"


def prioritized_flight_days() -> list[dt.date]:
    """Order the extract's flight days so that an interrupted run leaves the most useful sample.

    1. The first of each month, which can be cross-checked against the free ADS-B Exchange samples.
    2. Batch days (BATCH_MIN or more Michigan transfers), largest first, as those are the days the report is about.
    3. Every remaining day, spread across the year (every 7th day first, then the rest) so no season is missing.
    """
    segments = pd.read_csv(DATA_DIR / "yip_outbound_route_segments_by_day_2026.csv", parse_dates=["date"])
    days = sorted({d.date() for d in segments["date"]})
    transfers = pd.read_csv(TRANSFERS_PATH, sep="\t", parse_dates=["date"]).groupby("date")["transfers"].sum()
    by_size = {d.date(): int(n) for d, n in transfers.items()}
    first_of_month = [d for d in days if d.day == 1]
    batch = sorted((d for d in days if by_size.get(d, 0) >= BATCH_MIN and d not in first_of_month),
                   key=lambda d: -by_size[d])
    chosen = set(first_of_month) | set(batch)
    rest = [d for d in days if d not in chosen]
    return first_of_month + batch + rest[::7] + [d for i, d in enumerate(rest) if i % 7]


def main() -> int:
    credentials = os.environ.get("OPENSKY_CREDENTIALS")
    if not credentials:
        print("Set OPENSKY_CREDENTIALS to the path of your credentials.json", file=sys.stderr)
        return 2
    days = prioritized_flight_days()
    print(f"{len(days)} flight days in the extract; cache: {CACHE_DIR}")
    fetched, skipped = fetch_airport_days(OpenSkyClient(credentials), AIRPORT, days, CACHE_DIR)
    print(f"Fetched {fetched} files, skipped {skipped} already cached.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
