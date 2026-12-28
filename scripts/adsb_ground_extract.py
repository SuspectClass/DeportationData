"""Extract the ADS-B ground rows at Willow Run (KYIP) for the days the visit table covers.

Source: flight tracks derived from ADS-B position traces, published by Root Geospatial on Source Cooperative
(https://source.coop/root-geospatial/flight-tracks) from the adsb.lol historical data archive
(https://www.adsb.lol/docs/open-data/historical). Both are made available under the Open Database License (ODbL) 1.0,
https://opendatacommons.org/licenses/odbl/1-0/. The extract is a small part of that database and is published
under the same license: "Contains information from adsb.lol and the AeroWhere flight tracks of Root Geospatial, which are made
available under the Open Database License (ODbL)".

One file per UTC day is read remotely with DuckDB (only the columns and rows needed are fetched; nothing is downloaded to disk).
A row is kept when the track starts on the ground (at most 100 ft above ground level) within 0.04 degrees of the field.

    poetry run python scripts/adsb_ground_extract.py --days-from ../data/yip/yip_observer_log_2026-10-01_to_2026-12-20.csv \\
        --output ../data/yip/kyip_adsb_ground_rows.csv

To cover more days, name them and run it again with the same --output: the days already in the file are left as they are and only
the new days are fetched and added (`--days 2027-01-05 2027-01-06`, or `--days-from` another file with a `date` column). The
file is then a different file (new SHA-256), so update its row in `data/input_sources.csv` and publish the data again as usual
(`poe data push`). The report reads the whole file and uses the days its visits fall on.
"""

import argparse
import csv
import sys
from pathlib import Path

import duckdb

LAT, LON, BOX_DEGREES, MAX_START_HEIGHT_FT = 42.2379, -83.5304, 0.04, 100
COLUMNS = ["utc_date", "icao", "tail", "aircraft_type", "description", "start_utc", "end_utc", "start_height_agl_ft", "end_height_agl_ft"]


def day_url(day: str) -> str:
    year, month, date = day.split("-")
    return f"https://data.source.coop/root-geospatial/flight-tracks/quadkey_z8=03022320/year={year}/month={int(month)}/day={int(date)}/flights-{day}.parquet"


def ground_rows(connection: duckdb.DuckDBPyConnection, day: str) -> list[list[str]]:
    query = f"""SELECT icao, upper(r), aircraft_type, "desc", strftime(start_t, '%Y-%m-%d %H:%M:%S'),
                       strftime(end_t AT TIME ZONE 'UTC', '%Y-%m-%d %H:%M:%S'), start_height_agl_ft, end_height_agl_ft
                FROM read_parquet('{day_url(day)}')
                WHERE start_height_agl_ft <= {MAX_START_HEIGHT_FT}
                  AND abs(geometry[1].x - ({LON})) < {BOX_DEGREES} AND abs(geometry[1].y - {LAT}) < {BOX_DEGREES}
                ORDER BY start_t, icao"""
    return [[day] + ["" if value is None else str(value) for value in row] for row in connection.execute(query).fetchall()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", nargs="*", default=[], help="UTC days to add, as YYYY-MM-DD")
    parser.add_argument("--days-from", type=Path, help="a CSV with a `date` column; its days are added")
    parser.add_argument("--output", required=True, type=Path, help="the extract; days already in it are kept as they are")
    args = parser.parse_args()
    days = set(args.days)
    if args.days_from:
        with args.days_from.open(newline="") as stream:
            days |= {row["date"] for row in csv.DictReader(stream)}
    existing: list[list[str]] = []
    if args.output.exists():
        with args.output.open(newline="") as stream:
            reader = csv.reader(stream)
            if next(reader) != COLUMNS:
                print(f"{args.output} does not have the expected columns", file=sys.stderr)
                return 1
            existing = list(reader)
    have = {row[0] for row in existing}
    todo = sorted(days - have)
    connection = duckdb.connect()
    connection.execute("INSTALL httpfs; LOAD httpfs; SET TimeZone='UTC'")
    new_rows: list[list[str]] = []
    for day in todo:
        rows = ground_rows(connection, day)
        new_rows += rows
        print(f"{day}: {len(rows)} ground rows", flush=True)
    merged = sorted(existing + new_rows, key=lambda row: (row[0], row[5], row[1]))
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(merged)
    print(f"days added: {len(todo)}; days already present: {len(days & have)}; rows in {args.output}: {len(merged)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
