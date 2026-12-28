"""Redact the CSC ICE Watch observer log for Willow Run into the table the visit ledger is built from.

The raw log is a spreadsheet export that has the volunteers' names (the sign-up column) and free-text notes. Following the
project's redaction pattern, the raw file is kept as received in `../unredacted-data/willow-run/` (a folder marked
`.unredacted`, so nothing in it is published or read by a report) and this script writes a redacted copy into `../data/`.

The policy is by field: only the columns that describe an aircraft visit are kept (date, flight, arrival, departure, from, to),
and nothing is kept from the sign-up, observation and notes columns. A note written after the tail in the flight cell, such
as "N464AW (AWI 7181)", is dropped. The output is refused if it already exists. Only counts are printed, never the log's text.

    poetry run python scripts/redact_observer_log.py \
        --input "../unredacted-data/willow-run/ICE Flight log - Flight log and sign up.tsv" \
        --output ../data/yip/yip_observer_log_2026-10-01_to_2026-12-20.csv

Other rules: a row needs a tail number ("no plane" rows are skipped); a date without a year is 2026; times are 12-hour
("2:38 PM") or 24-hour ("14:38"); a time that is not a clock time ("after 2:15pm") is left blank.
"""

import argparse
import csv
import re
import sys
from datetime import datetime
from pathlib import Path

KEEP = ("date", "tail", "arr_local_hour", "dep_local_hour", "from_airport", "to_airport")


def local_hour(text: str) -> str:
    """The clock time as hours since midnight (e.g. 14.633333333333333), or "" if the text is not a clock time."""
    match = re.fullmatch(r"(\d{1,2}):(\d{2})\s*([AaPp][Mm])?", text.strip())
    if not match:
        return ""
    hour, minute, suffix = int(match[1]), int(match[2]), match[3]
    if suffix:
        hour = hour % 12 + (12 if suffix.lower() == "pm" else 0)
    return repr(hour + minute / 60)


def log_date(text: str) -> str:
    text = text.strip()
    if re.fullmatch(r"\d{1,2}/\d{1,2}", text):
        text += "/2026"
    return datetime.strptime(text, "%m/%d/%Y").strftime("%Y-%m-%d")


def clean(raw_path: Path) -> tuple[list[dict[str, str]], int]:
    rows = list(csv.reader(raw_path.open(newline=""), delimiter="\t"))
    header_at = next(i for i, row in enumerate(rows) if "Date" in row)
    column = {name: rows[header_at].index(name) for name in ("Date", "Flight", "arr", "dep", "From", "To")}
    cleaned: list[dict[str, str]] = []
    skipped = 0
    for row in rows[header_at + 1:]:
        def cell(name: str) -> str:
            return row[column[name]].strip() if column[name] < len(row) else ""

        tail = re.match(r"N\d+[A-Z]*", cell("Flight"))
        if not tail:
            skipped += 1 if any(part.strip() for part in row) else 0
            continue
        cleaned.append({"date": log_date(cell("Date")), "tail": tail[0], "arr_local_hour": local_hour(cell("arr")),
                        "dep_local_hour": local_hour(cell("dep")), "from_airport": cell("From"), "to_airport": cell("To")})
    return cleaned, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="the raw log (a TSV export), kept in an unredacted folder")
    parser.add_argument("--output", required=True, type=Path, help="the redacted CSV to write; must not exist")
    args = parser.parse_args()
    if args.output.exists():
        print(f"{args.output} exists; it is never overwritten", file=sys.stderr)
        return 1
    rows, skipped = clean(args.input)
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=KEEP, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"rows kept: {len(rows)}; rows skipped (no tail number): {skipped}; output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
