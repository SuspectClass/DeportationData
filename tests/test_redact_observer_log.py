"""The observer-log redaction keeps only visit facts: no names, no notes, no non-visits."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("redact_observer_log", Path(__file__).parent.parent / "scripts" / "redact_observer_log.py")
assert _spec and _spec.loader
redact_observer_log = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(redact_observer_log)

RAW = (
    "title row\n\n"
    "Day\tDate\tSign up here\tObservation made?\tFlight\tarr\tdep\tFrom\tTo\tnotes\n"
    "Mon\t11/6\tVolunteer Name\tyes\tN804TJ\t2:38 PM\t3:59 PM\tBED\tICT\ta private note\n"
    "Tue\t11/20/2026\tVolunteer Name\tyes\tno plane\t\t\t\t\t\n"
    "Thu\t12/8\tVolunteer Name\tyes\tN464AW (AWI 7181)\t10:54 AM\t11:50\tAEX\tAEX\t\n"
    "Fri\t12/18\tVolunteer Name\tyes\tN595BP\t12:40 PM\tafter 2:15pm\tAEX\tAEX\t\n"
)


def test_redaction_keeps_visits_only(tmp_path):
    raw = tmp_path / "raw.tsv"
    raw.write_text(RAW)
    rows, skipped = redact_observer_log.clean(raw)
    assert [r["tail"] for r in rows] == ["N804TJ", "N464AW", "N595BP"]  # "no plane" is skipped, the tail note is dropped
    assert rows[0] == {"date": "2026-11-06", "tail": "N804TJ", "arr_local_hour": "14.633333333333333", "dep_local_hour": "15.983333333333333",
                       "from_airport": "BED", "to_airport": "ICT"}
    assert rows[1]["dep_local_hour"] == "11.833333333333334"  # 24-hour style time
    assert skipped == 1
    assert rows[2]["dep_local_hour"] == ""  # "after 2:15pm" is not a clock time
    assert "Volunteer" not in str(rows) and "private" not in str(rows)
