import datetime as dt
import json
from pathlib import Path

import pytest

from deportation.opensky import OpenSkyClient, QuotaExhausted, cache_path, fetch_airport_days, local_day_window


def test_local_day_window_handles_daylight_saving() -> None:
    begin, end = local_day_window(dt.date(2026, 8, 1))
    assert end - begin == 86400
    assert dt.datetime.fromtimestamp(begin, dt.UTC) == dt.datetime(2026, 8, 1, 4, 0, tzinfo=dt.UTC)  # EDT is UTC-4
    begin, end = local_day_window(dt.date(2026, 3, 8))  # spring-forward day is 23 hours long
    assert end - begin == 23 * 3600
    begin, _ = local_day_window(dt.date(2026, 1, 15))
    assert dt.datetime.fromtimestamp(begin, dt.UTC).hour == 5  # EST is UTC-5


class FakeClient(OpenSkyClient):
    def __init__(self, quota: int) -> None:
        self.quota = quota
        self.credits_remaining = quota
        self.calls: list[tuple[str, str, int, int]] = []

    def flights(self, kind: str, airport: str, begin: int, end: int):  # type: ignore[no-untyped-def,override]
        if self.quota <= 0:
            raise QuotaExhausted("none left")
        self.quota -= 1
        self.credits_remaining = self.quota
        self.calls.append((kind, airport, begin, end))
        return [{"icao24": "ab0147", "callsign": "BBQ8266"}]


def test_fetch_caches_and_resumes(tmp_path: Path) -> None:
    days = [dt.date(2026, 8, 1), dt.date(2026, 8, 2)]
    client = FakeClient(quota=3)
    fetched, skipped = fetch_airport_days(client, "KYIP", days, tmp_path, pause_seconds=0, log=lambda _m: None)
    assert (fetched, skipped) == (3, 0)  # stopped at the fourth call
    saved = json.loads(cache_path(tmp_path, "KYIP", days[0], "arrival").read_text())
    assert saved["flights"][0]["callsign"] == "BBQ8266" and saved["date"] == "2026-08-01"
    assert not cache_path(tmp_path, "KYIP", days[1], "departure").exists()

    resumed = FakeClient(quota=10)
    fetched, skipped = fetch_airport_days(resumed, "KYIP", days, tmp_path, pause_seconds=0, log=lambda _m: None)
    assert (fetched, skipped) == (1, 3)
    assert [c[0] for c in resumed.calls] == ["departure"]


def test_client_rejects_unknown_kind(tmp_path: Path) -> None:
    credentials = tmp_path / "c.json"
    credentials.write_text(json.dumps({"clientId": "x", "clientSecret": "y"}))
    with pytest.raises(ValueError):
        OpenSkyClient(credentials).flights("overflight", "KYIP", 0, 1)
