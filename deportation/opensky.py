"""Fetch airport arrivals and departures from the OpenSky Network REST API, with a resumable per-day cache.

The ``/flights/arrival`` and ``/flights/departure`` endpoints return one row per flight (ICAO24 hex code,
callsign, estimated origin and destination airport, first and last seen). Requests are charged against a
daily credit allowance, so :func:`fetch_airport_days` stops cleanly when the allowance runs low and can be
re-run later; days already in the cache are skipped.

Credentials are an OAuth2 client id and secret (a ``credentials.json`` with ``clientId`` and ``clientSecret``).
They are read from a path given by the caller and are never written anywhere.
"""

from __future__ import annotations

import datetime as dt
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable
from zoneinfo import ZoneInfo

TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
API_URL = "https://opensky-network.org/api/flights"
KINDS = ("arrival", "departure")
LOCAL_ZONE = ZoneInfo("America/New_York")


class QuotaExhausted(RuntimeError):
    """The daily credit allowance is (nearly) used up; try again after it resets."""


def local_day_window(day: dt.date, tz: ZoneInfo = LOCAL_ZONE) -> tuple[int, int]:
    """Return ``(begin, end)`` Unix seconds for the local calendar day ``day`` (handles daylight saving)."""
    start = dt.datetime.combine(day, dt.time.min, tzinfo=tz)
    end = dt.datetime.combine(day + dt.timedelta(days=1), dt.time.min, tzinfo=tz)
    return int(start.timestamp()), int(end.timestamp())


def cache_path(cache_dir: Path, airport: str, day: dt.date, kind: str) -> Path:
    return cache_dir / f"{airport}_{day.isoformat()}_{kind}.json"


class OpenSkyClient:
    """Minimal OpenSky REST client using OAuth2 client credentials."""

    def __init__(self, credentials_path: str | Path, *, min_credits: int = 60,
                 opener: Callable[..., Any] = urllib.request.urlopen) -> None:
        raw = json.loads(Path(credentials_path).read_text())
        self._client_id: str = raw["clientId"]
        self._client_secret: str = raw["clientSecret"]
        self._token = ""
        self._token_expires = 0.0
        self._opener = opener
        self.min_credits = min_credits
        self.credits_remaining: int | None = None

    def _refresh_token(self) -> None:
        body = urllib.parse.urlencode({
            "grant_type": "client_credentials",
            "client_id": self._client_id,
            "client_secret": self._client_secret,
        }).encode()
        with self._opener(urllib.request.Request(TOKEN_URL, data=body), timeout=30) as response:
            payload = json.load(response)
        self._token = payload["access_token"]
        self._token_expires = time.time() + float(payload.get("expires_in", 300)) - 60

    def flights(self, kind: str, airport: str, begin: int, end: int) -> list[dict[str, Any]]:
        """Return flights for one airport and window. Raises :class:`QuotaExhausted` when credits run low."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if self.credits_remaining is not None and self.credits_remaining < self.min_credits:
            raise QuotaExhausted(f"{self.credits_remaining} credits remaining")
        if time.time() >= self._token_expires:
            self._refresh_token()
        query = urllib.parse.urlencode({"airport": airport, "begin": begin, "end": end})
        request = urllib.request.Request(f"{API_URL}/{kind}?{query}", headers={"Authorization": f"Bearer {self._token}"})
        try:
            with self._opener(request, timeout=60) as response:
                remaining = response.headers.get("X-Rate-Limit-Remaining")
                if remaining is not None:
                    self.credits_remaining = int(remaining)
                result: list[dict[str, Any]] = json.load(response)
                return result
        except urllib.error.HTTPError as error:
            if error.code == 404:  # OpenSky answers 404 when there are no flights in the window
                return []
            if error.code == 429:
                raise QuotaExhausted("rate limit reached (HTTP 429)") from error
            raise


def fetch_airport_days(
    client: OpenSkyClient, airport: str, days: Iterable[dt.date], cache_dir: str | Path, *,
    pause_seconds: float = 1.0,
    kinds: Iterable[str] = KINDS,
    log: Callable[[str], None] = print,
) -> tuple[int, int]:
    """Fetch arrivals and departures for each local day not already cached.

    ``kinds`` may be limited to ``("arrival",)`` to halve the credit cost. Returns ``(fetched, skipped)`` counts of day-and-kind files. Stops quietly with a log message when the
    quota is exhausted; calling again resumes where it left off.
    """
    kinds = tuple(kinds)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    fetched = skipped = 0
    for day in days:
        begin, end = local_day_window(day)
        for kind in kinds:
            path = cache_path(cache, airport, day, kind)
            if path.exists():
                skipped += 1
                continue
            try:
                rows = client.flights(kind, airport, begin, end)
            except QuotaExhausted as reason:
                log(f"Stopping at {day} {kind}: {reason}. Re-run later to resume.")
                return fetched, skipped
            temporary = path.with_suffix(".tmp")  # write then rename so an interrupted run never leaves a partial file
            temporary.write_text(json.dumps({"airport": airport, "date": day.isoformat(), "kind": kind,
                                             "begin": begin, "end": end, "flights": rows}))
            temporary.replace(path)
            fetched += 1
            log(f"{day} {kind}: {len(rows)} flights (credits left: {client.credits_remaining})")
            time.sleep(pause_seconds)
    return fetched, skipped
