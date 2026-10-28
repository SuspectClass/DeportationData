"""Reusable origin-geography helpers for the Pax four-jail analysis.

The functions here perform name-based place-to-county matching. They preserve
multiple candidate counties instead of guessing when a place name is shared by
counties, and they distinguish an unresolved county from a known out-of-state
origin.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import pandas as pd


STATE_ABBREVIATIONS = {
    "ALABAMA": "AL", "ALASKA": "AK", "ARIZONA": "AZ", "ARKANSAS": "AR",
    "CALIFORNIA": "CA", "COLORADO": "CO", "CONNECTICUT": "CT", "DELAWARE": "DE",
    "FLORIDA": "FL", "GEORGIA": "GA", "HAWAII": "HI", "IDAHO": "ID",
    "ILLINOIS": "IL", "INDIANA": "IN", "IOWA": "IA", "KANSAS": "KS",
    "KENTUCKY": "KY", "LOUISIANA": "LA", "MAINE": "ME", "MARYLAND": "MD",
    "MASSACHUSETTS": "MA", "MICHIGAN": "MI", "MINNESOTA": "MN",
    "MISSISSIPPI": "MS", "MISSOURI": "MO", "MONTANA": "MT", "NEBRASKA": "NE",
    "NEVADA": "NV", "NEW HAMPSHIRE": "NH", "NEW JERSEY": "NJ",
    "NEW MEXICO": "NM", "NEW YORK": "NY", "NORTH CAROLINA": "NC",
    "NORTH DAKOTA": "ND", "OHIO": "OH", "OKLAHOMA": "OK", "OREGON": "OR",
    "PENNSYLVANIA": "PA", "RHODE ISLAND": "RI", "SOUTH CAROLINA": "SC",
    "SOUTH DAKOTA": "SD", "TENNESSEE": "TN", "TEXAS": "TX", "UTAH": "UT",
    "VERMONT": "VT", "VIRGINIA": "VA", "WASHINGTON": "WA",
    "WEST VIRGINIA": "WV", "WISCONSIN": "WI", "DISTRICT OF COLUMBIA": "DC",
    "PUERTO RICO": "PR",
}


def normalize_place_key(value: Any) -> str:
    """Normalize a recorded place or alias without dropping words."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9]+", " ", str(value).upper().strip())).strip()


def normalize_census_place_key(value: Any) -> str:
    """Normalize a Census place label for comparison with recorded cities."""
    if pd.isna(value):
        return ""
    name = re.sub(r",\s*[A-Z]{2}$", "", str(value).strip(), flags=re.IGNORECASE)
    # MCDC labels incorporated places as e.g. ``Pontiac city``. If the
    # actual place name itself ends in a suffix, MCDC can produce labels such
    # as ``Traverse City city``; remove only the legal suffix and retain the
    # meaningful word in the place name.
    # The crosswalk uses lowercase ``city``/``village``/``town`` and uppercase
    # ``CDP`` for legal suffixes. Case-sensitive matching preserves names such
    # as ``Traverse City`` while removing ``Traverse City city``.
    suffix = re.search(r"\s+(city|village|town|CDP)$", name)
    if suffix:
        base = name[:suffix.start()].rstrip()
        name = base
    return normalize_place_key(name)


def build_origin_lookup(
    census_places: pd.DataFrame,
    aliases: pd.DataFrame,
) -> tuple[dict[tuple[str, str], set[tuple[str, str]]], dict[str, str]]:
    """Build ``(state, place) -> {(county_fips, county_name), ...}``.

    ``census_places`` uses the MCDC columns ``st``, ``place``, ``county``, and
    ``fips``. ``aliases`` uses ``raw_name``, ``state_abbreviation``,
    ``canonical_name``, ``county_fips``, and ``match_type``. Aliases add
    evidence; they do not remove counties found for a canonical place.
    """
    lookup: dict[tuple[str, str], set[tuple[str, str]]] = {}
    county_names: dict[str, str] = {}
    for row in census_places.itertuples(index=False):
        state = str(row.st).upper().strip()
        key = (state, normalize_census_place_key(row.place))
        fips = str(row.fips)
        county = str(row.county)
        county_names[fips] = county
        lookup.setdefault(key, set()).add((fips, county))

    for row in aliases.itertuples(index=False):
        state = str(row.state_abbreviation).upper().strip()
        raw = (state, normalize_place_key(row.raw_name))
        canonical = (state, normalize_census_place_key(row.canonical_name))
        if pd.notna(row.county_fips) and str(row.county_fips).strip():
            fips = str(row.county_fips).strip().zfill(5)
            lookup.setdefault(raw, set()).add((fips, county_names.get(fips, fips)))
        if row.match_type == "census_place_alias" and canonical in lookup:
            lookup.setdefault(raw, set()).update(lookup[canonical])
    return lookup, county_names


def geocode_origin(row: Any, lookup: Mapping, state_abbreviations: Mapping[str, str] = STATE_ABBREVIATIONS) -> dict[str, str]:
    """Assign a recorded arrest city to zero, one, or multiple counties."""
    if row.link_status != "linked_arrest":
        return {"origin_city": "Unknown", "origin_state": "Unknown", "origin_state_abbreviation": "", "origin_county": "Unknown", "origin_county_fips": "", "geography_status": row.link_status}
    city = row.apprehension_city_common_case if pd.notna(row.apprehension_city_common_case) and str(row.apprehension_city_common_case).strip() else row.apprehension_city_original
    state = row.apprehension_state_filled_in
    if pd.isna(city) or not str(city).strip() or pd.isna(state) or not str(state).strip():
        return {"origin_city": "Unknown" if pd.isna(city) else str(city), "origin_state": "Unknown" if pd.isna(state) else str(state).title(), "origin_state_abbreviation": state_abbreviations.get(str(state).upper().strip(), "") if pd.notna(state) else "", "origin_county": "Unknown", "origin_county_fips": "", "geography_status": "missing_geography"}
    city, state = str(city).strip(), str(state).upper().strip()
    abbr = state_abbreviations.get(state, "")
    candidates = sorted(lookup.get((abbr, normalize_place_key(city)), set()))
    if not candidates:
        return {"origin_city": city, "origin_state": state.title(), "origin_state_abbreviation": abbr, "origin_county": "Unknown", "origin_county_fips": "", "geography_status": "unmatched_city"}
    if len(candidates) > 1:
        return {"origin_city": city, "origin_state": state.title(), "origin_state_abbreviation": abbr, "origin_county": "; ".join(x[1] for x in candidates), "origin_county_fips": "; ".join(x[0] for x in candidates), "geography_status": "multi_county_city"}
    return {"origin_city": city, "origin_state": state.title(), "origin_state_abbreviation": abbr, "origin_county": candidates[0][1], "origin_county_fips": candidates[0][0], "geography_status": "matched_county"}


def origin_category(row: Any, destination_county_fips: str) -> str:
    """Classify an origin relative to a Michigan destination county."""
    if (
        row.link_status == "linked_arrest"
        and row.origin_state_abbreviation
        and row.origin_state_abbreviation != "MI"
    ):
        return "out_of_state"
    if row.geography_status != "matched_county":
        return "unresolved"
    if row.origin_state_abbreviation == "MI" and row.origin_county_fips == destination_county_fips:
        return "same_county_as_destination"
    if row.origin_state_abbreviation == "MI":
        return "other_michigan_county"
    return "unresolved"


def audit_landmark(row: Any, reviewed_landmark_counties: Mapping[str, str], county_names: Mapping[str, str]) -> dict[str, Any]:
    """Compare an exact event landmark county with the city-based candidates."""
    landmark = str(row.event_landmark).strip().upper() if pd.notna(row.event_landmark) else ""
    landmark_fips = reviewed_landmark_counties.get(landmark, "")
    candidates = set(str(row.origin_county_fips).split("; ")) - {"", "nan"}
    if not landmark_fips:
        status = "landmark_not_assessed"
    elif row.origin_state_abbreviation and row.origin_state_abbreviation != "MI":
        status = "city_landmark_conflict"
    elif not candidates:
        status = "city_county_unresolved"
    elif landmark_fips not in candidates:
        status = "city_landmark_conflict"
    elif row.geography_status == "multi_county_city":
        status = "compatible_but_city_ambiguous"
    else:
        status = "consistent"
    return {"reviewed_landmark_county": county_names.get(landmark_fips, ""), "reviewed_landmark_county_fips": landmark_fips, "city_landmark_audit_status": status, "city_landmark_conflict": status == "city_landmark_conflict"}
