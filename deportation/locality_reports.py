"""Shared locality-level arrest cohorts and arrest-linked journeys.

This module composes the generic geography and journey helpers for report
notebooks. Locality identity and place aliases are supplied by the caller;
report-specific dates, labels, tables, and narrative remain in each notebook.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from deportation.db import get_default_con
from deportation.geography import get_county_arrests, get_place_county_lookup
from deportation.journeys import get_arrest_journeys
from deportation.origins import normalize_census_place_key, normalize_place_key


@dataclass(frozen=True)
class Locality:
    """Geographic selectors used to define a county-based arrest cohort.

    ``county_fips`` is the five-character county identifier used by the
    crosswalk. ``state_abbreviation`` selects both crosswalk and alias rows;
    ``state_name`` matches the arrest source field. ``alias_view`` names a SQL
    view with ``state_abbreviation``, ``raw_name``, ``canonical_name``,
    ``county_fips``, and ``match_type`` columns.
    """

    county_fips: str
    state_abbreviation: str
    state_name: str
    alias_view: str


@dataclass(frozen=True)
class LocalityArrestCohort:
    """Source candidates and the included, ambiguous, and duplicate groups.

    All frames retain the columns returned by ``get_county_arrests``. The
    accepted frame includes nonduplicate rows, including ambiguous city matches.
    The ambiguous frame is a review subset of accepted rows; the duplicates
    frame contains source-flagged rows excluded from accepted.
    """

    candidates: pd.DataFrame
    accepted: pd.DataFrame
    ambiguous: pd.DataFrame
    duplicates: pd.DataFrame


def split_locality_arrest_candidates(candidates: pd.DataFrame) -> LocalityArrestCohort:
    """Include ambiguous city matches in each county and exclude source duplicates.

    Required columns: ``county_status`` with ``eligible`` or
    ``county_ambiguous`` values, and nullable boolean ``duplicate_drop_row``.
    Nonduplicate rows of either status go to ``accepted``. Ambiguous accepted
    rows are also returned in ``ambiguous`` for audit; source-flagged duplicate
    rows of either status go to ``duplicates``.
    """
    required = {"county_status", "duplicate_drop_row"}
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"Arrest candidates missing columns: {sorted(missing)}")

    valid_status = candidates.county_status.isin({"eligible", "county_ambiguous"})
    if not valid_status.all():
        raise ValueError("Arrest candidates include an unclassified county status")
    duplicate_mask = candidates.duplicate_drop_row.fillna(False)
    duplicates = candidates.loc[duplicate_mask].copy()
    accepted = candidates.loc[~duplicate_mask].copy()
    ambiguous = accepted.loc[accepted.county_status.eq("county_ambiguous")].copy()
    if len(candidates) != len(accepted) + len(duplicates):
        raise ValueError("Arrest candidates include an unclassified county status")
    return LocalityArrestCohort(candidates, accepted, ambiguous, duplicates)


def get_locality_arrest_cohort(
    locality: Locality, *, start_date=None, end_date=None, con=None,
) -> LocalityArrestCohort:
    """Load a locality's city-based county cohort, retaining assignment status.

    The connection must have ``mcdc_place_counties`` and the configured alias
    view. A place matching multiple counties is included in every matching
    county cohort; source-flagged duplicates remain excluded.
    """
    con = con if con is not None else get_default_con()
    place_lookup = get_place_county_lookup(
        state_abbreviation=locality.state_abbreviation,
        con=con,
        alias_view=locality.alias_view,
    )
    candidates = get_county_arrests(
        county_fips=locality.county_fips,
        place_lookup=place_lookup,
        state_name=locality.state_name,
        start_date=start_date,
        end_date=end_date,
        con=con,
    )
    return split_locality_arrest_candidates(candidates)


def normalize_journey_city_keys(
    journeys: pd.DataFrame,
    arrests: pd.DataFrame,
    aliases: pd.DataFrame,
) -> pd.DataFrame:
    """Attach cohort city keys and canonicalize aliases on apprehension rows.

    Required ``arrests`` columns: ``unique_identifier``, ``file_original``,
    ``sheet_original``, ``row_original``, and ``city_key``. Required
    ``journeys`` columns: ``person_id``, ``file_original_arrest``,
    ``sheet_original_arrest``, ``row_original_arrest``, and ``event_type``.
    Required ``aliases`` columns: ``raw_name`` and ``canonical_name``. The
    result retains the journey columns and adds or replaces ``city_key``;
    aliases are applied only to apprehension rows.
    """
    source_key_columns = ["unique_identifier", "file_original", "sheet_original", "row_original"]
    required_arrests = set(source_key_columns + ["city_key"])
    missing_arrests = required_arrests - set(arrests.columns)
    if missing_arrests:
        raise ValueError(f"Arrests missing columns: {sorted(missing_arrests)}")
    journey_key_columns = [
        "person_id", "file_original_arrest", "sheet_original_arrest", "row_original_arrest",
    ]
    required_journeys = set(journey_key_columns + ["event_type"])
    missing_journeys = required_journeys - set(journeys.columns)
    if missing_journeys:
        raise ValueError(f"Journeys missing columns: {sorted(missing_journeys)}")
    required_aliases = {"raw_name", "canonical_name"}
    missing_aliases = required_aliases - set(aliases.columns)
    if missing_aliases:
        raise ValueError(f"Place aliases missing columns: {sorted(missing_aliases)}")

    result = journeys.copy()
    city_key_by_source = arrests.set_index(source_key_columns)["city_key"].to_dict()
    journey_source_keys = list(zip(
        result.person_id,
        result.file_original_arrest,
        result.sheet_original_arrest,
        result.row_original_arrest,
    ))
    result["city_key"] = [city_key_by_source.get(key) for key in journey_source_keys]

    alias_to_canonical_key = {}
    for raw_name, canonical_name in zip(aliases.raw_name, aliases.canonical_name):
        raw_key = normalize_place_key(raw_name)
        if raw_key:
            alias_to_canonical_key[raw_key] = normalize_census_place_key(canonical_name)

    def canonicalize(value):
        if pd.isna(value):
            return value
        key = normalize_place_key(value)
        return alias_to_canonical_key.get(key, key)

    apprehensions = result.event_type.eq("apprehension")
    result.loc[apprehensions, "city_key"] = result.loc[apprehensions, "city_key"].map(canonicalize)
    return result


def get_locality_arrest_journeys(
    arrests: pd.DataFrame,
    locality: Locality,
    *,
    con=None,
) -> tuple[pd.DataFrame, int]:
    """Build long-form journey rows for an accepted locality arrest cohort.

    ``arrests`` must contain ``unique_identifier``, ``file_original``,
    ``sheet_original``, ``row_original``, and ``city_key``. The connection must
    have the tables used by :func:`get_arrest_journeys` and the locality's alias
    view with ``state_abbreviation``, ``raw_name``, and ``canonical_name``.
    Returns the journey rows and the number of cohort rows excluded for missing
    person/source identifiers.
    """
    con = con if con is not None else get_default_con()
    journeys = get_arrest_journeys(
        arrest_cohort=arrests,
        con=con,
        drop_invalid_source_rows=True,
    )
    excluded_invalid_source_rows = journeys.attrs["excluded_invalid_source_rows"]
    if not locality.alias_view.isidentifier():
        raise ValueError(f"Invalid place-alias view name: {locality.alias_view!r}")
    aliases = con.execute(
        f"SELECT raw_name, canonical_name FROM {locality.alias_view} WHERE state_abbreviation = ?",
        [locality.state_abbreviation],
    ).df()
    journeys = normalize_journey_city_keys(journeys, arrests, aliases)
    return journeys, excluded_invalid_source_rows
