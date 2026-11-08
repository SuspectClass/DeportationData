"""Place-name county assignments with explicit ambiguity, backed by DuckDB.

These are name matches, not point geocoding. Arrest records are returned for
every candidate county associated with the normalized place name, so county
totals may overlap. A place's population share is not a certainty or a
probability for an individual arrest.
"""
from deportation.db import get_default_con


def city_key_sql(column):
    """SQL normalization for a trusted column expression (not user input)."""
    return f"upper(trim(regexp_replace({column}, '[^A-Za-z0-9]+', ' ', 'g')))"


def get_place_county_lookup(state_abbreviation='MI', con=None, alias_view='mi_place_aliases'):
    """One row per normalized city key, retaining ALL candidate counties.

Requires the notebook's ``mcdc_place_counties`` and configured place-alias
views. Aliases add evidence; they never erase another county. Census-place
aliases inherit all counties of their canonical place. Township labels retain
their explicit county assignment and match type. County names are supplied by
MCDC.
"""
    con = con if con is not None else get_default_con()
    if not alias_view.isidentifier():
        raise ValueError(f"Invalid place-alias view name: {alias_view!r}")
    canonical = "regexp_replace(regexp_replace(\"Place name\", ',\\s*[A-Z]{2}$', '', 'g'), '\\s+(city|village|town|CDP)$', '', 'gi')"
    alias_canonical = "regexp_replace(regexp_replace(canonical_name, ',\\s*[A-Z]{2}$', '', 'g'), '\\s+(city|village|town|CDP)$', '', 'gi')"
    return con.execute(f'''
        WITH places AS (
            SELECT {city_key_sql(canonical)} AS city_key,
                   "County FIPS code" AS county_fips,
                   "County name" AS county_name,
                   'census_place' AS match_type
            FROM mcdc_place_counties
            WHERE "State abbreviation" = ?
              AND "Place name" <> '[not in a place]'
        ), aliases AS (
            SELECT {city_key_sql('raw_name')} AS city_key,
                   {city_key_sql(alias_canonical)} AS canonical_key,
                   county_fips, match_type
            FROM {alias_view} WHERE state_abbreviation = ?
        ), candidates AS (
            SELECT * FROM places
            UNION ALL
            SELECT a.city_key, a.county_fips, c.county_name, a.match_type
            FROM aliases a
            LEFT JOIN (SELECT DISTINCT county_fips, county_name FROM places) c
                USING (county_fips)
            UNION ALL
            SELECT a.city_key, p.county_fips, p.county_name, a.match_type
            FROM aliases a JOIN places p ON a.canonical_key = p.city_key
            WHERE a.match_type = 'census_place_alias'
        )
        SELECT city_key, count(DISTINCT county_fips) AS county_count,
               list(DISTINCT county_fips ORDER BY county_fips) AS county_fips,
               string_agg(DISTINCT coalesce(county_name, county_fips), '; '
                   ORDER BY coalesce(county_name, county_fips)) AS candidate_counties,
               string_agg(DISTINCT match_type, '; ' ORDER BY match_type) AS match_type
        FROM candidates
        WHERE city_key <> '' AND county_fips IS NOT NULL
        GROUP BY city_key ORDER BY city_key
    ''', [state_abbreviation, state_abbreviation]).df()


def get_county_arrests(county_fips, place_lookup, state_name, start_date=None,
                      end_date=None, con=None):
    """Return rows whose normalized place name lists this county as a candidate.

The supplied lookup must contain all counties per city key. If a place maps to
multiple counties, the same source arrest row is returned for every candidate
county and marked ``county_ambiguous``. Duplicate flags and source fields remain
available. Dates filter apprehension inclusively. Landmarks never expand the
geographic selection. The small lookup joins in DuckDB before materializing.
"""
    con = con if con is not None else get_default_con()
    return con.execute(f'''
        SELECT a.*, p.city_key, p.county_count, p.candidate_counties, p.match_type,
               CASE WHEN p.county_count = 1 THEN 'eligible'
                    ELSE 'county_ambiguous' END AS county_status,
               CASE WHEN p.county_count > 1
                    THEN 'Included in every matching county report; city name matches multiple counties'
                    ELSE NULL END AS county_assignment_note
        FROM arrests a
        JOIN place_lookup p
          ON {city_key_sql('a.apprehension_city_common_case')} = p.city_key
        WHERE list_contains(p.county_fips, ?)
          AND upper(trim(a.apprehension_state_filled_in)) = upper(trim(?))
          AND (?::DATE IS NULL OR apprehension_date >= ?::DATE)
          AND (?::DATE IS NULL OR apprehension_date <= ?::DATE)
        ORDER BY p.city_key, apprehension_date, file_original, sheet_original, row_original
    ''', [county_fips, state_name, start_date, start_date, end_date, end_date]).df()
