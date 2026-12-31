"""ICE detentions in one city, and those that appear to be from its police custody.

A report describes its city with `City`; nothing here is specific to any one city.
Records come from ICE's arrest data, excluding rows the source flags as duplicates.
The connection must provide the ``arrests`` and ``detainers`` views.

ICE's records do not name the arresting police department, so police custody is
inferred: the detention is in the city and its method is ``CAP Local
Incarceration``, or ``Custodial Arrest`` with one of the city's landmarks.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class City:
    """How one city appears in the source data.

    ``landmarks`` are the exact ``event_landmark`` texts that name the city, such as
    ``"SPRINGFIELD, MI"``. ``police_facility_code`` is the detention facility code on
    detainers sent to the city's police, or None if there is none.
    ``county_fips`` and ``state_abbreviation`` identify its county for geographic helpers.
    """

    name: str
    state_name: str
    state_abbreviation: str
    county_fips: str
    landmarks: tuple[str, ...]
    police_facility_code: str | None = None


_SOURCE_ORDER = "a.apprehension_date, a.file_original, a.sheet_original, a.row_original"
_IN_CITY = """upper(trim(a.apprehension_state_filled_in)) = $state
      AND (upper(trim(a.apprehension_city_common_case)) = $city
           OR list_contains($landmarks, upper(trim(a.event_landmark))))
      AND NOT COALESCE(a.duplicate_drop_row, FALSE)"""
_COLUMNS = """a.*, lower($city) AS city_key, 'eligible' AS county_status,
           NULL AS candidate_counties, NULL AS match_type"""


def _parameters(city: City) -> dict:
    return {
        "state": city.state_name.upper(),
        "city": city.name.upper(),
        "landmarks": [landmark.upper() for landmark in city.landmarks],
    }


def get_city_detentions(con, city: City) -> pd.DataFrame:
    """Detentions whose recorded city is the city, or whose landmark names it.

    ``detention_match_basis`` says which of the two matched.
    """
    return con.execute(f"""
        SELECT {_COLUMNS},
               CASE
                   WHEN upper(trim(a.apprehension_city_common_case)) = $city
                        AND list_contains($landmarks, upper(trim(a.event_landmark))) THEN 'city and landmark'
                   WHEN upper(trim(a.apprehension_city_common_case)) = $city THEN 'city only'
                   ELSE 'landmark only'
               END AS detention_match_basis
        FROM arrests a
        WHERE {_IN_CITY}
        ORDER BY {_SOURCE_ORDER}
    """, _parameters(city)).df()


def get_police_custody_detentions(con, city: City) -> pd.DataFrame:
    """The city's detentions that appear to be from police custody.

    ``has_police_detainer`` says whether the same person has a detainer sent to the
    city's police on any date. It does not affect which detentions are included.
    """
    return con.execute(f"""
        SELECT {_COLUMNS},
               EXISTS (SELECT 1 FROM detainers d
                       WHERE d.unique_identifier = a.unique_identifier
                         AND d.detention_facility_code = $code
                         AND NOT COALESCE(d.duplicate_drop_row, FALSE)) AS has_police_detainer
        FROM arrests a
        WHERE {_IN_CITY}
          AND (a.apprehension_method = 'CAP Local Incarceration'
               OR (a.apprehension_method = 'Custodial Arrest'
                   AND list_contains($landmarks, upper(trim(a.event_landmark)))))
        ORDER BY {_SOURCE_ORDER}
    """, {**_parameters(city), "code": city.police_facility_code}).df()


def detention_overlap(city_detentions: pd.DataFrame, custody_detentions: pd.DataFrame) -> dict[str, int]:
    """Counts of records and distinct people in each set of detentions and in both."""
    keys = ["file_original", "sheet_original", "row_original"]
    both = city_detentions.merge(custody_detentions[keys], on=keys)
    return {
        "city_records": len(city_detentions),
        "custody_records": len(custody_detentions),
        "both_records": len(both),
        "city_people": city_detentions.unique_identifier.nunique(),
        "custody_people": custody_detentions.unique_identifier.nunique(),
        "both_people": both.unique_identifier.nunique(),
    }
