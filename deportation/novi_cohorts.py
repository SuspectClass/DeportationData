"""Arrest cohorts for the two Novi reports.

Both reports select ICE arrest records that are not source-flagged duplicates.
The *city* cohort answers "what happens to people detained in Novi?"; the
*Novi PD* cohort answers "what happens to people detained by the Novi Police
Department?". A record can be in both cohorts.

The connection must provide the ``arrests`` and ``detainers`` views.
"""

from __future__ import annotations

import pandas as pd

NOVI_PD_FACILITY_CODE = "NVIPDMI"
NOVI_LANDMARK = "NOVI, MI"
_SOURCE_KEY = "a.file_original, a.sheet_original, a.row_original"

_CITY_SQL = """
    SELECT a.*, 'novi' AS city_key, 'eligible' AS county_status,
           NULL AS candidate_counties, NULL AS match_type,
           CASE
               WHEN upper(trim(a.apprehension_city_common_case)) = 'NOVI'
                    AND upper(trim(a.event_landmark)) = $landmark THEN 'city and landmark'
               WHEN upper(trim(a.apprehension_city_common_case)) = 'NOVI' THEN 'city only'
               ELSE 'landmark only'
           END AS novi_match_basis
    FROM arrests a
    WHERE upper(trim(a.apprehension_state_filled_in)) = 'MICHIGAN'
      AND (upper(trim(a.apprehension_city_common_case)) = 'NOVI'
           OR upper(trim(a.event_landmark)) = $landmark)
      AND NOT COALESCE(a.duplicate_drop_row, FALSE)
    ORDER BY a.apprehension_date, {key}
""".replace("{key}", _SOURCE_KEY)

_PD_SQL = """
    SELECT a.*, 'novi' AS city_key, 'eligible' AS county_status,
           NULL AS candidate_counties, NULL AS match_type,
           CASE WHEN EXISTS (
                    SELECT 1 FROM detainers d
                    WHERE d.unique_identifier = a.unique_identifier
                      AND d.detention_facility_code = $code
                      AND NOT COALESCE(d.duplicate_drop_row, FALSE))
                THEN 'local-custody arrest with Novi PD detainer'
                ELSE 'local-custody arrest, no Novi PD detainer' END AS pd_evidence
    FROM arrests a
    WHERE upper(trim(a.apprehension_state_filled_in)) = 'MICHIGAN'
      AND NOT COALESCE(a.duplicate_drop_row, FALSE)
      AND (upper(trim(a.apprehension_city_common_case)) = 'NOVI'
           OR upper(trim(a.event_landmark)) = $landmark)
      AND (a.apprehension_method = 'CAP Local Incarceration'
           OR (upper(trim(a.event_landmark)) = $landmark
               AND a.apprehension_method = 'Custodial Arrest'))
    ORDER BY a.apprehension_date, {key}
""".replace("{key}", _SOURCE_KEY)


def get_novi_city_arrests(con) -> pd.DataFrame:
    """Arrests whose city is Novi or whose landmark is exactly ``NOVI, MI``."""
    return con.execute(_CITY_SQL, {"landmark": NOVI_LANDMARK}).df()


def get_novi_pd_arrests(con) -> pd.DataFrame:
    """Arrests in the city cohort that carry a local-custody signature.

    The signature is arrest method ``CAP Local Incarceration``, or ``Custodial
    Arrest`` with the ``NOVI, MI`` landmark. ``pd_evidence`` says whether the same
    person has a Novi PD detainer on any date, matching how the Oakland and
    Macomb reports link detainers (by person, with no time window).
    """
    return con.execute(_PD_SQL, {"landmark": NOVI_LANDMARK, "code": NOVI_PD_FACILITY_CODE}).df()


def cohort_overlap(city: pd.DataFrame, pd_cohort: pd.DataFrame) -> dict[str, int]:
    """Counts of arrest records and distinct people in each cohort and in both."""
    keys = ["file_original", "sheet_original", "row_original"]
    both = city.merge(pd_cohort[keys], on=keys)
    return {
        "city_records": len(city),
        "pd_records": len(pd_cohort),
        "both_records": len(both),
        "city_people": city.unique_identifier.nunique(),
        "pd_people": pd_cohort.unique_identifier.nunique(),
        "both_people": both.unique_identifier.nunique(),
    }
