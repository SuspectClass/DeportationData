"""Reusable extracts for the Oakland County ``Pax Questions`` analyses.

The functions in this module keep the large Parquet-backed work in DuckDB and
return compact, inspectable DataFrames.  Facility identity is code-based: broad
name matching is deliberately avoided because several facilities have similar
names and Monroe has more than one Michigan code.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional

import pandas as pd

from deportation.db import get_default_con


# Provisional project mapping.  Keep the component code visible in outputs.
PAX_FACILITY_GROUPS: Mapping[str, tuple[str, ...]] = {
    "Calhoun County Jail": ("CALHOMI",),
    "Monroe County Jail": ("MONROMI", "MNROEMI"),
    "St. Clair County Jail": ("STCLAMI",),
    "Chippewa County Jail": ("CHIPPMI",),
    "North Lake Correctional Facility": ("NRLKCMI",),
    "Oakland County Jail": ("OAKLAMI",),
}


def pax_facility_mapping() -> pd.DataFrame:
    """Return the provisional facility code mapping as a tidy DataFrame."""
    rows = []
    for group, codes in PAX_FACILITY_GROUPS.items():
        for code in codes:
            rows.append(
                {
                    "facility_group": group,
                    "facility_code": code,
                    "provisional": True,
                }
            )
    return pd.DataFrame(rows)


def _date_args(start_date: Optional[str], end_date: Optional[str]) -> list[object]:
    start = pd.Timestamp(start_date).date() if start_date is not None else None
    end = pd.Timestamp(end_date).date() if end_date is not None else None
    if start is not None and end is not None and start > end:
        raise ValueError("start_date must be on or before end_date")
    return [start, start, end, end]


def _codes(codes: Iterable[str]) -> list[str]:
    values = list(dict.fromkeys(str(code).strip() for code in codes if str(code).strip()))
    if not values:
        raise ValueError("facility_codes must contain at least one non-empty code")
    return values


def get_facility_stay_paths(
    facility_codes: Iterable[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    con=None,
) -> pd.DataFrame:
    """Return all stints in stays entering a target facility during a period.

    Cohort selection uses a target stint's ``book_in_date_time``.  Once a stay
    qualifies, every non-duplicate stint in that stay is fetched so that
    preceding facilities and transfers are not lost at the period boundary.
    ``stint_order`` is deterministic; ``sequence_uncertain`` flags missing or
    tied entry times.
    """
    con = con if con is not None else get_default_con()
    codes = _codes(facility_codes)
    dates = _date_args(start_date, end_date)
    sql = """
        WITH qualifying AS (
            SELECT DISTINCT unique_identifier, stay_ID
            FROM detention_stints
            WHERE detention_facility_code IN (SELECT unnest(?::VARCHAR[]))
              AND NOT COALESCE(duplicate_drop_row, FALSE)
              AND (?::DATE IS NULL OR book_in_date_time::DATE >= ?::DATE)
              AND (?::DATE IS NULL OR book_in_date_time::DATE <= ?::DATE)
        ), selected AS (
            SELECT s.*,
                   ROW_NUMBER() OVER (
                       PARTITION BY s.unique_identifier, s.stay_ID
                       ORDER BY s.book_in_date_time, s.book_out_date_time, s.stint_ID
                   ) AS stint_order,
                   COUNT(*) OVER (
                       PARTITION BY s.unique_identifier, s.stay_ID
                   ) AS recorded_stints
            FROM detention_stints s
            JOIN qualifying q USING (unique_identifier, stay_ID)
            WHERE NOT COALESCE(s.duplicate_drop_row, FALSE)
        )
        SELECT *,
               CASE WHEN detention_facility_code IN (SELECT unnest(?::VARCHAR[]))
                    THEN TRUE ELSE FALSE END AS is_target_facility,
               (book_in_date_time IS NULL OR book_in_date_time = LAG(book_in_date_time)
                    OVER (PARTITION BY unique_identifier, stay_ID ORDER BY stint_order))
                    AS sequence_uncertain
        FROM selected
        ORDER BY unique_identifier, stay_ID, stint_order
    """
    # The second code array is used by the target flag in the outer query.
    return con.execute(sql, [codes, *dates, codes]).df()


def get_oakland_jail_arrests(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    con=None,
) -> pd.DataFrame:
    """Return deduplicated arrest records at the Oakland County Jail landmark."""
    con = con if con is not None else get_default_con()
    dates = _date_args(start_date, end_date)
    return con.execute(
        """
        SELECT *
        FROM arrests
        WHERE event_landmark = 'OAKLAND COUNTY JAIL, PONTIAC, MI'
          AND NOT COALESCE(duplicate_drop_row, FALSE)
          AND (?::DATE IS NULL OR apprehension_date >= ?::DATE)
          AND (?::DATE IS NULL OR apprehension_date <= ?::DATE)
        ORDER BY apprehension_date, file_original, sheet_original, row_original
        """,
        dates,
    ).df()


def first_target_stints(paths: pd.DataFrame) -> pd.DataFrame:
    """Return one row per person/stay for the first target-facility stint."""
    required = {"unique_identifier", "stay_ID", "is_target_facility", "stint_order"}
    missing = required - set(paths.columns)
    if missing:
        raise ValueError(f"paths is missing required columns: {sorted(missing)}")
    target = paths.loc[paths["is_target_facility"].fillna(False)].copy()
    if target.empty:
        return target
    return (
        target.sort_values(["unique_identifier", "stay_ID", "stint_order"])
        .drop_duplicates(["unique_identifier", "stay_ID"], keep="first")
        .reset_index(drop=True)
    )
