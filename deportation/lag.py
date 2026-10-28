"""Helpers for constructing same-stay detention lag observations.

The functions in this module operate on already-selected pandas tables.  They do
not choose a cohort or infer causation; they only follow the recorded stint
order within a person/stay and calculate calendar-time intervals.
"""

from __future__ import annotations

import pandas as pd


def build_north_lake_lag_observations(
    county_jail_entries: pd.DataFrame,
    paths: pd.DataFrame,
    north_lake_code: str,
) -> pd.DataFrame:
    """Build one lag row for each selected county-jail entry.

    ``county_jail_entries`` should contain one selected county-jail stint per
    person/stay (or per facility group, if that is the analysis grain). ``paths``
    should contain the complete recorded stint paths for those stays.  The first
    later stint with ``detention_facility_code == north_lake_code`` is selected
    using ``stint_order``.  A later stint in another stay is never considered.

    The returned table includes direct/indirect route information and elapsed
    days from county-jail entry and exit to North Lake entry. Missing dates remain
    missing. A row with no later North Lake stint is retained with
    ``north_lake_stint_observed=False`` so callers can report its denominator.
    ``sequence_uncertain`` is copied from the selected county-jail entry when
    available; this helper does not decide whether an interval is valid for a
    summary.
    """
    required_entries = {
        "unique_identifier", "stay_ID", "stint_order", "detention_facility_code",
        "detention_facility_group", "detention_facility", "book_in_date_time",
        "book_out_date_time",
    }
    required_paths = {
        "unique_identifier", "stay_ID", "stint_order", "detention_facility_code",
        "book_in_date_time", "book_out_date_time", "stint_ID",
    }
    missing_entries = required_entries.difference(county_jail_entries.columns)
    missing_paths = required_paths.difference(paths.columns)
    if missing_entries:
        raise ValueError(f"county_jail_entries is missing columns: {sorted(missing_entries)}")
    if missing_paths:
        raise ValueError(f"paths is missing columns: {sorted(missing_paths)}")

    ordered_paths = paths.copy()
    ordered_paths["_order"] = pd.to_numeric(ordered_paths["stint_order"], errors="coerce")
    ordered_paths["_in"] = pd.to_datetime(ordered_paths["book_in_date_time"], errors="coerce")
    ordered_paths["_out"] = pd.to_datetime(ordered_paths["book_out_date_time"], errors="coerce")
    ordered_paths = ordered_paths.sort_values(
        ["unique_identifier", "stay_ID", "_order", "_in", "stint_ID"],
        na_position="last",
    )
    paths_by_stay = {
        key: group
        for key, group in ordered_paths.groupby(
            ["unique_identifier", "stay_ID"], dropna=False, sort=False
        )
    }
    empty_path = ordered_paths.iloc[0:0]
    rows = []
    for county_row in county_jail_entries.itertuples(index=False):
        person = county_row.unique_identifier
        stay = county_row.stay_ID
        path = (
            paths_by_stay.get((person, stay), empty_path)
            if pd.notna(person) and pd.notna(stay)
            else empty_path
        )
        selected_order = pd.to_numeric(
            pd.Series([county_row.stint_order]), errors="coerce"
        ).iloc[0]
        north_candidates = path.loc[
            (path["detention_facility_code"] == north_lake_code)
            & path["_order"].gt(selected_order)
        ]
        next_row = north_candidates.iloc[0] if not north_candidates.empty else None
        county_in = pd.to_datetime(county_row.book_in_date_time, errors="coerce")
        county_out = pd.to_datetime(county_row.book_out_date_time, errors="coerce")
        north_in = (
            pd.to_datetime(next_row["book_in_date_time"], errors="coerce")
            if next_row is not None else pd.NaT
        )
        north_order = (
            pd.to_numeric(pd.Series([next_row["stint_order"]]), errors="coerce").iloc[0]
            if next_row is not None else pd.NA
        )
        has_north_lake_stint = next_row is not None
        selected_uncertain = getattr(county_row, "sequence_uncertain", False)
        rows.append({
            "person_id": person,
            "stay_id": stay,
            "detention_facility_group": county_row.detention_facility_group,
            "county_jail_code": county_row.detention_facility_code,
            "county_jail_name": county_row.detention_facility,
            "county_jail_stint_order": county_row.stint_order,
            "county_jail_entry_at": county_in,
            "county_jail_exit_at": county_out,
            "north_lake_code": north_lake_code,
            "north_lake_entry_at": north_in,
            "north_lake_stint_order": north_order,
            "north_lake_stint_observed": has_north_lake_stint,
            "north_lake_reached": has_north_lake_stint,
            "transfer_type": (
                "direct" if has_north_lake_stint and north_order == selected_order + 1
                else "indirect" if has_north_lake_stint else "not observed"
            ),
            "intervening_stints": (
                int(north_order - selected_order - 1)
                if has_north_lake_stint and pd.notna(north_order) and pd.notna(selected_order)
                else pd.NA
            ),
            "days_jail_entry_to_north_lake": (
                (north_in - county_in).total_seconds() / 86400
                if has_north_lake_stint and pd.notna(north_in) and pd.notna(county_in)
                else pd.NA
            ),
            "days_jail_exit_to_north_lake": (
                (north_in - county_out).total_seconds() / 86400
                if has_north_lake_stint and pd.notna(north_in) and pd.notna(county_out)
                else pd.NA
            ),
            "sequence_uncertain": bool(selected_uncertain) if pd.notna(selected_uncertain) else False,
        })
    return pd.DataFrame(rows)
