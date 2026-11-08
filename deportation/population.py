"""Validation helpers for facility-level daily population measurements."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypedDict

import pandas as pd


class PopulationCoverageAudit(TypedDict):
    """Typed result returned by :func:`audit_population_coverage`."""

    audit: pd.DataFrame
    coverage: pd.DataFrame
    common_complete_months: list[str]
    duplicate_count: int
    missing_counts: pd.Series
    summary: pd.Series


def audit_population_coverage(
    daily: pd.DataFrame,
    facility_codes: Iterable[str],
    start_date=None,
) -> PopulationCoverageAudit:
    """Audit duplicate facility-days, missing measures, and complete months.

    The input is expected to have ``detention_facility_code``, ``date``,
    ``daily_pop``, and ``midnight_pop`` columns. Missing facility-days are not
    filled with zero. The returned ``coverage`` table has one row per observed
    facility-month; ``common_complete_months`` contains only months complete
    for every selected facility code.
    """
    required = {"detention_facility_code", "date", "daily_pop", "midnight_pop"}
    missing = required.difference(daily.columns)
    if missing:
        raise ValueError(f"daily is missing required columns: {sorted(missing)}")
    codes = list(dict.fromkeys(str(code) for code in facility_codes))
    if not codes:
        raise ValueError("facility_codes must contain at least one code")
    audit = daily.copy()
    audit["date"] = pd.to_datetime(audit["date"], errors="coerce")
    if start_date is not None:
        audit = audit.loc[audit["date"] >= pd.Timestamp(start_date)].copy()
    audit = audit.loc[audit["detention_facility_code"].astype(str).isin(codes)].copy()
    audit["month"] = audit["date"].dt.to_period("M")
    audit["daily_pop"] = pd.to_numeric(audit["daily_pop"], errors="coerce")
    audit["midnight_pop"] = pd.to_numeric(audit["midnight_pop"], errors="coerce")
    duplicate_count = int(audit.duplicated(["detention_facility_code", "date"]).sum())
    missing_counts = audit[["daily_pop", "midnight_pop"]].isna().sum()
    coverage = (
        audit.groupby(["detention_facility_code", "month"], as_index=False)
        .agg(
            observed_days=("date", "nunique"),
            first_date=("date", "min"),
            last_date=("date", "max"),
            missing_daily_pop=("daily_pop", lambda s: int(s.isna().sum())),
            missing_midnight_pop=("midnight_pop", lambda s: int(s.isna().sum())),
        )
    )
    coverage["expected_days"] = coverage["month"].dt.days_in_month
    coverage["complete_month"] = (
        coverage["observed_days"].eq(coverage["expected_days"])
        & coverage["missing_daily_pop"].eq(0)
        & coverage["missing_midnight_pop"].eq(0)
    )
    common = coverage.groupby("month")["complete_month"].all()
    common_complete_months = common[common].index.astype(str).tolist()
    summary = pd.Series(
        {
            "selected facility codes": len(codes),
            "source rows in analysis window": len(audit),
            "duplicate facility-date rows": duplicate_count,
            "missing daily_pop values": int(missing_counts["daily_pop"]),
            "missing midnight_pop values": int(missing_counts["midnight_pop"]),
            "facility-months audited": len(coverage),
            "facility-months complete": int(coverage["complete_month"].sum()),
            "common complete months": len(common_complete_months),
            "common complete-month start": min(common_complete_months) if common_complete_months else None,
            "common complete-month end": max(common_complete_months) if common_complete_months else None,
        },
        name="value",
    )
    return {
        "audit": audit,
        "coverage": coverage,
        "summary": summary,
        "common_complete_months": common_complete_months,
        "duplicate_count": duplicate_count,
        "missing_counts": missing_counts,
    }
