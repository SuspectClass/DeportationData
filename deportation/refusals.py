"""Michigan detainer-refusal analysis helpers.

The notebook compares how often Michigan agencies decline ICE detainer
requests.  "Declined" means the ICE-recorded ``detainer_lift_reason`` is
``Detainer Declined by LEA``.  Other lift reasons are grouped so the notebook
can also show a broader view without treating ICE-side withdrawals as agency
refusals.

Agency assignment comes from the reviewed reference file
``data/geography/mi_detainer_agencies.csv`` (one row per facility code).
"""
from __future__ import annotations

import math
import os

import pandas as pd

from deportation.cafe_tables import source_event_ids
from deportation.config import REFERENCE_FILES

DECLINED = "Detainer Declined by LEA"
BOOKED = "Booked into Detention"
NO_OUTCOME = "No outcome recorded"

AGENCY_REFERENCE_PATH = REFERENCE_FILES["michigan_detainer_agencies"]

# Exact ICE lift reason -> report group.  Unlisted non-blank reasons become
# "Other lift reason" so a new ICE category is visible instead of silently dropped.
OUTCOME_GROUPS = {
    BOOKED: "Booked into ICE custody",
    DECLINED: "Declined by agency",
    "Insufficient Notice to ICE": "Insufficient notice to ICE",
    "No longer in State, Local, or Federal Custody": "Released or no longer in custody",
    "Early Release": "Released or no longer in custody",
    "Died": "Released or no longer in custody",
    "Prosecutorial Discretion": "Withdrawn by ICE",
    "Not Amenable to Removal": "Withdrawn by ICE",
    "Noncitizen Not Amenable to Removal": "Withdrawn by ICE",
    "USC or Presumptive Claim to US Citizenship": "Withdrawn by ICE",
    "ICE Temporary Resource Constraint": "Withdrawn by ICE",
    "Case Closed": "Withdrawn by ICE",
    "Judicial Review": "Withdrawn by ICE",
    "Superseding - New Form Issued": "Superseded or duplicate",
    "Duplicate": "Superseded or duplicate",
}
OUTCOME_GROUP_ORDER = [
    "Booked into ICE custody",
    "Declined by agency",
    "Insufficient notice to ICE",
    "Released or no longer in custody",
    "Withdrawn by ICE",
    "Superseded or duplicate",
    "Other lift reason",
    NO_OUTCOME,
]


def outcome_group(reason) -> str:
    """Map one ICE lift reason (or blank) to a report outcome group."""
    if reason is None or (isinstance(reason, float) and math.isnan(reason)) or not str(reason).strip():
        return NO_OUTCOME
    return OUTCOME_GROUPS.get(str(reason).strip(), "Other lift reason")


def lift_reason_bullets(requests: pd.DataFrame) -> str:
    """Markdown bullets: each outcome group present, with the exact ICE lift reasons it covers and their counts."""
    reasons = requests["detainer_lift_reason"].fillna("").astype(str).str.strip()
    lines = []
    for group in OUTCOME_GROUP_ORDER:
        counts = reasons[requests["outcome_group"] == group].value_counts()
        if counts.empty:
            continue
        labels = ", ".join(f"`{reason}` ({n:,})" if reason else f"blank ({n:,})" for reason, n in counts.items())
        total = int(counts.sum())
        lines.append(f"- **{group}**: {total:,} request{'' if total == 1 else 's'}. ICE's lift reason: {labels}.")
    return "\n".join(lines)


def wilson_interval(successes, trials, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion; ``(nan, nan)`` when ``trials`` is 0."""
    if trials <= 0:
        return (float("nan"), float("nan"))
    p = successes / trials
    denom = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def fisher_p_vs_reference(k, n, k_ref, n_ref) -> float:
    """Two-sided Fisher exact p-value comparing ``k/n`` with ``k_ref/n_ref``."""
    from scipy.stats import fisher_exact

    if n <= 0 or n_ref <= 0:
        return float("nan")
    return float(fisher_exact([[k, n - k], [k_ref, n_ref - k_ref]])[1])


def register_agency_view(con, path: str = AGENCY_REFERENCE_PATH, view: str = "mi_detainer_agencies") -> None:
    """Create a DuckDB view over the reviewed Michigan facility-to-agency file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing Michigan agency reference file: {path}")
    escaped = path.replace("'", "''")
    con.execute(
        f"CREATE OR REPLACE VIEW {view} AS "
        f"SELECT * REPLACE (CAST(county_fips AS VARCHAR) AS county_fips, "
        f"CAST(include_in_comparison AS BOOLEAN) AS include_in_comparison) "
        f"FROM read_csv('{escaped}', header=true, all_varchar=true)"
    )


def load_michigan_requests(con, start_date, end_date, agency_view: str = "mi_detainer_agencies") -> pd.DataFrame:
    """One row per retained Michigan detainer request in the window.

    Duplicate-flagged rows are dropped, matching the Oakland and Macomb reports.
    Facilities missing from the agency reference are kept with a null agency so
    an unreviewed facility code is visible rather than silently excluded.
    """
    frame = con.execute(
        f"""
        SELECT d.file_original, d.sheet_original, d.row_original, d.unique_identifier,
               CAST(d.detainer_prepare_date AS DATE) AS detainer_prepare_date,
               d.detainer_lift_reason, d.detainer_type, d.detainer_prepared_criminality,
               d.detainer_prep_threat_level, d.detention_facility_code, d.detention_facility,
               a.agency_name, a.agency_type, a.county_fips, a.county_name,
               COALESCE(a.include_in_comparison, FALSE) AS include_in_comparison,
               (a.facility_code IS NULL) AS facility_not_in_reference
        FROM detainers d
        LEFT JOIN {agency_view} a ON a.facility_code = d.detention_facility_code
        WHERE d.facility_state = 'MICHIGAN'
          AND NOT COALESCE(TRY_CAST(d.duplicate_drop_row AS BOOLEAN), FALSE)
          AND CAST(d.detainer_prepare_date AS DATE) BETWEEN DATE '{start_date:%Y-%m-%d}' AND DATE '{end_date:%Y-%m-%d}'
        """
    ).df()
    frame["request_id"] = source_event_ids(frame, "request")
    frame["detainer_prepare_date"] = pd.to_datetime(frame["detainer_prepare_date"])
    frame["detainer_prepare_month"] = frame["detainer_prepare_date"].dt.to_period("M").dt.to_timestamp()
    frame["outcome_group"] = frame["detainer_lift_reason"].map(outcome_group)
    frame["is_declined"] = frame["detainer_lift_reason"].eq(DECLINED)
    return frame


def summarize_agencies(requests: pd.DataFrame, reference_agency: str, *, group_col: str = "agency_name") -> pd.DataFrame:
    """Per-agency decline counts, rates under three denominators, and a test vs the reference.

    Rates:
      * ``declined_share_all`` – declined / all requests (blank outcomes in the denominator)
      * ``declined_share_resolved`` – declined / requests with a recorded outcome
      * ``declined_share_decided`` – declined / (declined + booked): the agency's
        choice between the two ICE-recorded agency responses
    """
    g = requests.groupby(group_col)
    out = g.agg(
        requests=("request_id", "size"),
        declined=("is_declined", "sum"),
        booked=("outcome_group", lambda s: int((s == "Booked into ICE custody").sum())),
        no_outcome=("outcome_group", lambda s: int((s == NO_OUTCOME).sum())),
        insufficient_notice=("outcome_group", lambda s: int((s == "Insufficient notice to ICE").sum())),
        identified_people=("unique_identifier", "nunique"),
    ).reset_index()
    out["resolved"] = out["requests"] - out["no_outcome"]
    out["decided"] = out["declined"] + out["booked"]
    for name, denom in [("all", "requests"), ("resolved", "resolved"), ("decided", "decided")]:
        out[f"declined_share_{name}"] = (out["declined"] / out[denom].where(out[denom] > 0)) * 100
    bounds = [wilson_interval(k, n) for k, n in zip(out["declined"], out["requests"])]
    out["ci_low_all"] = [b[0] * 100 for b in bounds]
    out["ci_high_all"] = [b[1] * 100 for b in bounds]
    ref = out.loc[out[group_col] == reference_agency]
    if ref.empty:
        raise ValueError(f"Reference agency {reference_agency!r} has no requests in the window")
    k_ref, n_ref = int(ref["declined"].iloc[0]), int(ref["requests"].iloc[0])
    out["fisher_p_vs_reference"] = [
        float("nan") if a == reference_agency else fisher_p_vs_reference(int(k), int(n), k_ref, n_ref)
        for a, k, n in zip(out[group_col], out["declined"], out["requests"])
    ]
    return out.sort_values(["declined_share_all", "requests"], ascending=[False, False]).reset_index(drop=True)


POST_REQUEST_ARRESTS_SQL = """
    WITH r AS (
        SELECT request_id, unique_identifier, detainer_prepare_date FROM {requests_view}
        WHERE unique_identifier IS NOT NULL
    ), arrests_by_person AS (
        SELECT r.request_id,
               COUNT(a.unique_identifier) FILTER (WHERE CAST(a.apprehension_date AS DATE) >= r.detainer_prepare_date) AS arrests_on_or_after,
               COUNT(a.unique_identifier) FILTER (WHERE CAST(a.apprehension_date AS DATE) <  r.detainer_prepare_date) AS arrests_before,
               MIN(CAST(a.apprehension_date AS DATE)) FILTER (WHERE CAST(a.apprehension_date AS DATE) >= r.detainer_prepare_date) AS first_arrest_date,
               ARG_MIN(a.apprehension_method_simple, a.apprehension_date) FILTER (WHERE CAST(a.apprehension_date AS DATE) >= r.detainer_prepare_date) AS first_arrest_method,
               ARG_MIN(a.apprehension_state_filled_in, a.apprehension_date) FILTER (WHERE CAST(a.apprehension_date AS DATE) >= r.detainer_prepare_date) AS first_arrest_state
        FROM r LEFT JOIN arrests a
          ON a.unique_identifier = r.unique_identifier
         AND NOT COALESCE(TRY_CAST(a.duplicate_drop_row AS BOOLEAN), FALSE)
        GROUP BY r.request_id
    ), stays_by_person AS (
        SELECT r.request_id,
               COUNT(s.unique_identifier) FILTER (WHERE CAST(s.stay_book_in_date_time AS DATE) >= r.detainer_prepare_date) AS stays_on_or_after,
               MIN(CAST(s.stay_book_in_date_time AS DATE)) FILTER (WHERE CAST(s.stay_book_in_date_time AS DATE) >= r.detainer_prepare_date) AS first_stay_book_in_date,
               ARG_MIN(s.stay_release_reason, s.stay_book_in_date_time) FILTER (WHERE CAST(s.stay_book_in_date_time AS DATE) >= r.detainer_prepare_date) AS first_stay_release_reason,
               ARG_MIN(s.final_order_yes_no, s.stay_book_in_date_time) FILTER (WHERE CAST(s.stay_book_in_date_time AS DATE) >= r.detainer_prepare_date) AS first_stay_final_order,
               ARG_MIN(s.departed_date, s.stay_book_in_date_time) FILTER (WHERE CAST(s.stay_book_in_date_time AS DATE) >= r.detainer_prepare_date) AS first_stay_departed_date
        FROM r LEFT JOIN detention_stays s ON s.unique_identifier = r.unique_identifier
        GROUP BY r.request_id
    )
    SELECT a.*, s.* EXCLUDE (request_id)
    FROM arrests_by_person a JOIN stays_by_person s USING (request_id)
"""


def load_post_request_outcomes(con, requests: pd.DataFrame) -> pd.DataFrame:
    """Join each identified request to the same person's later ICE arrests and detention stays.

    Matching is on the nonblank person identifier only; it describes what ICE data
    records for the person after the request, not a causal effect of the agency's
    response.  Requests with no person identifier are absent from the result.
    """
    con.register("_refusal_requests", requests[["request_id", "unique_identifier", "detainer_prepare_date"]])
    try:
        out = con.execute(POST_REQUEST_ARRESTS_SQL.format(requests_view="_refusal_requests")).df()
    finally:
        con.unregister("_refusal_requests")
    for column in ["first_arrest_date", "first_stay_book_in_date", "first_stay_departed_date"]:
        out[column] = pd.to_datetime(out[column], errors="coerce")
    return out
