import duckdb
import pandas as pd

from deportation.novi_cohorts import cohort_overlap, get_novi_city_arrests, get_novi_pd_arrests


def _con():
    con = duckdb.connect()
    rows = [
        # id, city, landmark, method, date, dup
        ("p1", "Novi", "NOVI, MI", "CAP Local Incarceration", "2025-02-17", False),   # city + PD
        ("p2", "Ypsilanti", "NOVI, MI", "Non-Custodial Arrest", "2025-08-14", False), # city only
        ("p3", "Novi", "ERO STREET ARREST", "Custodial Arrest", "2026-01-25", False), # city, not PD
        ("p4", "Casnovia", "GRM", "Non-Custodial Arrest", "2023-03-24", False),       # neither
        ("p5", "Novi", "NOVI, MI", "Custodial Arrest", "2026-01-06", True),           # duplicate
        ("p6", "Detroit", "DETROIT, MI", "Custodial Arrest", "2026-02-03", False),    # pickup only
        ("p7", "Pontiac", "JAIL", "CAP Local Incarceration", "2024-01-18", False),    # 29 days after detainer: too long
        ("p10", "Pontiac", "JAIL", "CAP Local Incarceration", "2026-05-08", False),   # 7 days after: boundary, included
        ("p8", "Novi", "NOVI, MI", "Custodial Arrest", "2026-02-02", False),          # city + PD (landmark)
    ]
    arrests = pd.DataFrame(rows, columns=[
        "unique_identifier", "apprehension_city_common_case", "event_landmark",
        "apprehension_method", "apprehension_date", "duplicate_drop_row"])
    arrests["apprehension_date"] = pd.to_datetime(arrests.apprehension_date).dt.date
    arrests["apprehension_state_filled_in"] = "MICHIGAN"
    arrests["file_original"] = "f"
    arrests["sheet_original"] = "s"
    arrests["row_original"] = range(len(arrests))
    detainers = pd.DataFrame({
        "unique_identifier": ["p1", "p6", "p7", "p9", "p10"],
        "detention_facility_code": ["NVIPDMI"] * 5,
        "detainer_prepare_date": pd.to_datetime(["2025-02-16", "2026-02-01", "2023-12-20", "2025-01-01", "2026-05-01"]),
        "duplicate_drop_row": [False] * 5,
    })
    con.register("arrests", arrests)
    con.register("detainers", detainers)
    return con


def test_city_cohort_uses_exact_city_or_landmark_and_excludes_duplicates():
    city = get_novi_city_arrests(_con())
    assert sorted(city.unique_identifier) == ["p1", "p2", "p3", "p8"]
    basis = dict(zip(city.unique_identifier, city.novi_match_basis))
    assert basis == {"p1": "city and landmark", "p2": "landmark only",
                     "p3": "city only", "p8": "city and landmark"}


def test_pd_cohort_is_local_custody_arrests_labeled_by_any_date_detainer():
    pd_cohort = get_novi_pd_arrests(_con())
    evidence = dict(zip(pd_cohort.unique_identifier, pd_cohort.pd_evidence))
    # p6 (detainer, but Detroit street-style arrest) and p7/p10 (other agencies) are not local custody in Novi.
    assert evidence == {
        "p1": "local-custody arrest with Novi PD detainer",
        "p8": "local-custody arrest, no Novi PD detainer",
    }


def test_cohort_overlap_counts_records_and_people():
    con = _con()
    overlap = cohort_overlap(get_novi_city_arrests(con), get_novi_pd_arrests(con))
    assert overlap == {"city_records": 4, "pd_records": 2, "both_records": 2,
                       "city_people": 4, "pd_people": 2, "both_people": 2}
