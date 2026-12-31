from dataclasses import replace

import duckdb
import pandas as pd

from deportation.city_detentions import City, detention_overlap, get_city_detentions, get_police_custody_detentions

CITY = City(name="Springfield", state_name="Michigan", state_abbreviation="MI", county_fips="26000",
            landmarks=("SPRINGFIELD, MI",), police_facility_code="SPRPD")


def _con():
    con = duckdb.connect()
    rows = [
        # id, city, landmark, method, date, duplicate, state
        ("p1", "Springfield", "SPRINGFIELD, MI", "CAP Local Incarceration", "2025-02-17", False, "MICHIGAN"),
        ("p2", "Elsewhere", "Springfield, MI", "Non-Custodial Arrest", "2025-08-14", False, "MICHIGAN"),
        ("p3", "Springfield", "ERO STREET ARREST", "Custodial Arrest", "2026-01-25", False, "MICHIGAN"),
        ("p4", "West Springfield", "OTHER", "Non-Custodial Arrest", "2023-03-24", False, "MICHIGAN"),
        ("p5", "Springfield", "SPRINGFIELD, MI", "Custodial Arrest", "2026-01-06", True, "MICHIGAN"),
        ("p6", "Springfield", "SPRINGFIELD, MI", "Custodial Arrest", "2026-01-07", False, "OHIO"),
        ("p7", "Elsewhere", "JAIL", "CAP Local Incarceration", "2024-01-18", False, "MICHIGAN"),
        ("p8", "Springfield", "SPRINGFIELD, MI", "Custodial Arrest", "2026-02-02", False, "MICHIGAN"),
        ("p9", "Springfield", None, "CAP Local Incarceration", "2026-03-02", False, "MICHIGAN"),
    ]
    arrests = pd.DataFrame(rows, columns=[
        "unique_identifier", "apprehension_city_common_case", "event_landmark", "apprehension_method",
        "apprehension_date", "duplicate_drop_row", "apprehension_state_filled_in"])
    arrests["apprehension_date"] = pd.to_datetime(arrests.apprehension_date).dt.date
    arrests["file_original"] = "f"
    arrests["sheet_original"] = "s"
    arrests["row_original"] = range(len(arrests))
    detainers = pd.DataFrame({
        "unique_identifier": ["p1", "p7", "p8"],
        "detention_facility_code": ["SPRPD", "SPRPD", "OTHER"],
        "duplicate_drop_row": [False, False, False],
    })
    con.register("arrests", arrests)
    con.register("detainers", detainers)
    return con


def test_city_detentions_match_city_or_landmark_in_the_state_without_duplicates():
    found = get_city_detentions(_con(), CITY)
    assert dict(zip(found.unique_identifier, found.detention_match_basis)) == {
        "p1": "city and landmark", "p2": "landmark only", "p3": "city only",
        "p8": "city and landmark", "p9": "city only"}
    assert set(found.city_key) == {"springfield"}


def test_police_custody_is_inferred_from_method_and_landmark_and_labeled_by_detainer():
    found = get_police_custody_detentions(_con(), CITY)
    assert dict(zip(found.unique_identifier, found.has_police_detainer)) == {"p1": True, "p8": False, "p9": False}


def test_city_without_a_police_facility_code_has_no_detainer_matches():
    found = get_police_custody_detentions(_con(), replace(CITY, police_facility_code=None))
    assert not found.has_police_detainer.any()


def test_city_with_no_records_gives_empty_results_and_zero_counts():
    nowhere = replace(CITY, name="Nowhere", landmarks=("NOWHERE, MI",))
    city = get_city_detentions(_con(), nowhere)
    custody = get_police_custody_detentions(_con(), nowhere)
    assert set(detention_overlap(city, custody).values()) == {0}


def test_overlap_counts_records_and_people():
    con = _con()
    overlap = detention_overlap(get_city_detentions(con, CITY), get_police_custody_detentions(con, CITY))
    assert overlap == {"city_records": 5, "custody_records": 3, "both_records": 3,
                       "city_people": 5, "custody_people": 3, "both_people": 3}
