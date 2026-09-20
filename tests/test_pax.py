import pandas as pd
import pytest

from deportation.db import get_db
from deportation.pax import (
    first_target_stints,
    get_facility_stay_paths,
    get_oakland_jail_arrests,
    pax_facility_mapping,
)


def test_pax_facility_mapping_keeps_monroe_components():
    mapping = pax_facility_mapping()
    assert set(mapping.loc[mapping.facility_group.eq("Monroe County Jail"), "facility_code"]) == {
        "MONROMI",
        "MNROEMI",
    }
    assert mapping.provisional.all()


def test_first_target_stints_deduplicates_person_stay():
    paths = pd.DataFrame(
        [
            {"unique_identifier": "p1", "stay_ID": "s1", "stint_order": 2, "is_target_facility": True},
            {"unique_identifier": "p1", "stay_ID": "s1", "stint_order": 1, "is_target_facility": True},
            {"unique_identifier": "p1", "stay_ID": "s2", "stint_order": 1, "is_target_facility": True},
            {"unique_identifier": "p2", "stay_ID": "s3", "stint_order": 1, "is_target_facility": False},
        ]
    )
    result = first_target_stints(paths)
    assert result[["unique_identifier", "stay_ID", "stint_order"]].to_dict("records") == [
        {"unique_identifier": "p1", "stay_ID": "s1", "stint_order": 1},
        {"unique_identifier": "p1", "stay_ID": "s2", "stint_order": 1},
    ]


def test_pax_extracts_small_date_filtered_cohorts():
    con = get_db()
    arrests = get_oakland_jail_arrests("2025-01-01", "2025-01-31", con=con)
    assert (arrests.apprehension_date >= pd.Timestamp("2025-01-01")).all()
    assert (arrests.apprehension_date <= pd.Timestamp("2025-01-31")).all()

    paths = get_facility_stay_paths(["CALHOMI"], "2025-01-01", "2025-01-31", con=con)
    assert not paths.empty
    assert paths.is_target_facility.any()
    assert paths.groupby(["unique_identifier", "stay_ID"]).size().max() >= 1


def test_pax_rejects_reversed_dates():
    with pytest.raises(ValueError, match="on or before"):
        get_oakland_jail_arrests("2025-02-01", "2025-01-01", con=get_db())
