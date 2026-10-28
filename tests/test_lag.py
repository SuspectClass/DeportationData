import pandas as pd
import pytest

from deportation.lag import build_north_lake_lag_observations


def _entry(**overrides):
    row = {
        "unique_identifier": "person-1", "stay_ID": "stay-1", "stint_order": 1,
        "detention_facility_code": "CALHOUN", "detention_facility_group": "Calhoun",
        "detention_facility": "Calhoun Jail", "book_in_date_time": "2025-01-01",
        "book_out_date_time": "2025-01-03", "sequence_uncertain": False,
    }
    row.update(overrides)
    return row


def _stint(**overrides):
    row = {
        "unique_identifier": "person-1", "stay_ID": "stay-1", "stint_order": 1,
        "stint_ID": "stint-1", "detention_facility_code": "CALHOUN",
        "book_in_date_time": "2025-01-01", "book_out_date_time": "2025-01-03",
    }
    row.update(overrides)
    return row


def test_selects_first_later_north_lake_stint_and_calculates_lags():
    entries = pd.DataFrame([_entry()])
    paths = pd.DataFrame([
        _stint(),
        _stint(stint_order=2, stint_ID="stint-2", detention_facility_code="NRLKCMI",
               book_in_date_time="2025-01-05"),
        _stint(stint_order=3, stint_ID="stint-3", detention_facility_code="NRLKCMI",
               book_in_date_time="2025-01-10"),
    ])
    result = build_north_lake_lag_observations(entries, paths, "NRLKCMI")
    row = result.iloc[0]
    assert row.north_lake_stint_observed
    assert row.transfer_type == "direct"
    assert row.intervening_stints == 0
    assert row.days_jail_entry_to_north_lake == pytest.approx(4)
    assert row.days_jail_exit_to_north_lake == pytest.approx(2)


def test_does_not_cross_stays_and_retains_unobserved_entry():
    entries = pd.DataFrame([_entry(), _entry(unique_identifier="person-2", stay_ID="stay-2")])
    paths = pd.DataFrame([
        _stint(),
        _stint(stint_order=2, stint_ID="stint-2", detention_facility_code="OTHER",
               book_in_date_time="2025-01-04"),
        _stint(unique_identifier="person-2", stay_ID="stay-1", stint_order=2,
               stint_ID="stint-3", detention_facility_code="NRLKCMI", book_in_date_time="2025-01-05"),
        _stint(unique_identifier="person-2", stay_ID="stay-2", stint_order=1,
               stint_ID="stint-4", detention_facility_code="CALHOUN", book_in_date_time="2025-01-01"),
    ])
    result = build_north_lake_lag_observations(entries, paths, "NRLKCMI")
    assert result.loc[result.person_id == "person-1", "north_lake_stint_observed"].eq(False).all()
    assert result.loc[result.person_id == "person-2", "north_lake_stint_observed"].eq(False).all()


def test_validates_required_columns():
    with pytest.raises(ValueError, match="county_jail_entries is missing"):
        build_north_lake_lag_observations(pd.DataFrame(), pd.DataFrame(), "NRLKCMI")
