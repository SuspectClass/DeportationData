import pandas as pd
import pytest

from deportation.journeys import summarize_stage_locations


def test_summarize_stage_locations_counts_journeys_people_and_share():
    journeys = pd.DataFrame([
        {"journey_id": "j1", "person_id": "p1", "stop_order": 1, "location": "North Lake", "facility_code": "NL"},
        {"journey_id": "j2", "person_id": "p1", "stop_order": 1, "location": "North Lake", "facility_code": "NL"},
        {"journey_id": "j3", "person_id": "p2", "stop_order": 1, "location": "Calhoun", "facility_code": "CA"},
        {"journey_id": "j4", "person_id": "p3", "stop_order": 0, "location": "Pontiac", "facility_code": None},
    ])
    result = summarize_stage_locations(journeys, 1)
    assert result.Location.tolist() == ["North Lake", "Calhoun"]
    assert result.Journeys.tolist() == [2, 1]
    assert result["Unique people"].tolist() == [1, 1]
    assert result["Share of stage journeys"].tolist() == [66.7, 33.3]


def test_summarize_stage_locations_empty_and_validation():
    columns = ["journey_id", "person_id", "stop_order", "location", "facility_code"]
    empty = summarize_stage_locations(pd.DataFrame(columns=columns), 1)
    assert empty.empty
    assert list(empty.columns) == ["Location", "Facility code", "Journeys", "Unique people", "Share of stage journeys"]
    with pytest.raises(ValueError, match="missing required columns"):
        summarize_stage_locations(pd.DataFrame(columns=["journey_id"]), 1)
