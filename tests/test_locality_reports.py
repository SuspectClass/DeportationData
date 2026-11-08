import pandas as pd
import pytest

from deportation.locality_reports import (
    normalize_journey_city_keys,
    split_locality_arrest_candidates,
)


def test_split_locality_arrest_candidates_includes_ambiguous_rows():
    candidates = pd.DataFrame({
        "county_status": ["eligible", "eligible", "county_ambiguous"],
        "duplicate_drop_row": [False, True, False],
        "source_id": ["accepted", "duplicate", "ambiguous"],
    })

    result = split_locality_arrest_candidates(candidates)

    assert result.candidates.equals(candidates)
    assert result.accepted.source_id.tolist() == ["accepted", "ambiguous"]
    assert result.duplicates.source_id.tolist() == ["duplicate"]
    assert result.ambiguous.source_id.tolist() == ["ambiguous"]


def test_split_locality_arrest_candidates_rejects_unclassified_rows():
    candidates = pd.DataFrame({
        "county_status": ["unmatched"],
        "duplicate_drop_row": [False],
    })

    with pytest.raises(ValueError, match="unclassified county status"):
        split_locality_arrest_candidates(candidates)


def test_normalize_journey_city_keys_uses_source_key_and_aliases():
    arrests = pd.DataFrame({
        "unique_identifier": ["p1"],
        "file_original": ["file"],
        "sheet_original": ["sheet"],
        "row_original": [1],
        "city_key": ["PONTAIC"],
    })
    journeys = pd.DataFrame({
        "person_id": ["p1", "p1"],
        "file_original_arrest": ["file", "file"],
        "sheet_original_arrest": ["sheet", "sheet"],
        "row_original_arrest": [1, 1],
        "event_type": ["apprehension", "detention"],
        "city_key": [None, None],
    })
    aliases = pd.DataFrame({
        "raw_name": ["Pontaic"],
        "canonical_name": ["Pontiac city"],
    })

    result = normalize_journey_city_keys(journeys, arrests, aliases)

    assert result.city_key.tolist() == ["PONTIAC", "PONTAIC"]


def test_normalize_journey_city_keys_requires_join_keys():
    with pytest.raises(ValueError, match="Arrests missing columns"):
        normalize_journey_city_keys(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
