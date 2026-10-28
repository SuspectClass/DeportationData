import pandas as pd
from types import SimpleNamespace

from deportation.origins import (
    audit_landmark,
    build_origin_lookup,
    geocode_origin,
    normalize_census_place_key,
    normalize_place_key,
    origin_category,
)


def test_normalization_preserves_words_and_removes_census_suffixes():
    assert normalize_place_key("St. Louis") == "ST LOUIS"
    assert normalize_census_place_key("Bay City city, MI") == "BAY CITY"
    assert normalize_census_place_key("Traverse City, MI") == "TRAVERSE CITY"
    assert normalize_census_place_key("Traverse City city, MI") == "TRAVERSE CITY"
    assert normalize_census_place_key("Pontiac city, MI") == "PONTIAC"


def test_lookup_retains_ambiguous_counties_and_inherits_aliases():
    places = pd.DataFrame([
        ["MI", "Northville city, MI", "Wayne", "26163"],
        ["MI", "Northville city, MI", "Oakland", "26125"],
        ["MI", "Pontiac city, MI", "Oakland", "26125"],
    ], columns=["st", "place", "county", "fips"])
    aliases = pd.DataFrame([
        ["N. Ville", "MI", "Northville city", "", "census_place_alias"],
        ["Waterford", "MI", "Waterford Township", "26125", "township_or_unincorporated"],
    ], columns=["raw_name", "state_abbreviation", "canonical_name", "county_fips", "match_type"])
    lookup, county_names = build_origin_lookup(places, aliases)
    assert {f for f, _ in lookup[("MI", "NORTHVILLE")]} == {"26125", "26163"}
    assert {f for f, _ in lookup[("MI", "N VILLE")]} == {"26125", "26163"}
    assert lookup[("MI", "WATERFORD")] == {("26125", "Oakland")}
    assert county_names["26125"] == "Oakland"


def _row(**kwargs):
    defaults = dict(
        link_status="linked_arrest",
        apprehension_city_common_case="Pontiac",
        apprehension_city_original="Pontiac",
        apprehension_state_filled_in="MICHIGAN",
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def test_geocode_origin_distinguishes_missing_unmatched_and_ambiguous():
    lookup = {("MI", "PONTIAC"): {("26125", "Oakland")}, ("MI", "NORTHVILLE"): {("26125", "Oakland"), ("26163", "Wayne")}}
    matched = geocode_origin(_row(), lookup)
    assert matched["geography_status"] == "matched_county"
    assert matched["origin_county_fips"] == "26125"
    ambiguous = geocode_origin(_row(apprehension_city_common_case="Northville"), lookup)
    assert ambiguous["geography_status"] == "multi_county_city"
    missing = geocode_origin(_row(apprehension_city_common_case=None, apprehension_city_original=None), lookup)
    assert missing["geography_status"] == "missing_geography"
    unmatched = geocode_origin(_row(apprehension_city_common_case="Nowhere"), lookup)
    assert unmatched["geography_status"] == "unmatched_city"


def test_origin_category_keeps_known_out_of_state_separate_from_unresolved():
    assert origin_category(_row(origin_state_abbreviation="OH", geography_status="unmatched_city"), "26125") == "out_of_state"
    assert origin_category(_row(origin_state_abbreviation="MI", geography_status="unmatched_city"), "26125") == "unresolved"
    assert origin_category(_row(origin_state_abbreviation="MI", geography_status="matched_county", origin_county_fips="26125"), "26125") == "same_county_as_destination"
    assert origin_category(_row(origin_state_abbreviation="MI", geography_status="matched_county", origin_county_fips="26163"), "26125") == "other_michigan_county"
    assert origin_category(_row(link_status="no_linked_arrest", geography_status="no_linked_arrest"), "26125") == "unresolved"


def test_landmark_audit_marks_conflict_and_compatible_ambiguity():
    counties = {"26125": "Oakland"}
    landmarks = {"OAKLAND COUNTY JAIL, PONTIAC, MI": "26125"}
    assert audit_landmark(_row(event_landmark="OAKLAND COUNTY JAIL, PONTIAC, MI", origin_county_fips="26125", origin_state_abbreviation="MI", geography_status="matched_county"), landmarks, counties)["city_landmark_audit_status"] == "consistent"
    assert audit_landmark(_row(event_landmark="OAKLAND COUNTY JAIL, PONTIAC, MI", origin_county_fips="26163", origin_state_abbreviation="MI", geography_status="matched_county"), landmarks, counties)["city_landmark_audit_status"] == "city_landmark_conflict"
    assert audit_landmark(_row(event_landmark="OAKLAND COUNTY JAIL, PONTIAC, MI", origin_county_fips="26125; 26163", origin_state_abbreviation="MI", geography_status="multi_county_city"), landmarks, counties)["city_landmark_audit_status"] == "compatible_but_city_ambiguous"
