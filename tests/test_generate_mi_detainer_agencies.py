import pytest

from deportation.generate_mi_detainer_agencies import (
    AgencyType, Facility, Override, Overrides, agency_type, build, differences, load_overrides,
    merge_with_current_file)


@pytest.mark.parametrize("name, code, expected", [
    ("EXAMPLE COUNTY JAIL", "EXAMPMI", AgencyType.COUNTY_JAIL_SHERIFF),
    ("EXAMPLE POLICE DEPT", "EXPDMI", AgencyType.MUNICIPAL_POLICE),
    ("EXAMPLE CORR. FACILITY", "MIEXCF", AgencyType.STATE_CORRECTIONS),
    ("US MARSHAL - EXAMPLE", "USMEXMI", AgencyType.FEDERAL_OR_CONTRACT),
    ("EXAMPLE HOLDROOM", "EXHOLD", AgencyType.FEDERAL_OR_CONTRACT),
])
def test_agency_type_from_name(name, code, expected):
    assert agency_type(name, code) == expected


def _build(overrides=None):
    facilities = [Facility("EXPDMI", "EXAMPLE POLICE DEPT", "SPRINGFIELD", 1),
                  Facility("ALPHAMI", "ALPHA COUNTY JAIL", "NOWHERE", 5)]
    return build(facilities, {"26001": "Alpha County", "26003": "Beta County"}, {"SPRINGFIELD": "26003"},
                 Overrides(overrides or {}, {}))


def test_build_assigns_counties_and_orders_by_requests():
    built = _build()
    assert list(built.facility_code) == ["ALPHAMI", "EXPDMI"]
    assert list(built.county_name) == ["Alpha County", "Beta County"]
    assert list(built.agency_name) == ["Alpha County", "Example Police Dept"]


def test_overrides_replace_and_clear_values():
    built = _build({"EXPDMI": Override("Unknown", AgencyType.UNRESOLVED, "none")}).set_index("facility_code")
    assert built.loc["EXPDMI", ["agency_name", "county_name", "include_in_comparison"]].tolist() == \
        ["Unknown", "", "False"]


def test_current_order_is_kept_and_new_codes_are_reported():
    built = _build()
    current = built[built.facility_code == "EXPDMI"]
    merged = merge_with_current_file(built, current)
    assert list(merged.facility_code) == ["EXPDMI", "ALPHAMI"]
    assert [line.split(":")[0] for line in differences(merged, current)] == ["new code, check it"]


@pytest.mark.parametrize("rows", ["city,A,,,Alpha,\n", "city,A,,,Alpha,one\ncity,A,,,Beta,two\n",
                                  "facility,A,,no_such_type,,one\n"])
def test_bad_overrides_are_refused(tmp_path, rows):
    path = tmp_path / "overrides.csv"
    path.write_text("key_type,key,agency_name,agency_type,county,reason\n" + rows)
    with pytest.raises(ValueError):
        load_overrides(path)
