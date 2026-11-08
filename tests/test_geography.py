"""Cross-county names must stay ambiguous before a geographic cohort is built."""
import duckdb
import pandas as pd

from deportation.geography import get_place_county_lookup, get_county_arrests


def test_county_candidates_aliases_and_arrest_row_filtering():
    con = duckdb.connect()
    crosswalk = pd.DataFrame([
        ['MI', 'Northville city, MI', '26125', 'Oakland MI'],
        ['MI', 'Northville city, MI', '26163', 'Wayne MI'],
        ['MI', 'Pontiac city, MI', '26125', 'Oakland MI'],
        ['MI', 'Pontiac city, MI', '26125', 'Oakland MI'],
        ['MI', 'Detroit city, MI', '26163', 'Wayne MI'],
        ['MI', '[not in a place]', '26125', 'Oakland MI'],
    ], columns=['State abbreviation', 'Place name', 'County FIPS code', 'County name'])
    aliases = pd.DataFrame([
        ['N. Ville', 'MI', 'Northville city', '26125', 'census_place_alias'],
        ['Waterford', 'MI', 'Waterford Township', '26125', 'township_or_unincorporated'],
        # An alias cannot override the second county of an existing key.
        ['Northville', 'MI', 'Northville city', '26125', 'census_place_alias'],
    ], columns=['raw_name', 'state_abbreviation', 'canonical_name', 'county_fips', 'match_type'])
    con.register('mcdc_place_counties', crosswalk)
    con.register('mi_place_aliases', aliases)
    lookup = get_place_county_lookup(con=con)
    indexed = lookup.set_index('city_key')
    assert indexed.loc['NORTHVILLE', 'county_count'] == 2
    assert indexed.loc['N VILLE', 'county_count'] == 2
    assert indexed.loc['PONTIAC', 'county_count'] == 1
    assert indexed.loc['WATERFORD', 'match_type'] == 'township_or_unincorporated'
    assert 'NOT IN A PLACE' not in indexed.index
    arrests = pd.DataFrame([
        ['Northville', 'MICHIGAN', '2025-01-01', 1],
        ['  n. ville ', 'MICHIGAN', '2025-01-02', 2],
        ['Pontiac', 'MICHIGAN', '2025-01-03', 3],
        ['Detroit', 'MICHIGAN', '2025-01-04', 4],
        ['Pontiac', 'ILLINOIS', '2025-01-05', 5],
        [None, 'MICHIGAN', '2025-01-06', 6],
    ], columns=['apprehension_city_common_case', 'apprehension_state_filled_in',
                'apprehension_date', 'row_original'])
    arrests['apprehension_date'] = pd.to_datetime(arrests.apprehension_date)
    arrests['event_landmark'] = 'ERO STREET ARREST'
    arrests['file_original'] = 'arrests'
    arrests['sheet_original'] = 'sheet'
    con.register('arrests', arrests)
    result = get_county_arrests('26125', lookup, 'MICHIGAN', con=con)
    assert len(result) == 3  # No join multiplication; same-name other state excluded.
    assert set(result.loc[result.county_status.eq('eligible'), 'row_original']) == {3}
    assert set(result.loc[result.county_status.eq('county_ambiguous'), 'row_original']) == {1, 2}
    assert result.loc[result.county_status.eq('county_ambiguous'), 'county_assignment_note'].notna().all()
    dated = get_county_arrests('26125', lookup, 'MICHIGAN', '2025-01-02', '2025-01-02', con=con)
    assert dated.row_original.tolist() == [2]
    con.close()
