"""Spreadsheet-ready CAFE event tables and checks against the canonical Sankey."""
from hashlib import sha256
import json

import pandas as pd

from .journeys import summarize_journey_flows

SOURCE = ['file_original', 'sheet_original', 'row_original']



def source_event_ids(frame, prefix):
    """Stable source-row IDs; person IDs are optional, source coordinates are not."""
    if frame[SOURCE].isna().any(axis=None):
        raise ValueError(f'{prefix}: missing source coordinates')
    if frame.duplicated(SOURCE).any():
        raise ValueError(f'{prefix}: repeated source coordinates')
    return frame[SOURCE].apply(
        lambda row: prefix + '_' + sha256(json.dumps([str(v) for v in row]).encode()).hexdigest(), axis=1
    )


def _assert_eligible(frame, key):
    if not frame['include_in_analysis'].eq(True).all():
        raise ValueError(f'{key}: ineligible exported row')
    for field in ['duplicate_drop_row', 'arrest_duplicate_drop_row', 'detainer_duplicate_drop_row']:
        if field in frame and frame[field].fillna(False).astype(bool).any():
            raise ValueError(f'{key}: source duplicate marked for removal')
    keys = [key] if isinstance(key, str) else key
    if frame[keys].isna().any(axis=None) or frame.duplicated(keys).any():
        raise ValueError(f'{keys}: missing or repeated row key')


def _month(values):
    return pd.to_datetime(values).dt.strftime('%Y-%m')


def build_detainer_requests(detainers, start_date, end_date, *, table=None, return_table=False):
    """Retain one source request per in-window row and define its export schema.

    When ``return_table`` is true, return ``(frame, table)`` so callers can use
    the same field definitions for validation, export, and documentation.
    """
    out = detainers.loc[pd.to_datetime(detainers.detainer_prepare_date).between(start_date, end_date)].copy()
    out['request_id'] = source_event_ids(out, 'request')
    out['include_in_analysis'] = True
    out['detainer_prepare_month'] = _month(out.detainer_prepare_date)
    reasons = out.detainer_lift_reason
    out['disposition_group'] = reasons.where(reasons.isin(['Booked into Detention', 'Detainer Declined by LEA']), 'Other')
    out.loc[reasons.fillna('').str.strip().eq(''), 'disposition_group'] = 'Missing / Unspecified'
    criminality = out.detainer_prepared_criminality.fillna('').str.strip()
    out['criminality_group'] = criminality.where(criminality.isin([
        '1 Convicted Criminal', '2 Pending Criminal Charges', '3 Other Immigration Violator'
    ]), 'Missing / Unknown')
    selected_columns = table.column_names if table is not None else ['include_in_analysis', 'request_id', 'unique_identifier', 'detainer_prepare_date', 'detainer_prepare_month', 'detainer_lift_reason', 'detainer_prepared_criminality', 'detainer_type', 'detention_facility', 'detention_facility_code', 'facility_city', 'facility_state', 'conviction', 'most_serious_conviction_charge', 'msc_charge_code', 'disposition_group', 'criminality_group', 'duplicate_drop_row', 'file_original', 'sheet_original', 'row_original']
    out = out[list(selected_columns)].sort_values(['detainer_prepare_date', 'request_id']).reset_index(drop=True)
    _assert_eligible(out, 'request_id')
    return (out, table) if return_table else out


def canonical_journey_labels(chart_journeys, flows, max_stops=3):
    """Create per-arrest stage labels using the very same flow/endpoint function.

    Stages after an endpoint stay blank; stage four is the remaining-records /
    outcome column. Check that spreadsheet grouping reproduces every chart edge.
    """
    rows, individual_edges = [], []
    for journey_id, group in chart_journeys.groupby('journey_id', sort=True):
        edges = summarize_journey_flows(group, max_stops=max_stops, top_n=100)
        individual_edges.append(edges)
        row = {'journey_id': journey_id}
        for edge in edges.itertuples(index=False):
            for stage, label in [(edge.source_stage, edge.source_label), (edge.target_stage, edge.target_label)]:
                name = 'entry_location' if stage == 0 else f'stint_{stage}_location' if stage <= max_stops else 'remaining_location'
                row[name] = label
        full_edges = summarize_journey_flows(group, max_stops=max(1, int(group.stop_order.max())), top_n=100)
        row['journey_outcome'] = full_edges.sort_values('target_stage').iloc[-1].target_label
        rows.append(row)
    keys = [c for c in flows if c != 'journeys']
    reproduced = pd.concat(individual_edges, ignore_index=True).groupby(keys, as_index=False).journeys.sum()
    pd.testing.assert_frame_equal(
        flows.sort_values(keys).reset_index(drop=True),
        reproduced.sort_values(keys).reset_index(drop=True), check_dtype=False,
    )
    return pd.DataFrame(rows).reindex(columns=[
        'journey_id', 'entry_location',
        *[f'stint_{stage}_location' for stage in range(1, max_stops + 1)],
        'remaining_location', 'journey_outcome',
    ])


def build_arrests(arrests, journey_arrests, chart_labels, canonical_journeys, *, table=None, return_table=False):
    """Keep the full Q4/Q5 cohort and define its analyst-facing table schema.

    ``journey_status`` distinguishes the full arrest cohort from the smaller
    set with the source coordinates required for a canonical journey.
    """
    out = arrests.copy()
    out['arrest_id'] = source_event_ids(out, 'arrest')
    out['include_in_analysis'] = True
    mapping = journey_arrests[[*SOURCE, 'journey_id', 'start_location']]
    out = out.merge(mapping, on=SOURCE, how='left', validate='one_to_one')
    out = out.merge(chart_labels, on='journey_id', how='left', validate='many_to_one')
    out['journey_status'] = out.journey_id.notna().map({True: 'Included', False: 'Excluded: missing person ID or no canonical source match'})
    out['apprehension_month'] = _month(out.apprehension_date)
    out['arrest_setting'] = out['q5_jail_group']
    out['detainer_timing_category'] = out['detainer_date_relationship']
    out['any_detainer_booked_into_detention'] = out['detainer_booked_into_detention']
    canonical = canonical_journeys.loc[canonical_journeys.stop_order.eq(0), [
        'journey_id', 'has_detention_stay', 'recorded_stints', 'expected_stints',
        'order_uncertain', 'booking_before_apprehension', 'stint_count_mismatch'
    ]]
    out = out.merge(canonical, on='journey_id', how='left', validate='many_to_one')
    selected_columns = table.column_names if table is not None else ['include_in_analysis', 'arrest_id', 'journey_id', 'unique_identifier', 'apprehension_date', 'apprehension_month', 'apprehension_date_time', 'apprehension_city_common_case', 'apprehension_city_original', 'apprehension_state_filled_in', 'event_landmark', 'apprehension_method', 'apprehension_method_simple', 'apprehension_criminality', 'arrest_setting', 'county_status', 'candidate_counties', 'match_type', 'detainer_timing_category', 'detainer_candidate_count', 'any_detainer_booked_into_detention', 'detainer_lift_reasons', 'detainer_first_date', 'detainer_last_date', 'start_location', 'journey_status', 'entry_location', 'stint_1_location', 'stint_2_location', 'stint_3_location', 'remaining_location', 'journey_outcome', 'has_detention_stay', 'recorded_stints', 'expected_stints', 'order_uncertain', 'booking_before_apprehension', 'stint_count_mismatch', 'duplicate_drop_row', 'file_original', 'sheet_original', 'row_original']
    out = out[list(selected_columns)].sort_values(['apprehension_date', 'arrest_id']).reset_index(drop=True)
    _assert_eligible(out, 'arrest_id')
    return (out, table) if return_table else out


def build_stints(canonical_journeys, arrests, *, table=None, return_table=False):
    """Canonical facility visits with an analyst-facing export schema."""
    out = canonical_journeys.loc[canonical_journeys.event_type.eq('detention')].copy()
    out = out.rename(columns={'person_id': 'unique_identifier', 'stay_id': 'stay_ID', 'stint_id': 'stint_ID',
        'stop_order': 'stint_order', 'location': 'detention_facility', 'facility_code': 'detention_facility_code',
        'entered_at': 'book_in_date_time', 'left_at': 'book_out_date_time',
        'stint_release_reason': 'detention_release_reason',
        'file_original_stint': 'file_original', 'sheet_original_stint': 'sheet_original', 'row_original_stint': 'row_original'})
    context = arrests[['journey_id', 'arrest_id', 'apprehension_month', 'apprehension_city_common_case',
                       'event_landmark', 'arrest_setting', 'start_location', 'journey_outcome']].dropna(subset=['journey_id'])
    out = out.merge(context, on='journey_id', validate='many_to_one')
    out['include_in_analysis'] = True
    out['book_in_month'] = _month(out.book_in_date_time)
    out['duplicate_drop_row'] = False  # Canonical builder excludes flagged source stints.
    selected_columns = table.column_names if table is not None else ['include_in_analysis', 'journey_id', 'arrest_id', 'unique_identifier', 'stay_ID', 'stint_ID', 'stint_order', 'apprehension_date', 'apprehension_month', 'book_in_date_time', 'book_in_month', 'book_out_date_time', 'detention_facility', 'detention_facility_code', 'city', 'state', 'county', 'stay_book_out_date_time', 'stay_release_reason', 'detention_release_reason', 'apprehension_city_common_case', 'event_landmark', 'arrest_setting', 'start_location', 'journey_outcome', 'order_uncertain', 'booking_before_apprehension', 'stint_count_mismatch', 'duplicate_drop_row', 'file_original', 'sheet_original', 'row_original', 'file_original_arrest', 'sheet_original_arrest', 'row_original_arrest']
    out = out[list(selected_columns)].sort_values(['journey_id', 'stint_order']).reset_index(drop=True)
    _assert_eligible(out, ['journey_id', 'stint_order'])
    if out.duplicated(['journey_id', 'stay_ID', 'stint_ID']).any():
        raise ValueError('Repeated stint within a journey')
    return (out, table) if return_table else out


def build_matches(
    arrests, detainers, *, facility_label='Oakland County Jail', table=None,
    return_table=False,
):
    """All dated requests for a person at the selected facility; no temporal/cause inference.

    Mirrors Q4's existing all-available-dates rule, including before the reporting
    window and after the arrest. Missing dates/people cannot be candidate pairs.
    """
    requests = detainers.loc[detainers.unique_identifier.notna() & detainers.unique_identifier.astype(str).str.strip().ne('')
                              & pd.to_datetime(detainers.detainer_prepare_date).notna()].copy()
    requests['request_id'] = source_event_ids(requests, 'request')
    requests['detainer_prepare_month'] = _month(requests.detainer_prepare_date)
    a_columns = ['arrest_id', 'journey_id', 'unique_identifier', 'apprehension_date', 'apprehension_month',
                 'apprehension_city_common_case', 'event_landmark', 'apprehension_method', 'arrest_setting',
                 'duplicate_drop_row', *SOURCE]
    d_columns = ['request_id', 'unique_identifier', 'detainer_prepare_date', 'detainer_prepare_month',
                 'detainer_lift_reason', 'detainer_prepared_criminality', 'detainer_type',
                 'detention_facility', 'detention_facility_code', 'duplicate_drop_row', *SOURCE]
    left = arrests.loc[arrests.unique_identifier.notna() & arrests.unique_identifier.astype(str).str.strip().ne(''), a_columns]
    out = left.merge(requests[d_columns], on='unique_identifier', how='inner', suffixes=('_arrest', '_detainer'), validate='many_to_many')
    out['include_in_analysis'] = True
    delta = pd.to_datetime(out.detainer_prepare_date) - pd.to_datetime(out.apprehension_date)
    out['detainer_days_from_arrest'] = delta.dt.days
    out['detainer_timing_category'] = 'detainer same date as arrest'
    out.loc[delta.dt.days.lt(0), 'detainer_timing_category'] = 'detainer before arrest'
    out.loc[delta.dt.days.gt(0), 'detainer_timing_category'] = 'detainer after arrest'
    out['match_rule'] = f'Same nonblank person identifier; {facility_label}; known preparation date; all available dates; not a causal link'
    out = out.rename(columns={'duplicate_drop_row_arrest': 'arrest_duplicate_drop_row',
                              'duplicate_drop_row_detainer': 'detainer_duplicate_drop_row'})
    columns = ['include_in_analysis', 'arrest_id', 'request_id', 'journey_id', 'unique_identifier',
        'apprehension_date', 'apprehension_month', 'detainer_prepare_date', 'detainer_prepare_month',
        'apprehension_city_common_case', 'event_landmark', 'apprehension_method', 'arrest_setting',
        'detainer_lift_reason', 'detainer_prepared_criminality', 'detainer_type', 'detention_facility',
        'detention_facility_code', 'detainer_timing_category', 'detainer_days_from_arrest', 'match_rule',
        'arrest_duplicate_drop_row', 'detainer_duplicate_drop_row',
        *[f'{field}_{suffix}' for suffix in ['arrest', 'detainer'] for field in SOURCE]]
    selected_columns = table.column_names if table is not None else ['include_in_analysis', 'arrest_id', 'request_id', 'journey_id', 'unique_identifier',
        'apprehension_date', 'apprehension_month', 'detainer_prepare_date', 'detainer_prepare_month',
        'apprehension_city_common_case', 'event_landmark', 'apprehension_method', 'arrest_setting',
        'detainer_lift_reason', 'detainer_prepared_criminality', 'detainer_type', 'detention_facility',
        'detention_facility_code', 'detainer_timing_category', 'detainer_days_from_arrest', 'match_rule',
        'arrest_duplicate_drop_row', 'detainer_duplicate_drop_row',
        *[f'{field}_{suffix}' for suffix in ['arrest', 'detainer'] for field in SOURCE]]
    out = out[list(selected_columns)].sort_values(['apprehension_date', 'arrest_id', 'detainer_prepare_date', 'request_id']).reset_index(drop=True)
    _assert_eligible(out, ['arrest_id', 'request_id'])
    counts = out.groupby('arrest_id').size().reindex(arrests.arrest_id, fill_value=0)
    if counts.tolist() != arrests.detainer_candidate_count.tolist():
        raise ValueError('Candidate matches do not reproduce the arrest-level detainer counts')
    booked = out.detainer_lift_reason.eq('Booked into Detention').groupby(out.arrest_id).any().reindex(arrests.arrest_id, fill_value=False)
    if booked.tolist() != arrests.any_detainer_booked_into_detention.tolist():
        raise ValueError('Candidate matches do not reproduce booked-outcome overlap')
    return (out, table) if return_table else out
