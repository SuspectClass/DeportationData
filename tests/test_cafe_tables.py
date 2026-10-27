"""Protect event grain and the canonical Sankey-to-sheet correspondence."""
import pandas as pd
import pytest

from deportation.cafe_tables import canonical_journey_labels, source_event_ids, build_detainer_requests
from deportation.journeys import summarize_journey_flows


def test_canonical_labels_end_at_first_endpoint_and_reconcile_edges():
    rows = [
        dict(journey_id='a', stop_order=0, event_type='apprehension', location='Pontiac', facility_code=None,
             has_detention_stay=False, stay_book_out_date_time=pd.NaT, stay_release_reason=None),
        dict(journey_id='b', stop_order=0, event_type='apprehension', location='Jail', facility_code=None,
             has_detention_stay=True, stay_book_out_date_time=pd.Timestamp('2026-02-04'), stay_release_reason='Removed'),
        dict(journey_id='b', stop_order=1, event_type='detention', location='Facility', facility_code='F',
             has_detention_stay=True, stay_book_out_date_time=pd.Timestamp('2026-02-04'), stay_release_reason='Removed'),
    ]
    journeys = pd.DataFrame(rows)
    flows = summarize_journey_flows(journeys, max_stops=3, top_n=100)
    result = canonical_journey_labels(journeys, flows).set_index('journey_id')
    assert result.loc['a', 'stint_1_location'] == 'No linked detention stay'
    assert pd.isna(result.loc['a', 'stint_2_location'])
    assert result.loc['b', 'stint_1_location'] == 'Facility'
    assert result.loc['b', 'stint_2_location'] == 'Recorded exit: Removed'
    assert result.loc['b', 'journey_outcome'] == 'Recorded exit: Removed'
    altered = flows.copy()
    altered.loc[0, 'journeys'] += 1
    with pytest.raises(AssertionError):
        canonical_journey_labels(journeys, altered)


def test_source_ids_do_not_require_a_person_and_reject_repeated_source_rows():
    frame = pd.DataFrame(dict(file_original=['a'], sheet_original=['sheet'], row_original=[1], unique_identifier=[None]))
    assert source_event_ids(frame, 'request').iloc[0] == source_event_ids(frame.copy(), 'request').iloc[0]
    with pytest.raises(ValueError, match='repeated source'):
        source_event_ids(pd.concat([frame, frame]), 'request')


def test_request_rows_keep_missing_people_and_exact_labels():
    row = dict(file_original='a', sheet_original='sheet', row_original=1, unique_identifier=None,
               detainer_prepare_date='2026-01-15', detainer_lift_reason='Booked into Detention',
               detainer_prepared_criminality=' 2 Pending Criminal Charges ', detainer_type='Detainer',
               detention_facility='Oakland County Jail', detention_facility_code='OAKLAMI', facility_city='Pontiac',
               facility_state='MI', conviction=None, most_serious_conviction_charge=None, msc_charge_code=None,
               duplicate_drop_row=False)
    out = build_detainer_requests(pd.DataFrame([row]), pd.Timestamp('2026-01-01'), pd.Timestamp('2026-01-31'))
    assert len(out) == 1 and pd.isna(out.unique_identifier.iloc[0])
    assert out.detainer_prepared_criminality.iloc[0] == ' 2 Pending Criminal Charges '
    assert out.criminality_group.iloc[0] == '2 Pending Criminal Charges'
    assert out.detainer_prepare_month.iloc[0] == '2026-01'
    row['duplicate_drop_row'] = True
    with pytest.raises(ValueError, match='duplicate marked'):
        build_detainer_requests(pd.DataFrame([row]), pd.Timestamp('2026-01-01'), pd.Timestamp('2026-01-31'))
