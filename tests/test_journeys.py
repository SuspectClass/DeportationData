"""Small synthetic journeys exercise linkage, chronology and flow accounting."""
import duckdb
import pandas as pd
import pytest
from deportation import get_arrest_journeys, summarize_journey_flows, summarize_journey_routes


@pytest.fixture
def con():
    db = duckdb.connect()
    db.execute('''CREATE TABLE joined_arrests_stays (
        unique_identifier VARCHAR, stay_ID VARCHAR, has_detention_stay BOOLEAN,
        event_landmark VARCHAR, apprehension_date DATE, apprehension_date_time TIMESTAMPTZ,
        apprehension_city_original VARCHAR, apprehension_state_filled_in VARCHAR,
        stay_book_out_date_time TIMESTAMPTZ, stay_release_reason VARCHAR,
        stay_length_days DOUBLE, n_stints INTEGER, file_original_arrest VARCHAR,
        sheet_original_arrest VARCHAR, row_original_arrest INTEGER, duplicate_drop_row BOOLEAN
    )''')
    db.execute('''CREATE TABLE detention_stints (
        unique_identifier VARCHAR, stay_ID VARCHAR, stint_ID VARCHAR,
        detention_facility VARCHAR, detention_facility_code VARCHAR,
        city VARCHAR, state VARCHAR, county VARCHAR,
        book_in_date_time TIMESTAMPTZ, book_out_date_time TIMESTAMPTZ,
        detention_release_reason VARCHAR, file_original VARCHAR,
        sheet_original VARCHAR, row_original INTEGER, duplicate_drop_row BOOLEAN
    )''')
    # Same person, two separate arrest episodes. Third arrest is unlinked.
    db.execute('''INSERT INTO joined_arrests_stays VALUES
        ('p1','s1',true,'Oakland', '2025-01-01','2025-01-01 12:00:00+00','Pontiac','MI',
         '2025-01-05 00:00:00+00','Bonded Out - IJ',4,3,'arrests','sheet',1,false),
        ('p1','s2',true,'Oakland', '2025-02-01','2025-02-01 00:00:00+00','Pontiac','MI',
         NULL,NULL,2,1,'arrests','sheet',2,false),
        ('p2',NULL,false,'Oakland', '2025-02-02','2025-02-02 00:00:00+00','Pontiac','MI',
         NULL,NULL,NULL,NULL,'arrests','sheet',3,false),
        ('p3','s3',true,'Oakland', '2025-02-03','2025-02-03 00:00:00+00','Pontiac','MI',
         NULL,NULL,NULL,1,'arrests','sheet',4,false)
    ''')
    # Deliberately unordered A -> B -> A. A repeated visit is not a duplicate.
    db.execute('''INSERT INTO detention_stints VALUES
        ('p1','s1','c','A','A','City','MI','County','2025-01-04 00:00:00+00','2025-01-05 00:00:00+00',NULL,'stints','sheet',3,false),
        ('p1','s1','a','A','A','City','MI','County','2025-01-01 00:00:00+00','2025-01-02 00:00:00+00',NULL,'stints','sheet',1,false),
        ('p1','s1','b','B','B','City','MI','County','2025-01-02 00:00:00+00','2025-01-04 00:00:00+00',NULL,'stints','sheet',2,false),
        ('p1','s2','d',NULL,NULL,'City','MI','County','2025-02-01 00:00:00+00',NULL,NULL,'stints','sheet',4,false),
        ('other-person','s3','e','Wrong person','X','City','MI','County','2025-02-03 00:00:00+00',NULL,NULL,'stints','sheet',5,false),
        ('p1','s1','duplicate','A','A','City','MI','County','2025-01-01 00:00:00+00',NULL,NULL,'stints','sheet',6,true)
    ''')
    yield db
    db.close()


def test_linkage_order_and_duplicates(con):
    con.execute('INSERT INTO joined_arrests_stays SELECT * FROM joined_arrests_stays WHERE row_original_arrest=1')
    con.execute('INSERT INTO detention_stints SELECT * FROM detention_stints WHERE stint_ID=\'a\'')
    j = get_arrest_journeys(['Oakland'], con=con)
    assert j.journey_id.nunique() == 4
    assert j.person_id.nunique() == 3
    assert j[j.stay_id.eq('s1')].location.tolist() == ['Oakland', 'A', 'B', 'A']
    assert j[j.stay_id.eq('s1')].booking_before_apprehension.all()
    assert not j.order_uncertain.any()
    assert 'Wrong person' not in j.location.tolist()
    assert j[j.person_id.eq('p3')].stint_count_mismatch.all()
    assert j[j.person_id.eq('p2')].stop_order.tolist() == [0]


def test_filters_and_stable_ids(con):
    all_rows = get_arrest_journeys(['Oakland'], con=con)
    filtered = get_arrest_journeys(['Oakland'], '2025-02-01', '2025-02-01', con)
    assert filtered.journey_id.nunique() == 1
    assert set(filtered.journey_id) <= set(all_rows.journey_id)
    assert get_arrest_journeys(["Oakland' OR true --"], con=con).empty
    assert get_arrest_journeys([], con=con).empty
    with pytest.raises(ValueError):
        get_arrest_journeys(['Oakland'], '2025-02-01', '2025-01-01', con)


def test_invalid_source_rows_can_be_explicitly_dropped(con):
    con.execute("INSERT INTO joined_arrests_stays VALUES (NULL,'s4',false,'Oakland','2025-02-04','2025-02-04 00:00:00+00','Pontiac','MI',NULL,NULL,NULL,NULL,'arrests','sheet',5,false)")
    with pytest.raises(ValueError, match='missing person ID'):
        get_arrest_journeys(['Oakland'], con=con)
    j = get_arrest_journeys(['Oakland'], con=con, drop_invalid_source_rows=True)
    assert j.journey_id.nunique() == 4
    assert j.attrs['excluded_invalid_source_rows'] == 1


def test_exact_dataframe_cohort_does_not_expand_shared_landmarks(con):
    # All four fixture arrests share a landmark, two belong to the same person.
    # Select only that person's second arrest and an unlinked arrest.
    cohort = con.execute('''SELECT unique_identifier,
        file_original_arrest AS file_original,
        sheet_original_arrest AS sheet_original,
        row_original_arrest AS row_original
        FROM joined_arrests_stays WHERE row_original_arrest IN (2, 3)''').df()
    cohort = pd.concat([cohort, cohort], ignore_index=True)
    j = get_arrest_journeys(arrest_cohort=cohort, con=con)
    assert j.journey_id.nunique() == 2
    assert set(j.row_original_arrest) == {2, 3}
    assert set(j.stint_id.dropna()) == {'d'}
    all_rows = get_arrest_journeys(['Oakland'], con=con)
    assert set(j.journey_id) <= set(all_rows.journey_id)
    assert get_arrest_journeys(arrest_cohort=cohort.iloc[:0], con=con).empty
    assert get_arrest_journeys(['elsewhere'], arrest_cohort=cohort, con=con).empty
    with pytest.raises(ValueError, match='Supply landmarks or arrest_cohort'):
        get_arrest_journeys(con=con)


def test_cohort_retains_missing_ids_for_explicit_journey_audit(con):
    con.execute('UPDATE joined_arrests_stays SET unique_identifier=NULL WHERE row_original_arrest=1')
    cohort = con.execute('''SELECT unique_identifier,
        file_original_arrest AS file_original,
        sheet_original_arrest AS sheet_original,
        row_original_arrest AS row_original FROM joined_arrests_stays''').df()
    with pytest.raises(ValueError, match='missing person ID'):
        get_arrest_journeys(arrest_cohort=cohort, con=con)
    j = get_arrest_journeys(arrest_cohort=cohort, con=con, drop_invalid_source_rows=True)
    assert j.attrs['excluded_invalid_source_rows'] == 1
    assert j.journey_id.nunique() == 3


def test_uncertain_times(con):
    con.execute("UPDATE detention_stints SET book_in_date_time='2025-01-01 00:00:00+00' WHERE stint_ID='b'")
    con.execute("UPDATE detention_stints SET book_in_date_time=NULL WHERE stint_ID='c'")
    j = get_arrest_journeys(['Oakland'], con=con)
    assert j[j.stay_id.eq('s1')].order_uncertain.all()
    assert j[j.stay_id.eq('s1')].stint_id.dropna().tolist() == ['a', 'b', 'c']


def test_flows_conservation_and_endpoints(con):
    j = get_arrest_journeys(['Oakland'], con=con)
    original = j.copy(deep=True)
    flows = summarize_journey_flows(j, max_stops=2, top_n=1)
    assert flows.loc[flows.source_stage.eq(0), 'journeys'].sum() == 4
    labels = set(flows.target_label)
    assert {'Later stints (not shown)', 'No linked detention stay',
            'No matched stint records', 'End of available records (exit unknown)'} <= labels
    for row in flows[flows.target_type.ne('endpoint')].itertuples():
        received = flows.loc[flows.target_stage.eq(row.target_stage) & flows.target_key.eq(row.target_key), 'journeys'].sum()
        sent = flows.loc[flows.source_stage.eq(row.target_stage) & flows.source_key.eq(row.target_key), 'journeys'].sum()
        assert received == sent
    assert 'Other facilities' in labels
    pd.testing.assert_frame_equal(j, original)
    routes = summarize_journey_routes(j)
    assert routes.journeys.sum() == 4
    assert routes.pct_journeys.sum() == pytest.approx(100)
    completed = routes[routes.outcome.eq('Recorded exit: Bonded Out - IJ')].iloc[0]
    assert completed.route == 'Oakland → A [A] → B [B] → A [A]'
    assert completed.median_completed_stay_days == 4
    assert summarize_journey_flows(j.iloc[:0]).empty
    assert summarize_journey_routes(j.iloc[:0]).empty


def test_conflicting_source_records_fail(con):
    con.execute("INSERT INTO detention_stints SELECT * REPLACE ('changed' AS detention_facility) FROM detention_stints WHERE stint_ID='a'")
    with pytest.raises(ValueError, match='conflicting stint'):
        get_arrest_journeys(['Oakland'], con=con)
