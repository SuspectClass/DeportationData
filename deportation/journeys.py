"""Arrest-linked journeys and presentation-independent flow summaries.

A journey is one source arrest row and its linked stay, not a person's lifetime
history. Links are inherited from the source's approximate arrest/stay matching.
"""
from hashlib import sha256
import json
from typing import NamedTuple

import pandas as pd

from deportation.db import get_default_con


class JourneyFacilityKey(NamedTuple):
    """Identify a detention facility as displayed at a journey stage."""

    stage: int
    location: str
    facility_code: str


def get_arrest_journeys(landmarks=None, start_date=None, end_date=None, con=None,
                        drop_invalid_source_rows=False, *, arrest_cohort=None):
    """Return one row per recorded stop; stop 0 is the apprehension.

    Dates filter apprehension_date inclusively. Exact landmark matches are
    parameterized. Source duplicate_drop_row flags are respected, identical rows
    collapsed, and conflicting source IDs rejected rather than silently chosen.
    Stints join on BOTH stay and person IDs. Repeated visits remain separate.
    Tied/missing stint entry times get deterministic order but are flagged as
    uncertain; stop_order does not establish chronology in those cases.

    By default, missing person/source coordinates raise an error because a
    stable journey identifier cannot be constructed. ``drop_invalid_source_rows``
    can be used by a caller that has separately counted and reported those
    source rows; invalid rows are then excluded before journey construction.
    The returned frame's attrs['excluded_invalid_source_rows'] reports the count.

    For a previously filtered cohort, supply an ``arrest_cohort`` DataFrame from
    the arrests table, omitting landmarks. Source coordinates and person ID
    select the exact arrests before fetching their linked stints. An empty frame
    selects no arrests. Both filters intersect when supplied together.
    """
    if isinstance(landmarks, str):
        raise TypeError('landmarks must be a sequence of exact landmark strings')
    if landmarks is None and arrest_cohort is None:
        raise ValueError('Supply landmarks or arrest_cohort to define the arrest cohort')
    predicates, params = [], []
    if landmarks is not None:
        predicates.append('event_landmark IN (SELECT unnest(?::VARCHAR[]))')
        params.append(list(dict.fromkeys(landmarks)))
    if arrest_cohort is not None:
        required = ['unique_identifier', 'file_original', 'sheet_original', 'row_original']
        if not isinstance(arrest_cohort, pd.DataFrame) or not set(required) <= set(arrest_cohort.columns):
            raise ValueError('arrest_cohort must contain person ID and arrests source-coordinate columns')
        # Local DuckDB replacement scan over the small frame; EXISTS avoids
        # multiplying source rows if the input cohort contains duplicates.
        # DuckDB's replacement scan resolves this local by name in the SQL below.
        cohort_sources = arrest_cohort[required]  # noqa: F841
        predicates.append('''EXISTS (
            SELECT 1 FROM cohort_sources c
            WHERE c.unique_identifier IS NOT DISTINCT FROM joined_arrests_stays.unique_identifier
              AND c.file_original IS NOT DISTINCT FROM file_original_arrest
              AND c.sheet_original IS NOT DISTINCT FROM sheet_original_arrest
              AND c.row_original IS NOT DISTINCT FROM row_original_arrest
        )''')
    start = pd.Timestamp(start_date).date() if start_date is not None else None
    end = pd.Timestamp(end_date).date() if end_date is not None else None
    if start and end and start > end:
        raise ValueError('start_date must be on or before end_date')
    con = con if con is not None else get_default_con()
    arrests = con.execute(f'''
        SELECT DISTINCT unique_identifier AS person_id, stay_ID AS stay_id,
            has_detention_stay, event_landmark, apprehension_date,
            apprehension_date_time, apprehension_city_original,
            apprehension_state_filled_in, stay_book_out_date_time,
            stay_release_reason, stay_length_days, n_stints AS expected_stints,
            file_original_arrest, sheet_original_arrest, row_original_arrest
        FROM joined_arrests_stays
        WHERE {' AND '.join(predicates)}
          AND NOT coalesce(duplicate_drop_row, false)
          AND (?::DATE IS NULL OR apprehension_date >= ?::DATE)
          AND (?::DATE IS NULL OR apprehension_date <= ?::DATE)
    ''', params + [start, start, end, end]).df()
    fields = ['person_id', 'file_original_arrest', 'sheet_original_arrest', 'row_original_arrest']
    invalid = arrests[fields].isna().any(axis=1)
    if invalid.any():
        if not drop_invalid_source_rows:
            raise ValueError('Arrest is missing person ID or source coordinates')
        arrests = arrests.loc[~invalid].copy()
    # Hash source coordinates and person ID; stable across filters and row order.
    def identifier(row):
        return sha256(json.dumps([str(row[f]) for f in fields]).encode()).hexdigest()
    arrests['journey_id'] = [identifier(r) for _, r in arrests.iterrows()]
    if arrests.journey_id.duplicated().any():
        raise ValueError('Conflicting rows for the same source arrest')
    stay_ids = arrests.loc[arrests.has_detention_stay.fillna(False), 'stay_id'].dropna().unique().tolist()
    stints = con.execute('''
        SELECT DISTINCT unique_identifier AS person_id, stay_ID AS stay_id,
            stint_ID AS stint_id, detention_facility AS location,
            detention_facility_code AS facility_code, city, state, county,
            book_in_date_time AS entered_at, book_out_date_time AS left_at,
            detention_release_reason AS stint_release_reason,
            file_original AS file_original_stint,
            sheet_original AS sheet_original_stint, row_original AS row_original_stint
        FROM detention_stints
        WHERE stay_ID IN (SELECT unnest(?::VARCHAR[]))
          AND NOT coalesce(duplicate_drop_row, false)
    ''', [stay_ids]).df()
    if stints.stint_id.isna().any() or stints.duplicated(['person_id', 'stay_id', 'stint_id']).any():
        raise ValueError('Missing or conflicting stint IDs in selected stays')
    groups = {k: g for k, g in stints.groupby(['person_id', 'stay_id'])}
    rows = []
    columns = ['person_id', 'journey_id', 'stay_id', 'stop_order', 'event_type',
               'location', 'facility_code', 'city', 'state', 'county', 'entered_at',
               'left_at', 'stint_id', 'stint_release_reason', 'has_detention_stay',
               'apprehension_date', 'stay_book_out_date_time', 'stay_release_reason',
               'stay_length_days', 'expected_stints', 'recorded_stints',
               'order_uncertain', 'booking_before_apprehension', 'stint_count_mismatch',
               'file_original_arrest', 'sheet_original_arrest', 'row_original_arrest',
               'file_original_stint', 'sheet_original_stint', 'row_original_stint']
    for _, arrest in arrests.iterrows():
        linked = bool(arrest.has_detention_stay) if pd.notna(arrest.has_detention_stay) else False
        stops = groups.get((arrest.person_id, arrest.stay_id), stints.iloc[:0]) if linked else stints.iloc[:0]
        stops = stops.sort_values(['entered_at', 'left_at', 'stint_id'], na_position='last')
        uncertain = bool(stops.entered_at.isna().any() or stops.entered_at.duplicated().any())
        before = bool((stops.entered_at < arrest.apprehension_date_time).any()) if pd.notna(arrest.apprehension_date_time) else False
        base = {k: arrest[k] for k in columns if k in arrest.index}
        base.update(recorded_stints=len(stops), order_uncertain=uncertain,
                    booking_before_apprehension=before,
                    stint_count_mismatch=(len(stops) != arrest.expected_stints) if pd.notna(arrest.expected_stints) else False)
        rows.append(dict(base, stop_order=0, event_type='apprehension',
                         location=arrest.event_landmark, entered_at=arrest.apprehension_date_time,
                         city=arrest.apprehension_city_original, state=arrest.apprehension_state_filled_in))
        for order, (_, stint) in enumerate(stops.iterrows(), 1):
            rows.append(dict(base, **{k: stint[k] for k in stint.index if k not in base},
                             stop_order=order, event_type='detention'))
    result = pd.DataFrame(rows, columns=columns).sort_values(['journey_id', 'stop_order']).reset_index(drop=True)
    result.attrs['excluded_invalid_source_rows'] = int(invalid.sum())
    return result


def _endpoint(stops):
    first = stops.iloc[0]
    if pd.isna(first.has_detention_stay) or not first.has_detention_stay:
        return 'No linked detention stay'
    if len(stops) == 1:
        return 'No matched stint records'
    if pd.notna(first.stay_book_out_date_time):
        reason = first.stay_release_reason
        return 'Recorded exit: ' + (str(reason).strip() if pd.notna(reason) else 'reason unknown')
    return 'End of available records (exit unknown)'


def _location(row):
    name = str(row.location).strip() if pd.notna(row.location) else 'Unknown facility'
    # Codes distinguish similarly named facilities; names remain readable.
    code = str(row.facility_code).strip() if pd.notna(row.facility_code) else ''
    key = ('facility:' + code) if code else (row.event_type + ':' + name)
    return key, name


def summarize_journey_flows(journeys, max_stops=5, top_n=10):
    """Count journeys per directed stage edge, with explicit terminal nodes.

    max_stops counts detention stints (apprehension is stage zero). top_n keeps
    the most frequent locations separately AT EACH stage, grouping others.
    Limits never modify the input. Outcomes are never folded into Other.
    """
    if not isinstance(max_stops, int) or max_stops < 1 or not isinstance(top_n, int) or top_n < 1:
        raise ValueError('max_stops and top_n must be positive integers')
    columns = ['source_stage', 'source_key', 'source_label', 'source_type',
               'target_stage', 'target_key', 'target_label', 'target_type', 'journeys']
    if journeys.empty:
        return pd.DataFrame(columns=columns)
    paths = []
    for _, stops in journeys.groupby('journey_id', sort=True):
        stops = stops.sort_values('stop_order')
        nodes = [(int(r.stop_order), *_location(r), r.event_type) for _, r in stops.iterrows() if r.stop_order <= max_stops]
        label = 'Later stints (not shown)' if stops.stop_order.max() > max_stops else _endpoint(stops)
        nodes.append((nodes[-1][0] + 1, 'endpoint:' + label, label, 'endpoint'))
        paths.append(nodes)
    frequencies = {}
    for path in paths:
        for stage, key, label, kind in path:
            if kind != 'endpoint':
                frequencies[(stage, key)] = frequencies.get((stage, key), 0) + 1
    keep = set()
    for stage in {s for s, _ in frequencies}:
        ranked = sorted(((k, n) for (s, k), n in frequencies.items() if s == stage), key=lambda x: (-x[1], x[0]))
        keep.update((stage, k) for k, _ in ranked[:top_n])
    edges = []
    for path in paths:
        nodes = [(s, k, label, kind) if kind == 'endpoint' or (s, k) in keep
                 else (s, 'other:' + kind, 'Other arrest locations' if kind == 'apprehension' else 'Other facilities', kind)
                 for s, k, label, kind in path]
        edges.extend((*a, *b) for a, b in zip(nodes, nodes[1:]))
    return pd.DataFrame(edges, columns=columns[:-1]).groupby(columns[:-1], as_index=False, sort=True).size().rename(columns={'size': 'journeys'})


def summarize_journey_routes(journeys):
    """Rank full observed routes and endpoints, without top-N grouping.

    Duration is source stay_length_days, summarized only for stays with a
    recorded book-out. Routes are recorded sequences, not necessarily complete.
    """
    columns = ['route', 'outcome', 'journeys', 'unique_people', 'pct_journeys',
               'completed_stays_with_duration', 'median_completed_stay_days']
    if journeys.empty:
        return pd.DataFrame(columns=columns)
    records = []
    for journey_id, stops in journeys.groupby('journey_id', sort=True):
        stops = stops.sort_values('stop_order')
        labels = [f'{_location(r)[1]} [{r.facility_code}]' if pd.notna(r.facility_code) else _location(r)[1] for _, r in stops.iterrows()]
        first = stops.iloc[0]
        records.append(dict(journey_id=journey_id, person_id=first.person_id,
                            route=' → '.join(labels), outcome=_endpoint(stops),
                            days=first.stay_length_days if pd.notna(first.stay_book_out_date_time) else float('nan')))
    records = pd.DataFrame(records)
    result = records.groupby(['route', 'outcome'], as_index=False).agg(
        journeys=('journey_id', 'nunique'), unique_people=('person_id', 'nunique'),
        completed_stays_with_duration=('days', 'count'), median_completed_stay_days=('days', 'median'))
    result['pct_journeys'] = result.journeys * 100 / len(records)
    return result[columns].sort_values(['journeys', 'route', 'outcome'], ascending=[False, True, True]).reset_index(drop=True)


def summarize_stage_locations(journeys, stage):
    """Count journeys and people by location at one recorded journey stage.

    ``stage`` is the long-form ``stop_order`` value: zero is the apprehension
    and positive values are detention stints. The complete journey table is
    summarized, independent of any top-N grouping used for a chart.
    """
    required = {"journey_id", "person_id", "stop_order", "location", "facility_code"}
    missing = required.difference(journeys.columns)
    if missing:
        raise ValueError(f"journeys is missing required columns: {sorted(missing)}")
    columns = ["Location", "Facility code", "Journeys", "Unique people", "Share of stage journeys"]
    stage_rows = journeys.loc[journeys["stop_order"].eq(stage)].copy()
    if stage_rows.empty:
        return pd.DataFrame(columns=columns)
    grouped = (
        stage_rows.groupby(["location", "facility_code"], dropna=False)
        .agg(Journeys=("journey_id", "nunique"), **{"Unique people": ("person_id", "nunique")})
        .reset_index()
        .rename(columns={"location": "Location", "facility_code": "Facility code"})
        .sort_values(["Journeys", "Location"], ascending=[False, True], na_position="last")
    )
    denominator = stage_rows["journey_id"].nunique()
    grouped["Share of stage journeys"] = grouped["Journeys"].mul(100).div(denominator).round(1)
    return grouped[columns].reset_index(drop=True)
