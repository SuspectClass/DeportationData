"""Shared table contracts for locality-level report exports."""

from collections import OrderedDict

from civic_notebook_tools.authoring.table_metadata import Column, Table


# Shared source fields and derivations used by locality reports.
_LOCALITY_TABLE_SCHEMA = {
    'detainer_requests': (
        'One row per retained {jail_name} detainer request.',
        [
            ('include_in_analysis', 'Whether the request passed the analysis selection and duplicate rules.', 'Set to True after retaining the source row and excluding source-marked duplicates.'),
            ('request_id', 'Stable identifier for one detainer request row.', 'Derived from the source coordinates in file_original, sheet_original, and row_original.'),
            ('unique_identifier', 'DeportationData person identifier, when the source provides one.', 'Copied from DeportationData field unique_identifier; blank values remain blank and are not counted as identified people.'),
            ('detainer_prepare_date', 'Date ICE recorded preparing the detainer request.', 'Copied from DeportationData field detainer_prepare_date.'),
            ('detainer_prepare_month', 'Calendar month in which ICE recorded preparing the request.', 'Derived from DeportationData field detainer_prepare_date by extracting year and month.'),
            ('detainer_lift_reason', 'Exact disposition or lift reason recorded by ICE for the request.', 'Copied from DeportationData field detainer_lift_reason; retain this field when using disposition_group.'),
            ('detainer_prepared_criminality', 'Criminality classification recorded when ICE prepared the detainer.', 'Copied from DeportationData field detainer_prepared_criminality; the numeric prefixes are source labels, not scores.'),
            ('detainer_type', 'Type of detainer request recorded by ICE.', 'Copied from DeportationData field detainer_type.'),
            ('detention_facility', 'Facility name associated with the detainer record.', 'Copied from DeportationData field detention_facility.'),
            ('detention_facility_code', 'Source code identifying the detention facility or agency.', 'Copied from DeportationData field detention_facility_code; {jail_name} is selected using its source code.'),
            ('facility_city', 'City associated with the facility in the source record.', 'Copied from DeportationData field facility_city.'),
            ('facility_state', 'State associated with the facility in the source record.', 'Copied from DeportationData field facility_state.'),
            ('conviction', 'Source conviction information associated with the detainer record.', 'Copied from DeportationData field conviction; it is separate from detainer_prepared_criminality.'),
            ('most_serious_conviction_charge', 'Most serious conviction charge recorded in the source data.', 'Copied from DeportationData field most_serious_conviction_charge.'),
            ('msc_charge_code', 'Code for the most serious conviction charge.', 'Copied from DeportationData field msc_charge_code; interpret with the applicable offense codebook.'),
            ('disposition_group', 'Report grouping of the exact ICE-recorded disposition.', 'Derived from detainer_lift_reason: Booked into Detention and Detainer Declined by LEA remain distinct; blank values become Missing / Unspecified and other categories become Other.'),
            ('criminality_group', 'Report grouping of the source criminality classification.', 'Derived from detainer_prepared_criminality; the three recognized source labels remain distinct and other or blank values become Missing / Unknown.'),
            ('duplicate_drop_row', 'Source flag indicating that the row was marked for duplicate removal.', 'Copied from DeportationData field duplicate_drop_row; rows marked true are excluded before export.'),
            ('file_original', 'Original source file name or identifier.', 'Copied from DeportationData provenance field file_original.'),
            ('sheet_original', 'Original source sheet name or identifier.', 'Copied from DeportationData provenance field sheet_original.'),
            ('row_original', 'Original source row number or identifier.', 'Copied from DeportationData provenance field row_original.'),
        ],
    ),
    'arrests': (
        'One row per accepted {county_name} arrest record, with canonical journey labels when available.',
        [
            ('include_in_analysis', 'Whether the arrest record passed the analysis selection and duplicate rules.', 'Set to True after the {county_name} cohort and duplicate filters.'),
            ('arrest_id', 'Stable identifier for one source arrest record.', 'Derived from file_original, sheet_original, and row_original source coordinates.'),
            ('journey_id', 'Identifier for the canonical arrest journey when source coordinates permit a journey.', 'Copied from the linked-stint journey builder; blank for excluded journey rows.'),
            ('unique_identifier', 'DeportationData person identifier.', 'Copied from DeportationData field unique_identifier.'),
            ('apprehension_date', 'Date ICE recorded the administrative arrest.', 'Copied from DeportationData field apprehension_date.'),
            ('apprehension_month', 'Calendar month of the recorded arrest.', 'Derived from apprehension_date.'),
            ('apprehension_date_time', 'Timestamp of the recorded arrest when available.', 'Copied from DeportationData field apprehension_date_time.'),
            ('apprehension_city_common_case', 'Normalized city recorded for the arrest.', 'Copied from the normalized arrest-city field used for county matching.'),
            ('apprehension_city_original', 'Original arrest city value.', 'Copied from DeportationData field apprehension_city_original.'),
            ('apprehension_state_filled_in', 'State used with the arrest city for geographic matching.', 'Copied or filled from the source arrest geography.'),
            ('event_landmark', 'Original landmark or place description recorded for the arrest.', 'Copied from DeportationData field event_landmark.'),
            ('apprehension_method', 'Original ICE method recorded for the arrest.', 'Copied from DeportationData field apprehension_method.'),
            ('apprehension_method_simple', 'Simplified presentation grouping of the arrest method.', 'Derived from apprehension_method for readable summaries.'),
            ('apprehension_criminality', 'Criminality classification recorded for the arrest.', 'Copied from DeportationData field apprehension_criminality.'),
            ('arrest_setting', 'Analysis classification of the recorded arrest setting.', 'Derived from local-jail evidence and source arrest fields.'),
            ('county_status', 'County-assignment status for the normalized arrest city; ambiguous city matches are included in each matching county cohort.', 'Derived from the city-to-county geographic matching.'),
            ('candidate_counties', 'All counties associated with the normalized arrest city; a record may be included in each listed county cohort.', 'Derived from the geographic crosswalk and retained for assignment review.'),
            ('match_type', 'Type of city-to-county match used for inclusion.', 'Derived from the {county_name} place and alias lookup.'),
            ('detainer_timing_category', 'Relative timing category for candidate detainer requests.', 'Derived by comparing detainer preparation dates with apprehension_date; it does not establish causation.'),
            ('detainer_candidate_count', 'Number of candidate detainer requests matched to this arrest person.', 'Count of same-person candidate requests under the documented matching rule.'),
            ('any_detainer_booked_into_detention', 'Whether any candidate request has the recorded Booked into Detention disposition.', 'Derived from matched detainer_lift_reason values.'),
            ('detainer_lift_reasons', 'Combined exact disposition values from candidate detainer requests.', 'Aggregated from matched detainer_lift_reason values.'),
            ('detainer_first_date', 'Earliest preparation date among candidate detainer requests.', 'Derived from matched detainer_prepare_date values.'),
            ('detainer_last_date', 'Latest preparation date among candidate detainer requests.', 'Derived from matched detainer_prepare_date values.'),
            ('start_location', 'Most specific recorded starting location used for the journey.', 'Derived from {jail_name} evidence, normalized city, and Unknown fallback.'),
            ('journey_status', 'Whether this arrest has a canonical journey record.', 'Included requires person ID and source coordinates sufficient for the stable journey identifier.'),
            ('entry_location', 'Entry node label used in the canonical Sankey.', 'Derived from start_location and the journey entry grouping.'),
            ('stint_1_location', 'First detention-stage label used in the canonical Sankey.', 'Derived from the first linked detention stint or recorded endpoint.'),
            ('stint_2_location', 'Second detention-stage label used in the canonical Sankey.', 'Derived from the second linked detention stint or recorded endpoint.'),
            ('stint_3_location', 'Third detention-stage label used in the canonical Sankey.', 'Derived from the third linked detention stint or recorded endpoint.'),
            ('remaining_location', 'Remaining-records or terminal label used in the canonical Sankey.', 'Derived from the first available recorded endpoint after the displayed stages.'),
            ('journey_outcome', 'Recorded terminal outcome or end-of-available-records state.', 'Derived from the canonical linked-stint journey sequence.'),
            ('has_detention_stay', 'Whether a linked detention stay was found for the journey.', 'Derived from the canonical journey records.'),
            ('recorded_stints', 'Number of detention stints recorded for the journey.', 'Counted from canonical linked detention events.'),
            ('expected_stints', 'Expected number of stints under the source journey structure.', 'Derived from the canonical journey builder.'),
            ('order_uncertain', 'Whether the source order of journey events is uncertain.', 'Derived from source date/order checks.'),
            ('booking_before_apprehension', 'Whether a linked booking timestamp precedes the arrest timestamp.', 'Derived by comparing source booking and apprehension timestamps.'),
            ('stint_count_mismatch', 'Whether recorded and expected stint counts differ.', 'Derived by comparing recorded_stints and expected_stints.'),
            ('duplicate_drop_row', 'Source flag indicating that the arrest was marked for duplicate removal.', 'Copied from DeportationData field duplicate_drop_row; excluded rows are not exported.'),
            ('file_original', 'Original source file name or identifier.', 'Copied from DeportationData provenance field file_original.'),
            ('sheet_original', 'Original source sheet name or identifier.', 'Copied from DeportationData provenance field sheet_original.'),
            ('row_original', 'Original source row number or identifier.', 'Copied from DeportationData provenance field row_original.'),
        ],
    ),
    'detention_stints': (
        'One row per linked ICE detention stint associated with an accepted {locality_name} arrest journey.',
        [
            ('include_in_analysis', 'Whether the stint row passed the analysis selection rules.', 'Set to True after selecting canonical linked detention events.'),
            ('journey_id', 'Identifier for the arrest journey containing this stint.', 'Copied from the canonical linked-stint journey.'),
            ('arrest_id', 'Identifier for the associated source arrest record.', 'Joined from the documented arrest table using journey_id.'),
            ('unique_identifier', 'DeportationData person identifier.', 'Copied from the canonical journey person_id field.'),
            ('stay_ID', 'Identifier for the detention stay containing this stint.', 'Copied from the source stay_ID field.'),
            ('stint_ID', 'Identifier for this detention stint.', 'Copied from the source stint_ID field.'),
            ('stint_order', 'Order of this stint within the journey.', 'Derived from the canonical journey stop_order.'),
            ('apprehension_date', 'Date of the associated ICE arrest.', 'Joined from the arrest table.'),
            ('apprehension_month', 'Calendar month of the associated arrest.', 'Joined from the arrest table.'),
            ('book_in_date_time', 'Timestamp when the person was booked into this facility.', 'Copied from the source book_in_date_time field as entered_at.'),
            ('book_in_month', 'Calendar month of the facility booking.', 'Derived from book_in_date_time.'),
            ('book_out_date_time', 'Timestamp when the person was booked out of this facility.', 'Copied from the source book_out_date_time field as left_at.'),
            ('detention_facility', 'Name of the facility for this stint.', 'Copied from the canonical journey location field.'),
            ('detention_facility_code', 'Source code identifying the facility.', 'Copied from the canonical journey facility_code field.'),
            ('city', 'City associated with the detention facility.', 'Copied from the source facility geography.'),
            ('state', 'State associated with the detention facility.', 'Copied from the source facility geography.'),
            ('county', 'County associated with the detention facility.', 'Copied from the source facility geography when available.'),
            ('stay_book_out_date_time', 'Timestamp when the containing stay ended.', 'Copied from the source stay-level book-out timestamp.'),
            ('stay_release_reason', 'Reason recorded for ending the containing stay.', 'Copied from the source stay_release_reason field.'),
            ('detention_release_reason', 'Reason recorded for ending this detention stint.', 'Copied from the source stint_release_reason field.'),
            ('apprehension_city_common_case', 'Normalized city of the associated arrest.', 'Joined from the arrest table.'),
            ('event_landmark', 'Original landmark of the associated arrest.', 'Joined from the arrest table.'),
            ('arrest_setting', 'Analysis classification of the associated arrest setting.', 'Joined from the arrest table.'),
            ('start_location', 'Most specific starting location for the associated journey.', 'Joined from the arrest table.'),
            ('journey_outcome', 'Recorded terminal outcome for the associated journey.', 'Joined from the canonical journey summary.'),
            ('order_uncertain', 'Whether event order is uncertain for the journey.', 'Copied from the canonical journey quality flag.'),
            ('booking_before_apprehension', 'Whether booking preceded the associated arrest timestamp.', 'Copied from the canonical journey quality flag.'),
            ('stint_count_mismatch', 'Whether recorded and expected stint counts differ.', 'Copied from the canonical journey quality flag.'),
            ('duplicate_drop_row', 'Source duplicate flag for the stint.', 'Set False because canonical flagged stints are excluded before this table is built.'),
            ('file_original', 'Original detention-stint source file.', 'Renamed from file_original_stint provenance field.'),
            ('sheet_original', 'Original detention-stint source sheet.', 'Renamed from sheet_original_stint provenance field.'),
            ('row_original', 'Original detention-stint source row.', 'Renamed from row_original_stint provenance field.'),
            ('file_original_arrest', 'Original arrest source file for context.', 'Joined from the arrest source provenance.'),
            ('sheet_original_arrest', 'Original arrest source sheet for context.', 'Joined from the arrest source provenance.'),
            ('row_original_arrest', 'Original arrest source row for context.', 'Joined from the arrest source provenance.'),
        ],
    ),
    'arrest_detainer_matches': (
        'One row per candidate arrest-detainer pair under the documented matching rule; this is not a causal link.',
        [
            ('include_in_analysis', 'Whether the candidate pair passed the analysis rules.', 'Set to True after the candidate match is formed.'),
            ('arrest_id', 'Stable identifier for the arrest record.', 'Joined from the arrest table.'),
            ('request_id', 'Stable identifier for the detainer request.', 'Derived from the detainer source coordinates.'),
            ('journey_id', 'Canonical journey identifier for the arrest, when available.', 'Joined from the arrest table.'),
            ('unique_identifier', 'DeportationData person identifier shared by the candidate events.', 'Join key; blank identifiers are excluded from matching.'),
            ('apprehension_date', 'Date of the ICE arrest.', 'Copied from the arrest event.'),
            ('apprehension_month', 'Calendar month of the arrest.', 'Derived from apprehension_date.'),
            ('detainer_prepare_date', 'Date ICE prepared the detainer request.', 'Copied from the detainer event.'),
            ('detainer_prepare_month', 'Calendar month of detainer preparation.', 'Derived from detainer_prepare_date.'),
            ('apprehension_city_common_case', 'Normalized city of the arrest.', 'Copied from the arrest event.'),
            ('event_landmark', 'Original arrest landmark.', 'Copied from the arrest event.'),
            ('apprehension_method', 'Original ICE arrest method.', 'Copied from the arrest event.'),
            ('arrest_setting', 'Analysis classification of the arrest setting.', 'Copied from the arrest table.'),
            ('detainer_lift_reason', 'Exact disposition recorded for the detainer.', 'Copied from the detainer event.'),
            ('detainer_prepared_criminality', 'Criminality classification recorded at detainer preparation.', 'Copied from the detainer event.'),
            ('detainer_type', 'Type of detainer request.', 'Copied from the detainer event.'),
            ('detention_facility', 'Facility associated with the detainer.', 'Copied from the detainer event.'),
            ('detention_facility_code', 'Source facility code associated with the detainer.', 'Copied from the detainer event.'),
            ('detainer_timing_category', 'Whether the request was before, on, or after the arrest date.', 'Derived by comparing detainer_prepare_date and apprehension_date; not a causal classification.'),
            ('detainer_days_from_arrest', 'Signed number of days from arrest to detainer preparation.', 'Derived as detainer_prepare_date minus apprehension_date.'),
            ('match_rule', 'Plain-language description of the candidate matching rule.', 'Set to the documented same-person, {locality_name} facility, known-date rule.'),
            ('arrest_duplicate_drop_row', 'Duplicate flag from the arrest source.', 'Renamed from the arrest event duplicate_drop_row field.'),
            ('detainer_duplicate_drop_row', 'Duplicate flag from the detainer source.', 'Renamed from the detainer event duplicate_drop_row field.'),
            ('file_original_arrest', 'Original source provenance field for the arrest event.', 'Copied from the file_original provenance field.'),
            ('sheet_original_arrest', 'Original source provenance field for the arrest event.', 'Copied from the sheet_original provenance field.'),
            ('row_original_arrest', 'Original source provenance field for the arrest event.', 'Copied from the row_original provenance field.'),
            ('file_original_detainer', 'Original source provenance field for the detainer event.', 'Copied from the file_original provenance field.'),
            ('sheet_original_detainer', 'Original source provenance field for the detainer event.', 'Copied from the sheet_original provenance field.'),
            ('row_original_detainer', 'Original source provenance field for the detainer event.', 'Copied from the row_original provenance field.'),
        ],
    ),
}


def build_locality_table_specs(*, table_prefix: str, locality_name: str, county_name: str, jail_name: str):
    """Build ordered export contracts for a locality report.

    The published source fields and their meanings are shared across localities;
    only table names and locality-specific descriptions vary.
    """
    def localize(text):
        return text.format(
            locality_name=locality_name,
            county_name=county_name,
            jail_name=jail_name,
        )

    specs = OrderedDict()
    for suffix, (description, columns) in _LOCALITY_TABLE_SCHEMA.items():
        table = Table(f"{table_prefix}_{suffix}", localize(description))
        for name, column_description, derivation in columns:
            table.add_column(Column(
                name, localize(column_description), localize(derivation),
            ))
        specs[table.name] = table
    return specs
