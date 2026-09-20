# Spreadsheet export reference

These four spreadsheets help you explore arrests, detention, and detainer
requests in Oakland County, MI. Each file brings related information
together so you can use it on its own. This guide explains what each row means,
which columns to use, and how the information was selected and combined.

The section headings below match the converted spreadsheet or tab names:
`oakland_arrest_journeys`, `four_county_jail_admissions`,
`facility_daily_population`, and `oakland_detainers`.

Each **Columns** section describes every column, grouping related ones together.
Definitions follow the
[Deportation Data Project ICE core data codebook](https://deportationdata.org/docs/ice/codebook.html),
which also identifies information whose meaning or reliability is uncertain.

## Using these spreadsheets

Keep person, journey, stay, stint, facility and geography codes as text, even
when they look numeric. A blank is missing or
inapplicable information, not zero or “No.” Dates with an offset include time-zone
information; preserve the original column when converting dates in a spreadsheet.

## oakland_arrest_journeys

### Overview

**Each row is one Oakland County arrest and the detention journey associated
with it.** A journey follows that arrest through the linked detention stay; it
does not describe the person's entire detention history. A person can have
several journeys. A **stint** is time at one facility; a **stay** is the whole
continuous period in detention, including transfers between facilities.

Use this file for arrest counts by city/month, the first three detention
destinations, recorded routes and stay outcomes. Count `journey_id` for journeys;
use a distinct count of `person_id` for people. The county assignment describes
the arrest; detention destinations can be outside Oakland County or Michigan.

The combination of `city_key` and `stint_1_facility_name` shows the first
recorded detention destination from each arrest city. `apprehension_date`
identifies the arrest period. Completed-stay duration summaries should use only
rows with a recorded `stay_book_out_date_time`; `stay_length_days` gives their
duration.

### Selection and duplicate handling

Only arrests with a city assigned unambiguously to Oakland County and enough
identifying information to build a journey are included. Arrests and facility
visits marked `duplicate_drop_row = True` are already removed, and identical
selected records are combined. Separate arrests involving the same person
remain separate journeys; repeated facility visits within a journey remain
visible. All available qualifying arrest dates are included.

### Columns

- **`journey_id`** — Unique reference for this arrest and its associated detention journey. Count it for arrest/journey totals.

- **`person_id`** — Anonymized source person ID, renamed from `unique_identifier`. Use distinct count for people.

- **`stay_id`** — Linked detention-stay ID. Blank when no stay was linked.

- **`arrest_county_name`, `arrest_county_fips`** — Assigned county and its standard geographic code: Oakland County, `26125`. Assignment uses the recorded city, not an exact arrest address.

- **`apprehension_date`** — Arrest date; use for monthly arrest comparisons.

- **`stint_1_facility_code`, `stint_1_facility_name`, `stint_1_id`** — Code, name and source ID of the first recorded detention stint.

- **`stint_1_entry_at`, `stint_1_exit_at`, `stint_1_release_reason`** — First stint's facility book-in, book-out and reason for leaving. A transfer does not mean release from the whole stay.

- **`stint_2_facility_code`, `stint_2_facility_name`, `stint_2_id`** — Code, name and source ID of the second recorded stint; blank if none was found.

- **`stint_2_entry_at`, `stint_2_exit_at`, `stint_2_release_reason`** — Second stint's book-in, book-out and facility-exit reason.

- **`stint_3_facility_code`, `stint_3_facility_name`, `stint_3_id`** — Code, name and source ID of the third recorded stint; blank if none was found.

- **`stint_3_entry_at`, `stint_3_exit_at`, `stint_3_release_reason`** — Third stint's book-in, book-out and facility-exit reason.

- **`full_recorded_route`** — All available detention facility names in order, separated by ` -> `, including visits beyond the first three. Does not include the arrest location or final outcome; repeated facility visits remain visible.

- **`location`** — Arrest event landmark: a location or an ICE organizational category such as ERO STREET ARREST. Use `city_key` for city comparisons.

- **`city`, `state`** — Original arrest city and source-filled arrest state, not detention-facility geography.

- **`city_key`** — Arrest-city name with capitalization and recognized spelling variations made consistent. Recommended field for grouping cities.

- **`entered_at`** — Arrest date/time retained from the apprehension event; not detention book-in.

- **`event_type`, `stop_order`** — Always `apprehension` and `0` in this file, identifying the arrest as the starting point. Use the numbered stint columns for subsequent facility visits.

- **`has_detention_stay`** — Whether DeportationData associated a stay with this arrest. This does not establish that information about every facility visit is available.

- **`stay_book_out_date_time`, `stay_release_reason`** — End of the entire detention stay and final release reason. A missing end generally means the person was still detained when ICE compiled the records; later outcomes may be unknown.

- **`stay_length_days`** — Source whole-stay duration, including fractional days. For completed-duration summaries, restrict to records with a stay book-out.

- **`expected_stints`** — Number of stints reported by the linked stay source; not a prediction.

- **`recorded_stints`** — Number of facility visits found for this stay after removing duplicates; can exceed the three individually displayed visits.

- **`booking_before_apprehension`** — A recorded facility visit begins before the arrest date/time. Review before calculating arrest-to-booking delay; the source's arrest-to-stay matching is approximate.

- **`stint_count_mismatch`** — The number of facility visits found differs from the count reported for the stay. `False` does not establish completeness if the reported count is missing.

- **`order_uncertain`** — A facility entry time is missing or shared by two visits, so their actual order is uncertain. Filter to `False` when your question requires a clear transfer sequence.

- **`file_original_arrest`, `sheet_original_arrest`, `row_original_arrest`** — Original arrest file, worksheet and row number, for finding the source record.

- **`file_original_stint`, `sheet_original_stint`, `row_original_stint`** — Blank in this file. The row starts with an arrest, which has no facility-visit source reference of its own. Use the numbered stint IDs to identify the detention records.

- **`counting_grain`** — Reminder that a row represents a source arrest/journey.

- **`source_row_complete`** — Person ID and the original arrest file/sheet/row reference are available. Required for inclusion here, so exported rows should be `True`.

### How the file is prepared

1. Start with DeportationData **Arrests**. Compare Michigan arrest-city names
   with a Census list of places and counties, using a reviewed list of spelling
   variations and local place names. Keep cities assigned only to Oakland
   County. Leave out missing/unrecognized cities, cities that could belong to
   more than one county, and records marked for removal as duplicates.
2. Use **Arrests joined with detention stays** to find the detention stay
   associated with each selected arrest. Person IDs and the original arrest
   file/sheet/row identify the exact arrest. Records missing those identifiers
   cannot be included reliably and are left out.
3. Add the person's facility visits from **Detention facility stints**, matching
   both the person and the stay. Remove source-marked duplicates and put visits
   in recorded time order. If times are missing or tied, retain the journey and
   mark its order as uncertain.
4. Put the first three visits in separate column groups on the arrest row. Add
   a readable route containing all recorded visits, including later ones.

All available qualifying arrest dates are included. Filter `apprehension_date`
for your analysis period. Missing detention columns mean no corresponding
information was found; they do not prove that the person was never detained.

## four_county_jail_admissions

### Overview

**Each row is one person's detention stay, represented by the first visit to
any of the four provisionally selected county-jail facility groups during that
stay.** The current analysis uses Calhoun, Monroe, St. Clair and Chippewa;
Monroe has two facility codes. This selection implements the working scope of
the analysis; it is not a verified exhaustive list of county facilities
participating in ICE detention. Facility identity and coverage require source
verification where they affect a conclusion.

Use this file to compare the first selected jail reached, associated arrest
city/state, and facility/stay durations. Count rows for selected person/stay
entries and distinct `unique_identifier` for people. A person with several stays
can appear several times. A stay visiting several selected jails appears only
once: this is not all jail admissions or all transfers. It does not yet contain
North Lake transfer-lag columns.

`detention_facility_group` and `origin_state` support comparisons of arrest
origins associated with each jail's selected stays. `stay_ID` identifies the
stays being counted. For city detail, use `origin_state_city`; keep
`Unlinked or missing` visible so the gaps are apparent. For a jail-admission
period, filter `jail_admission_at`, not `entry_date` (which concerns U.S. entry).

### Selection and duplicate handling

Stays qualify when a visit to a selected jail begins on or after January 1,
2025. After source-marked duplicate visits are removed, the file keeps the first
selected jail visit in each person's qualifying stay, even if that first visit
began earlier. This one-visit-per-stay selection is not duplicate removal:
later valid visits are omitted deliberately. Separate stays for the same person
remain, including stays without a matched arrest.

### Columns

- **`unique_identifier`** — Anonymized person ID. Use distinct count for people.

- **`stay_ID`, `stint_ID`** — Source detention-stay and selected facility-stint IDs; keep as text.

- **`detention_facility_group`** — Calhoun, Monroe, St. Clair or Chippewa County Jail; the main field for comparing the selected jails. The selection does not include Oakland County Jail. No stints were found under its provisionally selected code, `OAKLAMI`, in the source used here.

- **`detention_facility`, `detention_facility_code`** — Selected stint's source facility name/code. The code distinguishes Monroe components.

- **`stint_order`** — This visit's position among the recorded facility visits in this stay, starting at 1; not a lifetime detention count.

- **`jail_admission_at`, `jail_release_at`** — When this facility visit began and ended. Use these for jail admission dates and completed-visit duration.

- **`stay_admission_at`, `stay_release_at`** — When the entire detention stay began and ended, including time at other facilities.

- **`book_in_date_time`, `book_out_date_time`** — Original names for the same dates shown in `jail_admission_at` and `jail_release_at`. You can use the clearer names for analysis.

- **`stay_book_in_date_time`, `stay_book_out_date_time`** — Original names for the same dates shown in `stay_admission_at` and `stay_release_at`.

- **`stint_length_days`, `stay_length_days`** — Source duration of the selected stint and whole stay in days; fractions are partial days. Use completed records for completed-duration summaries.

- **`detention_release_reason`, `stay_release_reason`** — Reason for leaving this facility versus reason the whole stay ended. Facility exit often means transfer.

- **`origin_city`, `origin_state`, `origin_state_city`** — Linked arrest city, state and combined label. Missing city becomes `Unlinked or missing`; missing state becomes `Unknown`. These are neither residence nor preceding detention facility.

- **`origin_linked`** — `True` when an arrest-city value is available. It does not independently confirm that the arrest was matched to the correct stay.

- **`apprehension_date`** — Selected linked arrest date; may precede the admission window.

- **`apprehension_city_common_case`, `apprehension_city_original`, `apprehension_state_filled_in`** — Source arrest-city variants and source-filled state used for origin labels. No arrest-county assignment is added here.

- **`event_landmark`** — Linked arrest landmark or ICE organizational label; not reliably a municipality.

- **`multiple_linked_arrests`** — Several arrest records were available for this person and stay; the earliest was used. Blank when no associated arrest record was found.

- **`city`, `state`, `county`** — Selected detention facility location, not arrest origin or residence.

- **`core_based_statistical_area`, `core_based_statistical_area_code`, `core_based_statistical_area_type`** — Facility's Census metropolitan/micropolitan area name, code and type. Can be blank outside such an area.

- **`federal_court_district_of_confinement`, `federal_court_circuit_of_confinement`** — Federal court geography containing the facility; does not alone determine legal venue.

- **`entry_date`, `entry_status`** — Most recent U.S. entry date and source entry-status label, not jail admission. The codebook says the use of entry status is uncertain.

- **`birth_year`, `citizenship_country`, `gender`, `ethnicity`, `marital_status`, `religion`** — Source person characteristics; gender, ethnicity and religion reflect ICE classifications. Missing values do not establish absence.

- **`book_in_criminality`** — Recorded booking category: conviction, pending charge, or other immigration violator.

- **`msc_charge`, `most_serious_conviction_code`** — Recorded most-serious conviction description and offense code. Use `msc_charge` for a readable category; the code is available for checking classifications against an offense reference.

- **`conviction`** — Source grouping into violent crime, nonviolent crime or none.

- **`felon`** — Source aggravated-felony flag; the codebook expresses uncertainty about its use.

- **`case_category`, `case_status`, `case_threat_level`** — Recorded case category/status and conviction-related ICE threat classification. Status may describe when ICE compiled the records rather than jail admission. Threat level is not a measured risk score.

- **`final_charge`** — Immigration ground of inadmissibility/deportability, not the criminal charge in `msc_charge`.

- **`final_order_date`, `final_order_yes_no`** — Final removal order date and flag; an order is not proof of completed removal.

- **`final_program`, `apprehension_final_program_group`** — Recorded enforcement program and broader program grouping associated with apprehension.

- **`initial_bond_set_amount`, `bond_posted_amount`, `bond_posted_date`** — Initially set bond, posted bond (U.S. dollars), and posting date. Blank is not zero-dollar bond.

- **`departed_date`, `departure_country`** — Recorded U.S. departure/removal date and destination country, not jail departure.

- **`recorded_stints`** — Number of recorded visits in this stay after duplicate removal, including visits to other facilities.

- **`is_target_facility`** — Code belongs to the selected jail set; always `True` for exported entries.

- **`sequence_uncertain`** — `True` when this visit's entry time is missing or matches the preceding visit. It can be blank for the first visit because there is no preceding time to compare. This does not assess the order of every visit in the stay.

- **`duplicate_drop_row`, `duplicate_likely`, `duplicate_likely_sameday`** — DeportationData's duplicate-removal flag and other duplicate warnings. Rows marked for removal are already excluded; the other warnings are retained for review.

- **`file_original`, `sheet_original`, `row_original`** — Selected stint's source file, worksheet and row.

- **`file_original_arrest`, `sheet_original_arrest`, `row_original_arrest`** — Original arrest file, worksheet and row number; blank if no associated arrest was found.

- **`counting_grain`** — Row-grain reminder. Its target-jail admission wording means first selected stint per person/stay, not every admission.

### How the file is prepared

1. Start with DeportationData **Detention facility stints**. Find stays that
   include a visit beginning on or after January 1, 2025 to a selected jail.
   Remove records marked for removal as duplicates.
2. Look at all available facility visits in each qualifying stay, including
   earlier visits. Keep the first visit to any selected jail. For example, if
   someone entered Calhoun in 2024 and Monroe in 2025 during the same stay, the
   row describes the earlier Calhoun visit. This is why some
   `jail_admission_at` dates precede 2025.
3. Group the facility codes as Calhoun (`CALHOMI`), Monroe (`MONROMI` and
   `MNROEMI`), St. Clair (`STCLAMI`) and Chippewa (`CHIPPMI`). Keep the individual
   codes as well as the combined name.
4. Use **Arrests joined with detention stays** to add the arrest associated with
   that person and stay. If several arrest records are available, keep the
   earliest and mark `multiple_linked_arrests`. Keep the detention row even
   when no arrest can be associated with it.
5. Add easy-to-read origin labels and clearly named jail/stay admission and
   release dates. Preserve the original information for reference.

There is no end-date restriction. Filter `jail_admission_at` for first selected
admissions within your chosen period. This will not recover later jail visits
omitted by the one-row-per-stay selection.

## facility_daily_population

### Overview

**One row per represented date, with one population column per selected facility
code.** Measurements come from the separate County Jails utilization file, not
from counting admissions or journeys in the other exports.

Use monthly averages and daily maxima to describe recorded populations. Summing
across dates produces population-days, not unique people. Blank facility-days
are missing, not zero; compare periods with comparable coverage. To calculate a
combined daily peak, add facilities on each day first, then take the maximum.
Adding each facility's separate maximum does not produce that measure.

Filter `date` to the period of interest. Monthly averages and maxima describe
different aspects of population than a sum across days. Before adding
facility columns together, check for blanks: spreadsheet sums commonly ignore
blanks and can make a partially observed total look complete.

### Selection and duplicate handling

The file includes available daily measurements for the selected county-jail
codes and North Lake, with no date restriction. If a facility/date appears more
than once in the source, its first nonblank measurement is used rather than
adding the repeated values. Person-level duplicate flags do not apply to this
date-level table. Missing facility measurements remain blank; dates with no
measurements for any selected facility are not added.

### Columns

- **`date`** — Date of the population measurement, for daily plots/calendar grouping.

- **`CALHOMI`** — Source `daily_pop` for Calhoun County Jail.

- **`MONROMI`** — Source `daily_pop` for the first Monroe component.

- **`MNROEMI`** — Source `daily_pop` for the second Monroe component. Preserve both components when building a Monroe total.

- **`STCLAMI`** — Source `daily_pop` for St. Clair County Jail.

- **`CHIPPMI`** — Source `daily_pop` for Chippewa County Jail.

- **`NRLKCMI`** — Source `daily_pop` for North Lake Correctional Facility.

- **`counting_grain`** — One row per date, with population values by facility code.

- **`source_measure`** — Identifies County Jails `michigan.csv`, the `daily_pop` measure and the missing-value convention.

### How the file is prepared

1. Start with the County Jails collection's Michigan detention-utilization file,
   **michigan.csv**. Keep the daily population measurements for the selected
   county jails and North Lake.
2. Arrange the information as one date per row and one facility code per column.
   If the source repeats a facility/date, use its first nonblank measurement.
3. Leave missing measurements blank. Do not add dates with no measurements for
   any selected facility. Use the source's `daily_pop` measure, not its separate
   `midnight_pop` measure.

All available dates are included. The source material available here does not
explain exactly how `daily_pop` was calculated, so it should not be described as
midnight occupancy, facility capacity or a count of different people. The
unverified North Lake “1,800” reference is not part of this file.

## oakland_detainers

### Overview

**Each row is one detainer request sent to Oakland County Jail, after duplicate
removal.** Requests are selected using facility code `OAKLAMI`.
A detainer is an ICE request concerning a person held
by a jail/prison, including a request to hold the person or notify ICE of release.
It is a separate event from an ICE arrest or detention stint.

Use `detainer_prepare_date` for monthly request counts and
`detainer_lift_reason` for recorded outcomes such as booked into detention,
declined, superseded or other dispositions. Count rows for requests and distinct
`unique_identifier` for identified people. Several valid requests can concern
one person. Raw outcomes are retained; no binary “honored” field is exported.

`detainer_prepare_date` and `detainer_lift_reason` support comparison of request
volume and recorded outcomes over time. Keep
blank or unclear outcomes visible. Do not filter out rows just because
`apprehension_date` is blank; the request itself can still be dated and valid.

### Selection and duplicate handling

Only requests addressed to Oakland County Jail's code, `OAKLAMI`, are included,
across all available request dates. Requests marked `duplicate_drop_row = True`
are already removed; requests with a blank removal flag remain. Several
requests for the same person can be valid separate events. Neither a missing
apprehension date nor an unclear outcome is a reason for exclusion from this
file.

### Columns

- **`detainer_prepare_date`** — Request preparation/issuance date. Use for request-volume summaries, not apprehension or U.S. entry dates.

- **`detainer_type`, `detainer_type_original`** — Processed request type and original label. Can distinguish holding requests from release notifications; reliability is uncertain in the codebook.

- **`detainer_prep_threat_level`** — ICE preparation-time classification, potentially anticipating convictions from pending charges. Not proof of an existing conviction.

- **`detainer_prepared_criminality`** — Recorded conviction/pending-charge/other-immigration-violator category at preparation.

- **`detainer_lift_reason`** — Why the detainer ended; central outcome field for whether it was followed by immigration detention or another disposition. Keep missing/other outcomes separate.

- **`processing_disposition`** — Source disposition label; precise interpretation and relationship to case category are uncertain.

- **`detention_facility`, `detention_facility_code`** — Receiving jail/prison, here `OAKLAMI`. Does not establish that ICE was holding the person there, unlike facility fields in stints.

- **`facility_city`, `facility_state`, `facility_aor`** — Receiving jail's city, state and responsible ICE field-office area; not residence.

- **`entry_date`, `entry_status`** — Most recent U.S. entry date and entry-status label, not Oakland Jail admission. Entry-status usage is uncertain in the codebook.

- **`unique_identifier`** — Anonymized person ID; use distinct count for identified people.

- **`gender`, `birth_year`, `birth_country`, `citizenship_country`** — Recorded person characteristics. Gender is the source classification; citizenship and birth country differ.

- **`apprehension_date`, `apprehension_method`, `apprehension_method_simple`** — Arrest information already recorded in Detainer requests; the last field groups arrest methods broadly. Missing arrest information does not invalidate a dated request.

- **`case_category`, `case_status`** — Recorded case type/status; status may describe when ICE compiled the records rather than when the request was prepared.

- **`arrest_time_case_category`, `arrest_time_case_category_code`** — Apprehension-time case category as label and code, distinct from general case category/status.

- **`most_serious_conviction_charge`, `msc_charge_code`** — Most serious conviction recorded by ICE and its offense code. Use the description for readable categories and the code for checking against an offense reference.

- **`msc_charge_date`, `msc_conviction_date`** — Charge and conviction dates for the recorded most-serious conviction.

- **`msc_sentence_days`, `msc_sentence_months`, `msc_sentence_years`** — Sentence fields in stated units. Missing sentence information is common and is not a zero sentence. No combined sentence length is computed.

- **`conviction`** — Source grouping into violent crime, nonviolent crime or none.

- **`felon`** — Source aggravated-felony flag, whose use is uncertain in the codebook.

- **`final_order_date`, `final_order_yes_no`** — Final removal order date/flag. Does not establish that departure occurred.

- **`order_show_cause_served_yes_no`** — Source indicator for Notice to Appear (formerly Order to Show Cause) issuance/service.

- **`deportation_ordered_yes_no`** — Removal-order indicator; the codebook recommends preferring final-order date where available.

- **`tod_final_program`** — Source final-program label, retained as provided. Do not infer a transfer route or outcome from it.

- **`departed_date`, `departure_country`, `port_of_departure`** — Recorded U.S. departure/removal date, destination and port. Not release from Oakland Jail and not proof this detainer caused removal.

- **`resume_custody_yes_no`** — Source indicator whose meaning the codebook identifies as unknown.

- **`statements_made_yes_no`** — Source statements indicator with limited definition and substantial missingness noted in the codebook.

- **`biometric_match_yes_no`** — Source biometric-match indicator; exact meaning is uncertain.

- **`duplicate_drop_row`, `duplicate_likely`** — DeportationData's duplicate-removal flag and duplicate warning. Records marked for removal have already been excluded.

- **`duplicate_episode_identifier`, `duplicate_episode_first`** — Identify groups of potentially repeated requests and the first record in each group. Kept for checking how DeportationData handled duplicates.

- **`file_original`, `sheet_original`, `row_original`** — Original file, worksheet and row number, for finding the source request.

- **`counting_grain`** — Reminder: one retained Oakland County Jail detainer record per row.

### How the file is prepared

1. Start with DeportationData **Detainer requests**. Keep requests addressed to
   facility code `OAKLAMI`, the code used here for Oakland County Jail.
2. Remove records marked for removal as duplicates; retain records whose
   duplicate-removal flag is blank. Keep all original information, including
   any arrest, case and U.S. departure details already present in this source.
3. Arrange request/facility information toward the left and duplicate/source
   references toward the right.

All available request dates are included; outcomes remain as recorded by the
source. This selection does not cover every possible detainer recipient in
Oakland County. No information from the separate arrests or detention files is
added to these rows.

## Data Sources

### DeportationData sources

These spreadsheets draw on the following Deportation Data Project sources,
which organize records provided by ICE. The
[ICE documentation and frequently asked questions](https://deportationdata.org/docs/ice.html)
explain the collection, while the
[processed ICE data download page](https://deportationdata.org/data/processed/ice.html)
provides the source datasets. The
[ICE core data codebook](https://deportationdata.org/docs/ice/codebook.html)
explains field definitions and limitations. These links lead to external
source material, not to the four prepared spreadsheets described here.

- **Arrests** records ICE arrest events. It supplies the initial list of arrests
  whose cities can be assigned to Oakland County.
- **Arrests joined with detention stays** associates arrests with subsequent
  detention. It connects Oakland arrests to stays for the journeys spreadsheet,
  and supplies arrest origins for the county-jail admissions spreadsheet.
- **Detention facility stints** records time at individual facilities. It adds
  the ordered facility visits to Oakland journeys and supplies the county-jail
  visits used to select admissions.
- **Detention stays** describes the full continuous period in detention across
  transfers. The stay information shown here is carried in the associated arrest
  and facility-stint records; it is not a separate spreadsheet you need to merge.
- **Detainer requests** records requests sent to jails/prisons. Oakland County
  Jail requests are selected directly from this source, including any person,
  arrest, case and departure information already recorded there.

Arrest-to-detention associations are approximate. DeportationData considers
arrests from five days before to ten days after a stay begins, choosing the
closest eligible arrest where necessary. Some stays begin without an ICE arrest
record, for example after a border arrest by another agency. This is why the
admissions spreadsheet can contain a valid detention entry with no arrest origin.
See the codebook's
[matching explanation](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays).

### Geography and facilities

Oakland arrest selection uses the Missouri Census Data Center's
[2020 U.S. place-to-county reference](https://mcdc.missouri.edu/geography/reference/US_place-to-county_2020.html),
available as a
[direct CSV download](https://mcdc.missouri.edu/geography/reference/US_place-to-county_2020.csv).
MCDC lists it among its
[geographic reference reports](https://mcdc.missouri.edu/geography/reference/).
The Census Bureau explains the
[geographic identifiers used for places and counties](https://www.census.gov/programs-surveys/geography/guidance/geo-identifiers.html).

The locally downloaded source artifact is
`data/geography/us_place_to_county_2020_mcdc.csv`; the reviewed local name list
is `data/geography/mi_place_aliases.csv`. These are preparation references, not
additional spreadsheets the reader needs to analyze. The name list covers
Michigan spelling variations and local names. Places that could be in more than one county are
excluded. The additional names include townships and unincorporated places;
they need not be incorporated cities. County assignment is based on the recorded
place name, not an exact arrest address.

The four selected jail groups are provisionally Calhoun, Monroe, St. Clair and
Chippewa, with both Monroe facility codes retained. Geographic columns that
describe a detention facility are supplied by DeportationData and should not be
used as the person's arrest location or home address.

### County Jails utilization data

Population data comes from the local source artifact
[michigan.csv](<../County Jails/Detention Utilization /michigan.csv>) in the County
Jails collection's Detention Utilization folder. It supplies existing daily
population figures; they are not calculated from the admissions spreadsheet.
Its accompanying local source document,
[ICE Data Code Book Link](<../County Jails/Detention Utilization /ICE Data Code Book Link.docx>),
points to the external
[ICE core data codebook](https://deportationdata.org/docs/ice/codebook.html).
These local-file links require access to the project source collection and may
not open for recipients of the shared spreadsheets alone.

The external
[ICE detention facilities codebook](https://deportationdata.org/docs/ice/codebook-facilities.html)
provides related facility documentation. A public download or dedicated
methodology page for this exact local Michigan daily series has not been
verified. Its `daily_pop` and `midnight_pop` definitions therefore remain an open
source question; the general facility codebook is not proof of how those
measurements were calculated.

### Duplicate rules and date coverage

For arrests, facility visits and detainers, records with
`duplicate_drop_row = True` have already been removed. Records with a blank flag
are retained. Other duplicate-warning columns are available for review but do
not trigger additional exclusions. There is no need to apply the duplicate
removal a second time when using these spreadsheets.

Identical journey records are combined. The admissions file deliberately keeps
one selected jail visit and one arrest origin per person/stay. A later event or
separate stay involving the same person can still be a valid additional row.
In the population file, a repeated facility/date uses the first nonblank value;
the person-event duplicate flags do not apply to that file.

The analysis notebook displays an inclusion audit with the number of rows kept,
the source rows considered, duplicate exclusions, and other exclusions. This
audit records how the spreadsheets were prepared; it is not an additional
spreadsheet or a set of columns in these files. The exported files contain the
retained rows only.

The analytical goal is January 2025 through the latest complete usable month,
with earlier context. **Current exports do not enforce one common date window
or automatically remove incomplete final months.** Apply explicit date filters
and check source coverage before calling a month complete.

| File | Dates included | Observed dates, reviewed September 20, 2026 |
| --- | --- | --- |
| Oakland journeys | All available qualifying arrests | Arrests October 18, 2022–August 5, 2026. |
| Four-county admissions | Stays with a selected jail visit beginning from January 1, 2025; the row shows the first selected jail visit in that stay | Selected first admissions May 2, 2024–August 4, 2026. The first visit can predate 2025. |
| Daily population | No date filter | October 1, 2008–March 10, 2026; facility-specific coverage varies. |
| Oakland detainers | No date filter | Requests October 25, 2022–August 3, 2026. |

These are the ranges in the files reviewed, not a guarantee that every facility
or month has complete information. Later spreadsheet releases may have different
coverage. For comparisons, choose a period supported by all relevant sources
and keep missing information visible.
