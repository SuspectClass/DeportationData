# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags
#     formats: ipynb,py:percent
#     notebook_metadata_filter: -kernelspec
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
# ---

# %% [markdown] tags=["report_internal"]
# # Macomb County ICE Data Report
#
# This notebook produces the six-question report and its supporting data sheets.
#

# %% [markdown] tags=["report_internal"]
# ## Internal: Notebook setup and data checks

# %% tags=["parameters"]
# A snapshot or automated run injects every value here. Interactively the defaults apply:
# inputs come from the registry's input_root, the report goes to ../exports/analysis-macomb.
PROJECT_ROOT = ".."
INPUT_ROOT = None
OUTPUT_ROOT = None  # the report's own folder, used when AUTOMATED_RUN is True
TEMPLATE_NOTEBOOK_PATH = None  # the .ipynb being executed
REPORT_CONFIG = "config/reports.toml"
REPORT_ID = "analysis-macomb"
AUTOMATED_RUN = False  # True when executed by a snapshot, False in an interactive session
REPRODUCE_PUBLICATION = ""  # the published run the guide tells readers to reproduce; the runner sets it from [storage] guide_location


# %%
# %load_ext autoreload
# %autoreload 2

import os
import shutil
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

# Locate the code directory even when Jupyter was launched from its parent.
NOTEBOOK_DIR = os.getcwd()
if not os.path.isdir(os.path.join(NOTEBOOK_DIR, "deportation")):
    candidates = [
        os.path.join(NOTEBOOK_DIR, "code"),
        os.path.dirname(NOTEBOOK_DIR),
    ]
    NOTEBOOK_DIR = next((p for p in candidates if os.path.isdir(os.path.join(p, "deportation"))), NOTEBOOK_DIR)
if NOTEBOOK_DIR not in sys.path:
    sys.path.insert(0, NOTEBOOK_DIR)

# Read tagged templates from the exact .ipynb being executed (Papermill or VS Code).
REPORT_TEMPLATE_NOTEBOOK_PATH = (
    Path(TEMPLATE_NOTEBOOK_PATH) if TEMPLATE_NOTEBOOK_PATH
    else Path(NOTEBOOK_DIR) / "macomb_county_report.ipynb"
)

# Import project utilities
from deportation.config import (
    PARQUET_DIR,
    DATASET_INPUTS,
    REFERENCE_INPUTS,
    SOURCE_DATA_URL,
    load_report,
    location_base,
    output_directory,
)
from deportation.db import get_default_con, query
from deportation.figures import FigureManager
from deportation.read_inputs import ReadInputs
from deportation.guide_reproduce import reproduce_section
from deportation.report_adapter import ProjectInteractiveReport
from deportation.shared_text import DETAINER_SENTENCE, WHAT_IS_A_DETAINER, BOOKED_IS_NOT_DEPORTED_FAQ  # noqa: F401 (the report templates use these)
from deportation.report_display import emit, markdown
from deportation.report_templates import render_tagged_markdown_cells, render_markdown_template
from deportation.analysis import (
    get_dataset_inventory,
    fmt_table,
)

REPORT_NAME = 'Macomb County'

# Resolve the registry entry, the input root and the report's own folder explicitly. A snapshot
# injects absolute PROJECT_ROOT, INPUT_ROOT and OUTPUT_ROOT; interactively the project root is
# the directory found above and the report goes to the registry's output location.
project_root = Path(PROJECT_ROOT).resolve() if AUTOMATED_RUN else Path(NOTEBOOK_DIR)
report = load_report(project_root, REPORT_CONFIG, REPORT_ID)
input_location = INPUT_ROOT or report.input_root
input_root = location_base(project_root, input_location) / input_location
if AUTOMATED_RUN:
    if not OUTPUT_ROOT:
        raise ValueError("An automated run needs OUTPUT_ROOT, the report's own folder.")
    OUTPUT_DIRECTORY = Path(OUTPUT_ROOT)
else:
    OUTPUT_DIRECTORY = output_directory(project_root, report)

# Read every input through ReadInputs (an InputFiles that also remembers what was read, for the guide): an automated run records the files named here in the
# manifest (and only these). Each name is resolved once, because every call hashes the file.
# A missing file fails with its name and the folder searched.
inputs = ReadInputs(input_root, OUTPUT_ROOT if AUTOMATED_RUN else None)
try:
    dataset_paths = {view: str(inputs.file(name)) for view, name in DATASET_INPUTS.items()}
    mcdc_crosswalk_path = inputs.file(REFERENCE_INPUTS['mcdc_place_county_crosswalk'])
    michigan_aliases_path = inputs.file(REFERENCE_INPUTS['michigan_place_aliases'])
    offense_codebook_path = inputs.file(REFERENCE_INPUTS['offense_codebook'])
except FileNotFoundError as error:
    raise FileNotFoundError(
        f"{error}\nDownload the Deportation Data Project ICE files from {SOURCE_DATA_URL} "
        "and place the five core Parquet files in parquet/ beside this repository; the reference "
        "files go under data/ (see the README), then rerun the notebook."
    ) from error

# Report configuration. Set arrest dates here to limit the county cohort;
# None keeps the full available arrest-date range.
start_date = None
end_date = None

# Output locations are grouped here so they are easy to find and adjust.
TABLE_PREFIX = 'macomb'
DETAINER_REQUESTS_TABLE = f"{TABLE_PREFIX}_detainer_requests"
ARRESTS_TABLE = f"{TABLE_PREFIX}_arrests"
DETENTION_STINTS_TABLE = f"{TABLE_PREFIX}_detention_stints"
ARREST_DETAINER_MATCHES_TABLE = f"{TABLE_PREFIX}_arrest_detainer_matches"

ANALYSIS_DIR = OUTPUT_DIRECTORY
TABLE_DOCS_DIR = ANALYSIS_DIR
REPORT_PATH = ANALYSIS_DIR / 'ANALYSIS-MACOMB.md'
Q1_FIGURE_PATH = ANALYSIS_DIR / 'macomb_detainer_requests_by_month.png'
Q2_FIGURE_PATH = ANALYSIS_DIR / 'macomb_detainer_disposition_groups.png'
Q3_FIGURE_PATH = ANALYSIS_DIR / 'macomb_honored_detainers_criminality_by_month.png'
Q4_FIGURE_PATH = ANALYSIS_DIR / 'macomb_county_arrests_by_month.png'
Q5_FIGURE_PATH = ANALYSIS_DIR / 'macomb_arrests_by_location.png'
Q6_JOURNEY_FIGURE_PATH = ANALYSIS_DIR / 'macomb_arrest_detention_journeys_sankey.png'
DETAINER_REQUESTS_PATH = ANALYSIS_DIR / f"{DETAINER_REQUESTS_TABLE}.tsv"
ARRESTS_PATH = ANALYSIS_DIR / f"{ARRESTS_TABLE}.tsv"
DETENTION_STINTS_PATH = ANALYSIS_DIR / f"{DETENTION_STINTS_TABLE}.tsv"
ARREST_DETAINER_MATCHES_PATH = ANALYSIS_DIR / f"{ARREST_DETAINER_MATCHES_TABLE}.tsv"

# Plotting & Display Configuration
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.figsize'] = (11, 5)
plt.rcParams['font.size'] = 11

from deportation.report_figures import create_journey_sankey


# %%
# Initialize DuckDB connection with views registered over all source Parquet files
con = get_default_con(dataset_paths)
print("DuckDB virtual views registered successfully:")
print(f"Source data directory: {PARQUET_DIR}")
for row in con.execute("SHOW TABLES").fetchall():
    print(f"  • {row[0]}")


# %% [markdown] tags=["report_internal"]
# ## Internal: Dataset Inventory
#
# Source-table counts and date ranges for analyst verification.
#

# %%
inventory_df = get_dataset_inventory(con=con, files=dataset_paths)
fmt_table(inventory_df, title="Core Parquet Datasets Inventory")

display(inventory_df[[
    'label', 'records', 'unique_individuals', 'start_date', 'end_date', 'file_size_mb'
]].style.format({
    'records': '{:,}',
    'unique_individuals': '{:,}',
    'file_size_mb': '{:,.1f} MB'
}))


# %% [markdown] tags=["report_internal"]
# ## Internal: Geographic references
#
# These references support county assignment and validation. The detailed selection rules are summarized in the report FAQ.
#

# %%
# Register geographic reference data as small DuckDB views.
con.execute(f"""
CREATE OR REPLACE VIEW mcdc_place_counties AS
SELECT *
FROM read_csv_auto(
    '{mcdc_crosswalk_path}',
    header=true, all_varchar=true, encoding='latin-1'
)
""")

con.execute(f"""
CREATE OR REPLACE VIEW mi_place_aliases AS
SELECT *
FROM read_csv_auto(
    '{michigan_aliases_path}',
    header=true, all_varchar=true
)
""")

print(con.execute("SELECT COUNT(*) AS rows FROM mcdc_place_counties").fetchdf())
print(con.execute("SELECT COUNT(*) AS rows FROM mi_place_aliases").fetchdf())


# %% [markdown] tags=["report_internal"]
# ### Sample Rows

# %%
query("""
    SELECT *
    FROM arrests
    WHERE apprehension_state_filled_in = 'MICHIGAN'
    LIMIT 10
""", con=con)

# %%
query("""
    SELECT *
    FROM detention_stints
    LIMIT 10
""", con=con)

# %%
query("""
    SELECT *
    FROM detention_stays
    LIMIT 10
""", con=con)

# %%
query("""
    SELECT *
    FROM detainers
    LIMIT 10
""", con=con)

# %% [markdown] tags=["report_internal"]
# ## Internal: Conviction codebook check
#
# The local TSV is a tab-separated crosswalk for `most_serious_conviction_code` values. It supplies the crime category, NCIC charge category, charge label, parameters, and default ICE criminal offense level. The source file is `ice_criminal_offense_levels_business_rules.tsv`.

# %%
# Load and preview the locally converted ICE offense-code crosswalk.
offense_codebook = pd.read_csv(offense_codebook_path, sep='\t', dtype=str).fillna('')
offense_codebook.columns = [column.strip() for column in offense_codebook.columns]
display(offense_codebook.head(10))
print(f'{len(offense_codebook):,} offense-code rows loaded from {offense_codebook_path}')

# %% [markdown] tags=["report_internal"]
# ## Internal: County cohort and linked journeys
#
# These checks build the county arrest cohort and trace linked detention records. Detainer requests use a separate facility-based selection.

# %%
from deportation.locality_reports import Locality, get_locality_arrest_cohort

# Shared arrest-date controls apply to the cohort, exclusions table, and journeys.
county_locality = Locality(
    county_fips="26099",
    state_abbreviation="MI",
    state_name="MICHIGAN",
    alias_view="mi_place_aliases",
)
county_cohort = get_locality_arrest_cohort(
    county_locality,
    start_date=start_date, end_date=end_date, con=con,
)
county_candidates = county_cohort.candidates
county_arrests = county_cohort.accepted
county_ambiguous_arrests = county_cohort.ambiguous
county_duplicate_arrests = county_cohort.duplicates

print(f"Candidate arrest records: {len(county_candidates):,}")
print(f"Included with multiple candidate counties: {len(county_ambiguous_arrests):,}")
print(f"Excluded source-flagged duplicate records: {len(county_duplicate_arrests):,}")
print(f"Accepted Macomb arrest records (arrests): {len(county_arrests):,}")


# %% [markdown] tags=["report_internal"]
# ## Internal: Journey data
#
# Preview journey coverage and event ordering before report assembly.
#

# %%
from deportation import summarize_journey_flows
from deportation.journeys import JourneyFacilityKey
from deportation.locality_reports import get_locality_arrest_journeys

county_journeys, invalid_source_rows = get_locality_arrest_journeys(
    county_arrests, county_locality, con=con,
)
print(f"Accepted source arrests excluded from journeys for missing person/source identifiers: {invalid_source_rows:,}")

arrest_stops = county_journeys.loc[county_journeys.stop_order.eq(0)]
journey_quality = pd.Series({
    "Arrest-linked journeys": len(arrest_stops),
    "Distinct people": arrest_stops.person_id.nunique(),
    "Recorded detention stints": county_journeys.event_type.eq("detention").sum(),
    "Arrests without a linked detention stay": arrest_stops.has_detention_stay.eq(False).sum(),
    "Linked stays without matched stints": (arrest_stops.has_detention_stay & arrest_stops.recorded_stints.eq(0)).sum(),
    "Journeys with missing/tied stint entry times": arrest_stops.order_uncertain.sum(),
    "Journeys with booking before apprehension": arrest_stops.booking_before_apprehension.sum(),
    "Journeys with a stint count mismatch": arrest_stops.stint_count_mismatch.sum(),
}, name="Count")
display(journey_quality.to_frame())
preview_ids = arrest_stops.journey_id.head(3)
display(county_journeys.loc[county_journeys.journey_id.isin(preview_ids), [
    "person_id", "journey_id", "stay_id", "stop_order", "event_type", "location",
    "facility_code", "entered_at", "left_at",
]])



# %% [markdown] tags=["report_internal"]
# ## Internal: Reporting window setup
#
# Results begin January 1, 2025 and end at the latest complete month in the detainer source.

# %%
from collections import OrderedDict

COUNTY_NAME = "Macomb County"

# The reporting window starts on this fixed date and ends at the last complete
# month supported by the latest detainer preparation date for this facility.
START_DATE = pd.Timestamp('2025-01-01')
latest_detainer_row = con.execute("""
    SELECT MAX(CAST(detainer_prepare_date AS DATE))
    FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
""").fetchone()
if latest_detainer_row is None:
    raise RuntimeError('The Macomb County Jail detainer date query returned no row.')
latest_detainer_prepare_date = pd.to_datetime(latest_detainer_row[0])
if pd.isna(latest_detainer_prepare_date):
    raise RuntimeError('No detainer preparation dates are available for the selected facility.')
END_DATE = latest_detainer_prepare_date.to_period('M').start_time - pd.Timedelta(days=1)
if END_DATE < START_DATE:
    raise RuntimeError('The Macomb County Jail detainer source has no complete month on or after January 1, 2025.')
REPORTING_PERIOD = f"{START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}"

ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
figman = FigureManager(number_figures=False)
# Record what each cell displays, so the last cell can write the report.
session = ProjectInteractiveReport(REPORT_TEMPLATE_NOTEBOOK_PATH)
TABLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
report_sections = OrderedDict()
months = pd.date_range(START_DATE, END_DATE, freq='MS')

print(f'{REPORT_NAME} reporting window: {START_DATE:%Y-%m-%d} through {END_DATE:%Y-%m-%d}')
print(f'Latest Macomb County Jail detainer preparation date: {latest_detainer_prepare_date:%Y-%m-%d}')
print(f'{REPORT_NAME} output directory: {ANALYSIS_DIR}')

# Question 5 classifies only landmarks that explicitly name these facilities.
MACOMB_JAIL_LANDMARK = "MACOMB COUNTY JAIL"
MACOMB_CORRECTIONAL_LANDMARK = "MACOMB CORRECTIONAL FACILITY"

HANDOFF_PATHS = OrderedDict([
    (DETAINER_REQUESTS_TABLE, DETAINER_REQUESTS_PATH),
    (ARRESTS_TABLE, ARRESTS_PATH),
    (DETENTION_STINTS_TABLE, DETENTION_STINTS_PATH),
    (ARREST_DETAINER_MATCHES_TABLE, ARREST_DETAINER_MATCHES_PATH),
])

# %% [markdown] tags=["markdown-template:macomb-intro"]
# # ICE detainers, arrests, and detention outcomes in Macomb County
#
# This report examines ICE detainer requests sent to Macomb County Jail, arrests recorded in Macomb County, and subsequent detention paths and outcomes. Detainer requests and arrests cover the period from {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}.
#
# {DETAINER_SENTENCE}
#
# This analysis is based on data from the [Deportation Data Project](https://deportationdata.org/); for a detailed description of the data and its definitions see [ICE core data codebook](https://deportationdata.org/docs/ice/codebook).  For details on how we identified locations in Macomb County, along with caveats and limitations, see the frequently asked questions at the end of this document. Supporting data sheets, field definitions, and derivations are described in the companion Macomb County Data and Methods Guide.

# %%
report_intro = render_markdown_template(
    'macomb-intro', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH,
)
markdown(report_intro, 'macomb-intro')


# %% [markdown] tags=["report_internal"]
# ### Internal: Prepare detainer request totals
#
# The primary measure is the number of deduplicated detainer requests prepared each month. The monthly data sheet retains distinct identified people, requests without a person identifier, and additional within-month requests as audit fields, but those measures are not mixed into the request-volume chart.
#
#

# %%
markdown(WHAT_IS_A_DETAINER, "what-is-a-detainer")

# %% [markdown]
# ## 1. How many Macomb County Jail detainer requests did ICE issue?

# %% [markdown] tags=["markdown-template:macomb-question-1-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE data records **{q1_requests:,} detainer requests** sent to Macomb County Jail. Repeated requests for the same person remain separate requests.


# %%
q1_monthly = query(f"""
    SELECT
        DATE_TRUNC('month', CAST(detainer_prepare_date AS DATE))::DATE AS month,
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id,
        COUNT(unique_identifier) - COUNT(DISTINCT unique_identifier) AS additional_identified_requests
    FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{START_DATE:%Y-%m-%d}'
                                                     AND DATE '{END_DATE:%Y-%m-%d}'
    GROUP BY 1
    ORDER BY 1
""", con=con)
q1_monthly['month'] = pd.to_datetime(q1_monthly['month'])
q1_monthly = (
    q1_monthly.set_index('month').reindex(months, fill_value=0)
    .rename_axis('month').reset_index()
)
for column in ['request_count', 'identified_people', 'requests_missing_person_id', 'additional_identified_requests']:
    q1_monthly[column] = q1_monthly[column].astype(int)

q1_period = query(f"""
    SELECT
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id,
        COUNT(unique_identifier) - COUNT(DISTINCT unique_identifier) AS additional_identified_requests
    FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{START_DATE:%Y-%m-%d}'
                                                     AND DATE '{END_DATE:%Y-%m-%d}'
""", con=con).iloc[0]
q1_source_audit = query(f"""
    SELECT
        COUNT(*) AS source_rows,
        COUNT(*) FILTER (WHERE COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)) AS duplicate_rows_excluded
    FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{START_DATE:%Y-%m-%d}'
                                                     AND DATE '{END_DATE:%Y-%m-%d}'
""", con=con).iloc[0]

q1_monthly['counting_grain'] = 'one row per complete calendar month'

fmt_table(q1_monthly.drop(columns='counting_grain'), title='Monthly Macomb County Jail Detainer Requests')

# %%
q1_requests = int(q1_period['request_count'])
q1_requests_missing_person_id = int(q1_period['requests_missing_person_id'])
q1_duplicates = int(q1_source_audit['duplicate_rows_excluded'])

# %%
q1_summary = render_markdown_template('macomb-question-1-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections['question_1'] = q1_summary
markdown(q1_summary, 'macomb-question-1-summary')

# %%
import matplotlib.dates as mdates

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(q1_monthly['month'], q1_monthly['request_count'], marker='o', linewidth=2.2, color='#3569a8')
ax.set_title('Macomb County Jail detainer requests by month')
ax.set_xlabel('Detainer preparation month')
ax.set_ylabel('Deduplicated detainer requests')
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()

figman.render(fig, Q1_FIGURE_PATH.stem,
               alt_text="Monthly Macomb County Jail detainer requests")

# %% [markdown]
# ## 2. What dispositions were recorded for the requests?

# %% [markdown] tags=["markdown-template:macomb-question-2-summary"]
# ICE recorded **{q2_booked_request_count:,} of {q1_requests:,} requests ({q2_booked_request_share_pct:.1f}%) as booked into detention**, involving {q2_booked_identified_people:,} individuals. The remaining {q2_non_booked_requests:,} requests have another or missing recorded disposition.
#
# {q2_declined_sentence}
#
# {q2_table_markdown}


# %%
q2_observed = query(f"""
    WITH filtered AS (
        SELECT
            DATE_TRUNC('month', CAST(detainer_prepare_date AS DATE))::DATE AS month,
            COALESCE(NULLIF(TRIM(detainer_lift_reason), ''), 'Missing / Unspecified') AS disposition,
            unique_identifier
        FROM detainers
        WHERE detention_facility_code = 'MACCOMI'
          AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
          AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{START_DATE:%Y-%m-%d}'
                                                         AND DATE '{END_DATE:%Y-%m-%d}'
    ), monthly_totals AS (
        SELECT month, COUNT(*) AS month_total_requests, COUNT(DISTINCT unique_identifier) AS month_total_identified_people
        FROM filtered
        GROUP BY month
    )
    SELECT
        f.month,
        f.disposition,
        COUNT(*) AS request_count,
        COUNT(DISTINCT f.unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE f.unique_identifier IS NULL) AS requests_missing_person_id,
        t.month_total_requests,
        t.month_total_identified_people,
        ROUND(100.0 * COUNT(*) / NULLIF(t.month_total_requests, 0), 1) AS request_share_pct
    FROM filtered f
    JOIN monthly_totals t USING (month)
    GROUP BY f.month, f.disposition, t.month_total_requests, t.month_total_identified_people
    ORDER BY f.month, f.disposition
""", con=con)
q2_observed['month'] = pd.to_datetime(q2_observed['month'])

q2_disposition_order = [
    'Booked into Detention',
    'Detainer Declined by LEA',
    *sorted(d for d in q2_observed['disposition'].unique() if d not in {'Booked into Detention', 'Detainer Declined by LEA'}),
]
q2_grid = pd.MultiIndex.from_product(
    [months, q2_disposition_order], names=['month', 'disposition']
).to_frame(index=False)
q2_month_totals = q1_monthly[[
    'month', 'request_count', 'identified_people'
]].rename(columns={
    'request_count': 'month_total_requests',
    'identified_people': 'month_total_identified_people',
})
q2_monthly = q2_grid.merge(
    q2_observed.drop(columns=['month_total_requests', 'month_total_identified_people', 'request_share_pct']),
    on=['month', 'disposition'], how='left'
).merge(q2_month_totals, on='month', how='left')
for column in ['request_count', 'identified_people', 'requests_missing_person_id', 'month_total_requests', 'month_total_identified_people']:
    q2_monthly[column] = q2_monthly[column].fillna(0).astype(int)
q2_monthly['request_share_pct'] = np.where(
    q2_monthly['month_total_requests'].gt(0),
    (100 * q2_monthly['request_count'] / q2_monthly['month_total_requests']).round(1),
    np.nan,
)
q2_monthly['counting_grain'] = 'one row per complete calendar month and recorded disposition'

q2_period = query(f"""
    SELECT
        COALESCE(NULLIF(TRIM(detainer_lift_reason), ''), 'Missing / Unspecified') AS disposition,
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id
    FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{START_DATE:%Y-%m-%d}'
                                                     AND DATE '{END_DATE:%Y-%m-%d}'
    GROUP BY 1
    ORDER BY request_count DESC, disposition
""", con=con)
q2_period['request_share_pct'] = (100 * q2_period['request_count'] / q1_requests).round(1)
q2_report_groups = query(f"""
    WITH classified AS (
        SELECT
            CASE
                WHEN detainer_lift_reason = 'Booked into Detention' THEN 'Booked into Detention'
                WHEN detainer_lift_reason = 'Detainer Declined by LEA' THEN 'Detainer Declined by LEA'
                WHEN detainer_lift_reason IS NULL OR TRIM(detainer_lift_reason) = '' THEN 'Missing / Unspecified'
                ELSE 'Other'
            END AS report_group,
            unique_identifier
        FROM detainers
        WHERE detention_facility_code = 'MACCOMI'
          AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
          AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{START_DATE:%Y-%m-%d}'
                                                         AND DATE '{END_DATE:%Y-%m-%d}'
    )
    SELECT
        report_group,
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id
    FROM classified
    GROUP BY report_group
""", con=con)
q2_report_group_order = [
    'Booked into Detention', 'Detainer Declined by LEA', 'Missing / Unspecified', 'Other'
]
q2_report_groups['report_order'] = q2_report_groups['report_group'].map(
    {name: index for index, name in enumerate(q2_report_group_order)}
)
q2_report_groups = q2_report_groups.sort_values('report_order').drop(columns='report_order').reset_index(drop=True)
q2_report_groups['request_share_pct'] = (
    100 * q2_report_groups['request_count'] / q1_requests
).round(1)
if int(q2_report_groups['request_count'].sum()) != q1_requests:
    raise RuntimeError('Question 2 report groups do not reconcile to the Question 1 request denominator.')

fmt_table(q2_period, title='Macomb County Jail Detainer Dispositions, Full Reporting Period')
display(q2_monthly.head(12))

# %%
q2_booked = q2_report_groups.loc[q2_report_groups['report_group'].eq('Booked into Detention')]
if len(q2_booked) != 1:
    raise RuntimeError('Expected exactly one Booked into Detention disposition row.')
q2_booked = q2_booked.iloc[0]
q2_declined = q2_report_groups.loc[q2_report_groups['report_group'].eq('Detainer Declined by LEA')]
q2_declined_requests = int(q2_declined['request_count'].iloc[0]) if len(q2_declined) else 0
if q2_declined_requests == 0:
    q2_declined_sentence = 'No requests are explicitly recorded as `Detainer Declined by LEA`.'
elif q2_declined_requests == 1:
    q2_declined_sentence = 'One request is explicitly recorded as `Detainer Declined by LEA`.'
else:
    q2_declined_sentence = f'{q2_declined_requests:,} requests are explicitly recorded as `Detainer Declined by LEA`.'
q2_non_booked_requests = q1_requests - int(q2_booked['request_count'])
q2_other_source_labels = q2_period.loc[
    ~q2_period['disposition'].isin({'Booked into Detention', 'Detainer Declined by LEA', 'Missing / Unspecified'}),
    'disposition',
].tolist()
q2_other_labels_text = ', '.join(f'`{label}`' for label in q2_other_source_labels)
q2_other_source_rows = q2_period.loc[
    q2_period['disposition'].isin(q2_other_source_labels)
]
q2_other_reason_bullets = '\n'.join(
    f"  - `{row.disposition}` — {int(row.request_count):,} request"
    f"{'s' if int(row.request_count) != 1 else ''}"
    for row in q2_other_source_rows.itertuples(index=False)
)
q2_booked_count = int(q2_booked['request_count'])
q2_declined_count = int(q2_declined['request_count'].iloc[0]) if len(q2_declined) else 0
q2_missing_count = int(
    q2_report_groups.loc[
        q2_report_groups['report_group'].eq('Missing / Unspecified'), 'request_count'
    ].sum()
)
q2_other_count = int(
    q2_report_groups.loc[q2_report_groups['report_group'].eq('Other'), 'request_count'].sum()
)
q2_report_table = q2_report_groups.rename(columns={
    'report_group': 'Disposition group',
    'request_count': 'Requests',
    'identified_people': 'Identified people',
    'requests_missing_person_id': 'Requests missing person ID',
    'request_share_pct': 'Share of requests',
})
q2_report_table['Share of requests'] = q2_report_table['Share of requests'].map(lambda value: f'{value:.1f}%')
q2_headers = list(q2_report_table.columns)
q2_table_lines = [
    '| ' + ' | '.join(q2_headers) + ' |',
    '| ' + ' | '.join(['---'] * len(q2_headers)) + ' |',
]
for row in q2_report_table.itertuples(index=False, name=None):
    q2_table_lines.append('| ' + ' | '.join(str(value) for value in row) + ' |')
q2_table_markdown = '\n'.join(q2_table_lines)
q2_booked_identified_people = int(q2_booked['identified_people'])
q2_booked_request_count = int(q2_booked['request_count'])
q2_booked_request_share_pct = float(q2_booked['request_share_pct'])
# %%
q2_summary = render_markdown_template('macomb-question-2-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections['question_2'] = q2_summary
markdown(q2_summary, 'macomb-question-2-summary')

# %%
q2_group_colors = ['#2e7d32', '#b71c1c', '#9e9e9e', '#3569a8']
q2_group_counts = q2_report_groups['request_count'].astype(int).to_numpy()
q2_group_legend = [
    f"{row.report_group}: {int(row.request_count):,} ({float(row.request_share_pct):.1f}%)"
    for row in q2_report_groups.itertuples(index=False)
]
fig, ax = plt.subplots(figsize=(9, 6.5))
wedges, _, _ = ax.pie(
    q2_group_counts,
    colors=q2_group_colors,
    startangle=90,
    counterclock=False,
    autopct=lambda pct: f'{pct:.1f}%' if pct >= 2 else '',
    pctdistance=0.7,
    textprops={'fontsize': 11},
    wedgeprops={'edgecolor': 'white', 'linewidth': 1.2},
)
ax.set_title('Macomb County Jail detainer requests by recorded disposition', pad=16)
ax.legend(wedges, q2_group_legend, title='Report group', loc='center left', bbox_to_anchor=(0.98, 0.5), frameon=True)
ax.axis('equal')
fig.tight_layout()
figman.render(fig, Q2_FIGURE_PATH.stem,
               alt_text="Macomb County Jail detainer disposition groups")

# %% [markdown] tags=["data-guide:introduction", "report_internal"]
# # Macomb County Data and Methods Guide
#
# This guide accompanies “ICE detainers, arrests, and detention outcomes in Macomb County.” It documents the supporting data for {REPORTING_PERIOD}, including source selection, field definitions, and derivations. The main report presents the findings and their limitations.

# %% [markdown] tags=["data-guide:supporting-data", "report_internal"]
# ## Supporting data by report question
#
# ### Questions 1 through 3 Detainer requests and classifications

# %% [markdown] tags=["markdown-template:macomb-question-2-data-sheet-note", "data-guide:detainers", "report_internal"]
# For more details see the data sheet `macomb_detainer_requests`, in particular the `detainer_lift_reason` field.
#
# The data sheet `macomb_detainer_requests` contains the preparation date and month, exact source criminality label, `criminality_group`, and lift reason for every request.

# %%
q2_data_sheet_note = render_markdown_template('macomb-question-2-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.



# %% [markdown]
# ## 3. What criminality classifications were recorded for requests that resulted in ICE custody?

# %% [markdown] tags=["markdown-template:macomb-question-3-summary"]
# **{q3_no_conviction_requests:,} of the {q3_booked_requests:,} requests that resulted in ICE custody ({q3_no_conviction_pct:.1f}%) concerned people ICE classified as having no criminal conviction when the detainer was prepared.** Of those requests, {q3_pending_requests:,} involved pending criminal charges and {q3_other_requests:,} involved neither criminal charges nor convictions. Another {q3_convicted_requests:,} requests ({q3_convicted_pct:.1f}%) involved people classified as having a criminal conviction. These percentages count requests, not distinct people.
#
# {q3_table_markdown}
#
# The stacked bar chart shows how the recorded composition changes by detainer request month.


# %%
# Question 3: monthly criminality composition among requests recorded as booked into detention.
q3_monthly_observed = query(f"""
    WITH filtered AS (
        SELECT
            DATE_TRUNC('month', CAST(detainer_prepare_date AS DATE))::DATE AS month,
            CASE
                WHEN NULLIF(TRIM(detainer_prepared_criminality), '') IS NULL THEN 'Missing / Unknown'
                WHEN TRIM(detainer_prepared_criminality) IN (
                    '1 Convicted Criminal',
                    '2 Pending Criminal Charges',
                    '3 Other Immigration Violator'
                ) THEN TRIM(detainer_prepared_criminality)
                ELSE 'Missing / Unknown'
            END AS criminality,
            unique_identifier
        FROM detainers
        WHERE detention_facility_code = 'MACCOMI'
          AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
          AND detainer_lift_reason = 'Booked into Detention'
          AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{START_DATE:%Y-%m-%d}'
                                                         AND DATE '{END_DATE:%Y-%m-%d}'
    ), monthly_totals AS (
        SELECT
            month,
            COUNT(*) AS month_total_booked_requests,
            COUNT(DISTINCT unique_identifier) AS month_total_booked_identified_people
        FROM filtered
        GROUP BY month
    )
    SELECT
        f.month,
        f.criminality,
        COUNT(*) AS request_count,
        COUNT(DISTINCT f.unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE f.unique_identifier IS NULL) AS requests_missing_person_id,
        t.month_total_booked_requests,
        t.month_total_booked_identified_people
    FROM filtered f
    JOIN monthly_totals t USING (month)
    GROUP BY f.month, f.criminality, t.month_total_booked_requests, t.month_total_booked_identified_people
    ORDER BY f.month, f.criminality
""", con=con)
q3_monthly_observed['month'] = pd.to_datetime(q3_monthly_observed['month'])
q3_categories = [
    '1 Convicted Criminal',
    '2 Pending Criminal Charges',
    '3 Other Immigration Violator',
    'Missing / Unknown',
]
q3_grid = pd.MultiIndex.from_product(
    [months, q3_categories], names=['month', 'criminality']
).to_frame(index=False)
q3_month_totals = q3_monthly_observed[
    ['month', 'month_total_booked_requests', 'month_total_booked_identified_people']
].drop_duplicates('month')
q3_monthly = q3_grid.merge(
    q3_monthly_observed,
    on=['month', 'criminality'], how='left'
).drop(columns=['month_total_booked_requests', 'month_total_booked_identified_people'], errors='ignore').merge(
    q3_month_totals, on='month', how='left'
)
for column in ['request_count', 'identified_people', 'requests_missing_person_id', 'month_total_booked_requests', 'month_total_booked_identified_people']:
    q3_monthly[column] = q3_monthly[column].fillna(0).astype(int)
q3_monthly['request_share_pct'] = np.where(
    q3_monthly['month_total_booked_requests'].gt(0),
    (100 * q3_monthly['request_count'] / q3_monthly['month_total_booked_requests']).round(1),
    np.nan,
)
q3_monthly['counting_grain'] = 'one row per complete calendar month and criminality classification among booked requests'
q3_period = q3_monthly.groupby('criminality', as_index=False).agg(
    request_count=('request_count', 'sum'),
    identified_people=('identified_people', 'sum'),
    requests_missing_person_id=('requests_missing_person_id', 'sum'),
)
# Use a direct period query as the reconciliation denominator. The monthly
# denominator is repeated once per criminality category in the export, so taking
# max() or summing the raw rows would not be a reliable period total.
q3_booked_period = query(f"""
    SELECT COUNT(*) AS booked_request_count
    FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND detainer_lift_reason = 'Booked into Detention'
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{START_DATE:%Y-%m-%d}'
                                                     AND DATE '{END_DATE:%Y-%m-%d}'
""", con=con).iloc[0]
q3_booked_request_total = int(q3_booked_period['booked_request_count'])
q3_monthly_denominator_total = int(
    q3_month_totals['month_total_booked_requests'].sum()
)
q3_period['request_share_pct'] = np.where(
    q3_booked_request_total > 0,
    (100 * q3_period['request_count'] / q3_booked_request_total).round(1),
    np.nan,
)
q3_period['report_order'] = q3_period['criminality'].map({name: i for i, name in enumerate(q3_categories)})
q3_period = q3_period.sort_values('report_order').drop(columns='report_order').reset_index(drop=True)
if int(q3_period['request_count'].sum()) != q3_booked_request_total:
    raise RuntimeError('Question 3 criminality categories do not reconcile to the direct booked-request total.')
if q3_monthly_denominator_total != q3_booked_request_total:
    raise RuntimeError('Question 3 monthly booked-request denominators do not reconcile to the direct booked-request total.')
fmt_table(q3_period, title='Criminality Classifications Among Macomb County Jail Requests Recorded as Booked')
display(q3_monthly.head(12))

# %%
# Add the completed Question 3 narrative to the ordered report map.
q3_booked_requests = q3_booked_request_total
q3_convicted_requests = int(q3_period.loc[q3_period['criminality'].eq('1 Convicted Criminal'), 'request_count'].sum())
q3_pending_requests = int(q3_period.loc[q3_period['criminality'].eq('2 Pending Criminal Charges'), 'request_count'].sum())
q3_other_requests = int(q3_period.loc[q3_period['criminality'].eq('3 Other Immigration Violator'), 'request_count'].sum())
q3_no_conviction_requests = q3_pending_requests + q3_other_requests
q3_no_conviction_pct = 100 * q3_no_conviction_requests / q3_booked_requests
q3_convicted_pct = 100 * q3_convicted_requests / q3_booked_requests
q3_unknown_requests = int(q3_period.loc[q3_period['criminality'].eq('Missing / Unknown'), 'request_count'].sum())
q3_table = q3_period.rename(columns={
    'criminality': 'Criminality classification',
    'request_count': 'Booked requests',
    'identified_people': 'Identified people',
    'requests_missing_person_id': 'Requests missing person ID',
    'request_share_pct': 'Share of booked requests',
}).copy()
q3_table['Share of booked requests'] = q3_table['Share of booked requests'].map(lambda value: f'{value:.1f}%')
q3_headers = list(q3_table.columns)
q3_table_lines = [
    '| ' + ' | '.join(q3_headers) + ' |',
    '| ' + ' | '.join(['---'] * len(q3_headers)) + ' |',
]
for row in q3_table.itertuples(index=False, name=None):
    q3_table_lines.append('| ' + ' | '.join(str(value) for value in row) + ' |')
q3_table_markdown = '\n'.join(q3_table_lines)
q3_unknown_share_pct = 100 * q3_unknown_requests / q3_booked_requests
# %%
q3_summary = render_markdown_template('macomb-question-3-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections['question_3'] = q3_summary
markdown(q3_summary, 'macomb-question-3-summary')

# %%
# Stacked monthly bars show the composition of ICE-recorded criminality classifications.
q3_plot = q3_monthly.pivot(index='month', columns='criminality', values='request_count').reindex(
    index=months, columns=q3_categories, fill_value=0
)
q3_colors = ['#7b2cbf', '#f28e2b', '#4e79a7', '#9e9e9e']
fig, ax = plt.subplots(figsize=(11, 5.5))
q3_x = np.arange(len(q3_plot))
q3_bottom = np.zeros(len(q3_plot))
for category, color in zip(q3_categories, q3_colors):
    values = q3_plot[category].to_numpy()
    ax.bar(q3_x, values, bottom=q3_bottom, label=category, color=color, width=0.82)
    q3_bottom += values
q3_tick_positions = q3_x[::2]
ax.set_xticks(q3_tick_positions)
ax.set_title('Criminality classifications among Macomb County Jail detainers recorded as booked')
ax.set_xlabel('Detainer preparation month')
ax.set_ylabel('Detainer requests')
ax.set_xticklabels([q3_plot.index[position].strftime('%b\n%Y') for position in q3_tick_positions], rotation=0, fontsize=8)
ax.legend(title='ICE-recorded criminality', bbox_to_anchor=(1.02, 1), loc='upper left')
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
figman.render(fig, Q3_FIGURE_PATH.stem,
               alt_text="Monthly criminality classifications for requests that resulted in ICE custody")

# %% [markdown]
# ## 4. How many ICE arrests are recorded in Macomb County?

# %% [markdown] tags=["markdown-template:macomb-question-4-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE data contains **{q4_records:,} arrest records assigned to Macomb County using the recorded apprehension city**. Question 5 shows the recorded locations for these arrests. **{q4_booked_match:,} records have at least one matched Macomb County Jail detainer whose recorded lift reason is `Booked into Detention`**; the Deportation Data Project describes that disposition as indicating ICE took custody of the person subject to the detainer.


# %%
# Question 4: build the Macomb County arrest cohort and explicit local-jail evidence fields.
# The city-based cohort is the established Macomb methodology. Local-jail evidence
# uses the separately recorded landmark and apprehension-method fields.
q4_arrests = county_arrests.loc[
    pd.to_datetime(county_arrests["apprehension_date"], errors="coerce").between(
        START_DATE, END_DATE, inclusive="both"
    )
].copy()
if q4_arrests.empty:
    raise RuntimeError(f"No accepted Macomb County arrest records are available in the {REPORT_NAME} reporting window.")

q4_arrests["arrest_date"] = pd.to_datetime(q4_arrests["apprehension_date"], errors="coerce")
q4_arrests["month"] = q4_arrests["arrest_date"].dt.to_period("M").dt.to_timestamp()
q4_arrests["arrest_landmark"] = q4_arrests["event_landmark"].fillna("").astype(str).str.strip()
q4_arrests["arrest_city"] = q4_arrests["apprehension_city_common_case"].fillna(
    q4_arrests["apprehension_city_original"]
).fillna("").astype(str).str.strip()
q4_arrests["arrest_method"] = q4_arrests["apprehension_method_simple"].fillna(
    q4_arrests["apprehension_method"]
).fillna("Missing / Unspecified").astype(str).str.strip()
_landmark_upper = q4_arrests["arrest_landmark"].str.upper()
_method_upper = q4_arrests["arrest_method"].str.upper()
# A named jail/correctional/detention landmark is the strongest available
# local-jail indicator. CAP Local Incarceration is retained as method evidence.
q4_arrests["local_jail_evidence"] = np.select(
    [
        _landmark_upper.str.contains(r"JAIL|DETENTION|CORRECTIONAL", regex=True, na=False),
        _method_upper.eq("CUSTODIAL ARREST") & _method_upper.str.contains("INCARCERATION", na=False),
        _method_upper.eq("CAP LOCAL INCARCERATION"),
    ],
    ["named_local_jail_or_detention_landmark", "custodial_incarceration_method", "cap_local_incarceration_method"],
    default="no_explicit_local_jail_evidence",
)
q4_arrests["local_jail_record"] = q4_arrests["local_jail_evidence"].ne("no_explicit_local_jail_evidence")

print(f"{REPORT_NAME} Q4 accepted Macomb County arrest records: {len(q4_arrests):,}")
print(f"{REPORT_NAME} Q4 identified people: {q4_arrests.unique_identifier.nunique():,}")
print(f"Records with explicit local-jail evidence: {int(q4_arrests.local_jail_record.sum()):,}")

# %%
# Link Macomb County Jail detainer requests by person identifier and classify
# the recorded preparation date relative to each arrest date.
q4_detainers = query("""
    SELECT unique_identifier, detainer_prepare_date, detainer_type,
           detainer_lift_reason, detention_facility, detention_facility_code,
           file_original AS detainer_file_original,
           sheet_original AS detainer_sheet_original,
           row_original AS detainer_row_original
    FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND unique_identifier IS NOT NULL
""", con=con)
q4_detainers["detainer_date"] = pd.to_datetime(q4_detainers["detainer_prepare_date"], errors="coerce")
q4_detainers = q4_detainers.loc[q4_detainers["detainer_date"].notna()].copy()

# Build one compact arrest-level row. Multiple detainers for one person are
# retained as candidate counts and summarized; they are not silently exploded.
_detainers_by_person = {pid: group.sort_values(["detainer_date", "detainer_row_original"], na_position="last")
                        for pid, group in q4_detainers.groupby("unique_identifier", dropna=True)}

def _q4_detainer_link(row):
    pid = row.get("unique_identifier")
    candidates = _detainers_by_person.get(pid, pd.DataFrame()) if pd.notna(pid) and str(pid).strip() else pd.DataFrame()
    if candidates.empty:
        return pd.Series({
            "detainer_match_status": "no matching detainer",
            "detainer_date_relationship": "no matching detainer",
            "detainer_candidate_count": 0,
            "detainer_prepare_date": pd.NaT,
            "detainer_lift_reason": "",
            "detainer_booked_into_detention": False,
            "detainer_lift_reasons": "",
            "detainer_first_date": pd.NaT,
            "detainer_last_date": pd.NaT,
        })
    arrest_date = row["arrest_date"]
    dates = candidates["detainer_date"]
    relations = np.select([dates.lt(arrest_date), dates.eq(arrest_date), dates.gt(arrest_date)],
                           ["detainer before arrest", "detainer same date as arrest", "detainer after arrest"],
                           default="detainer date unavailable")
    relation = relations[0] if len(candidates) == 1 else "ambiguous"
    reasons = sorted({str(v).strip() for v in candidates["detainer_lift_reason"].dropna() if str(v).strip()})
    booked = any(v == "Booked into Detention" for v in reasons)
    first = candidates.iloc[0]
    return pd.Series({
        "detainer_match_status": "matched one detainer" if len(candidates) == 1 else "ambiguous multiple detainers",
        "detainer_date_relationship": relation,
        "detainer_candidate_count": int(len(candidates)),
        "detainer_prepare_date": first["detainer_date"],
        "detainer_lift_reason": str(first.get("detainer_lift_reason") or ""),
        "detainer_booked_into_detention": bool(booked),
        "detainer_lift_reasons": "; ".join(reasons),
        "detainer_first_date": dates.min(),
        "detainer_last_date": dates.max(),
    })

q4_arrests = pd.concat([q4_arrests, q4_arrests.apply(_q4_detainer_link, axis=1)], axis=1)
q4_arrests["detainer_booked_outcome"] = np.where(
    q4_arrests["detainer_booked_into_detention"], "Booked into Detention", "Not recorded as booked"
)
print(q4_arrests["detainer_date_relationship"].value_counts(dropna=False).to_string())

# %%
# Question 4 monthly and breakdown data sheets.
q4_monthly = (q4_arrests.groupby("month", as_index=False)
    .agg(
        arrest_records=("unique_identifier", "size"),
        identified_people=("unique_identifier", "nunique"),
        local_jail_evidence_records=("local_jail_record", "sum"),
    ))
# Distinct-person counts must be computed with the same row-level filter, not
# by summing monthly distinct values.
q4_monthly["local_jail_evidence_people"] = [
    q4_arrests.loc[q4_arrests["month"].eq(month) & q4_arrests["local_jail_record"], "unique_identifier"].nunique()
    for month in q4_monthly["month"]
]
for status, column in [
    ("matched one detainer", "detainer_matched_records"),
    ("ambiguous multiple detainers", "detainer_ambiguous_records"),
    ("no matching detainer", "detainer_no_match_records"),
]:
    q4_monthly[column] = [
        int((q4_arrests.loc[q4_arrests["month"].eq(month), "detainer_match_status"] == status).sum())
        for month in q4_monthly["month"]
    ]
for relation, column in [
    ("detainer before arrest", "detainer_before_arrest_records"),
    ("detainer same date as arrest", "detainer_same_date_records"),
    ("detainer after arrest", "detainer_after_arrest_records"),
    ("ambiguous", "detainer_ambiguous_date_records"),
    ("no matching detainer", "detainer_no_match_date_records"),
]:
    q4_monthly[column] = [
        int((q4_arrests.loc[q4_arrests["month"].eq(month), "detainer_date_relationship"] == relation).sum())
        for month in q4_monthly["month"]
    ]
q4_monthly["month"] = q4_monthly["month"].dt.strftime("%Y-%m-%d")

q4_locations = (q4_arrests.assign(location=q4_arrests["arrest_landmark"].replace("", "Missing / Unspecified"))
    .groupby(["location", "local_jail_evidence"], as_index=False)
    .agg(arrest_records=("unique_identifier", "size"), identified_people=("unique_identifier", "nunique"))
    .sort_values("arrest_records", ascending=False))
q4_methods = (q4_arrests.assign(method=q4_arrests["arrest_method"].replace("", "Missing / Unspecified"))
    .groupby(["method", "local_jail_record"], as_index=False)
    .agg(arrest_records=("unique_identifier", "size"), identified_people=("unique_identifier", "nunique"))
    .sort_values("arrest_records", ascending=False))

q4_detail_columns = [
    "unique_identifier", "arrest_date", "month", "arrest_city", "apprehension_state_filled_in",
    "arrest_landmark", "arrest_method", "apprehension_criminality", "local_jail_evidence", "local_jail_record",
    "detainer_match_status", "detainer_date_relationship", "detainer_candidate_count",
    "detainer_prepare_date", "detainer_first_date", "detainer_last_date", "detainer_lift_reason",
    "detainer_lift_reasons", "detainer_booked_into_detention", "detainer_booked_outcome",
    "file_original", "sheet_original", "row_original", "duplicate_drop_row",
]
q4_detail = q4_arrests[[c for c in q4_detail_columns if c in q4_arrests.columns]].copy()

# %%
# Record the completed Question 4 narrative.
q4_records = len(q4_arrests)
q4_people = q4_arrests["unique_identifier"].nunique()
q4_local_records = int(q4_arrests["local_jail_record"].sum())
q4_local_people = q4_arrests.loc[q4_arrests["local_jail_record"], "unique_identifier"].nunique()
q4_no_match = int(q4_arrests["detainer_match_status"].eq("no matching detainer").sum())
q4_booked_match = int(q4_arrests["detainer_booked_into_detention"].sum())
q4_2026 = q4_arrests.loc[q4_arrests["arrest_date"].dt.year.eq(2026)].copy()
q4_2026_records = len(q4_2026)
q4_2026_people = q4_2026["unique_identifier"].nunique()
q4_relation_table = (q4_arrests["detainer_date_relationship"].value_counts()
                          .rename_axis("Date relationship").rename("Arrest records").to_frame())
q4_location_preview = q4_locations.head(10).to_string(index=False)
q4_method_preview = q4_methods.to_string(index=False)
# %%
q4_summary = render_markdown_template('macomb-question-4-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections["question_4"] = q4_summary
markdown(q4_summary, 'macomb-question-4-summary')

# %%
# Question 4 visualization: monthly Macomb County arrest-record count.
# The named-facility breakdown is summarized separately in Question 5.
_q4_plot = q4_monthly.copy()
_q4_plot["month"] = pd.to_datetime(_q4_plot["month"])
fig, ax = plt.subplots(figsize=(12, 5.5))
x = np.arange(len(_q4_plot))
ax.bar(x, _q4_plot["arrest_records"], color="#315A7D", width=0.72)
ax.set_title("Macomb County ICE arrest records by month")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.set_xticks(x)
ax.set_xticklabels([month.strftime("%b\n%Y") for month in _q4_plot["month"]], rotation=0)
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
figman.render(fig, Q4_FIGURE_PATH.stem,
               alt_text="Macomb County ICE arrest records by month")

# %% [markdown] tags=["markdown-template:macomb-question-4-data-sheet-note", "data-guide:arrests", "report_internal"]
# ### Question 4 Arrests
#
# The `macomb_arrests` data sheet preserves the arrest date, normalized city, original landmark, method, person identifier, source coordinates, duplicate flag, detainer candidate count, detainer dates, and recorded lift reasons.

# %%
q4_data_sheet_note = render_markdown_template('macomb-question-4-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.




# %% [markdown]
# ## 5. Where in Macomb County is ICE arresting people?

# %% [markdown] tags=["markdown-template:macomb-question-5-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE reported **{q5_records:,} arrest records identifying {q5_people:,} distinct people**; {q5_missing_person_ids:,} record lacks a person identifier. **{q5_jail_records:,} records ({q5_jail_share:.1f}%) involving {q5_jail_people:,} identified people name Macomb County Jail** as the location of arrest.
#
# The chart shows the recorded apprehension city, listing Macomb County Jail separately. One record names [Macomb Correctional Facility](https://www.michigan.gov/corrections/prisons/macomb-correctional-facility), a state prison in New Haven.


# %%
# Question 5: classify the Macomb County arrest cohort by named facility.
q5_source = q4_arrests.copy()
_landmark = q5_source["arrest_landmark"].fillna("").astype(str).str.upper()
_method = q5_source["arrest_method"].fillna("").astype(str).str.upper()
_named_facility_reference = _landmark.str.contains(r"JAIL|DETENTION|CORRECTIONAL", regex=True, na=False)

q5_source["q5_jail_group"] = np.select(
    [
        _landmark.str.contains(MACOMB_JAIL_LANDMARK, na=False),
        _landmark.str.contains(MACOMB_CORRECTIONAL_LANDMARK, na=False),
    ],
    [
        "Macomb County Jail",
        "Macomb Correctional Facility",
    ],
    default="Neither named facility",
)

# %%
q5_group_order = [
    "Macomb County Jail",
    "Macomb Correctional Facility",
    "Neither named facility",
]
q5_rows = []
for month in months:
    month_rows = q5_source.loc[q5_source["month"].eq(month)]
    for group in q5_group_order:
        group_rows = month_rows.loc[month_rows["q5_jail_group"].eq(group)]
        q5_rows.append({
            "month": month,
            "q5_jail_group": group,
            "arrest_records": int(len(group_rows)),
            "identified_people": int(group_rows["unique_identifier"].nunique()),
        })
q5_long = pd.DataFrame(q5_rows)
q5_monthly = q5_long.pivot(index="month", columns="q5_jail_group", values=["arrest_records", "identified_people"]).fillna(0)
q5_monthly.columns = [f"{metric}_{group.lower().replace(' ', '_').replace('-', '_')}" for metric, group in q5_monthly.columns]
q5_monthly = q5_monthly.reset_index()
q5_monthly["total_arrest_records"] = q5_monthly[[f"arrest_records_{g.lower().replace(' ', '_').replace('-', '_')}" for g in q5_group_order]].sum(axis=1).astype(int)
q5_monthly["total_identified_people"] = [
    int(q5_source.loc[q5_source["month"].eq(month), "unique_identifier"].nunique())
    for month in q5_monthly["month"]
]
q5_monthly["macomb_county_jail_share_pct"] = (
    100 * q5_monthly["arrest_records_macomb_county_jail"]
    / q5_monthly["total_arrest_records"].replace(0, np.nan)
).round(1)

# Each monthly category must reconcile to the full Macomb County cohort.
_category_cols = [f"arrest_records_{g.lower().replace(' ', '_').replace('-', '_')}" for g in q5_group_order]
if not (q5_monthly["total_arrest_records"] == q5_monthly[_category_cols].sum(axis=1)).all():
    raise RuntimeError("Question 5 facility categories do not reconcile to the monthly arrest cohort.")
# %%
# Record the completed Question 5 narrative.
q5_records = int(q5_monthly["total_arrest_records"].sum())
q5_people = q5_source["unique_identifier"].nunique()
q5_jail_records = int(q5_source["q5_jail_group"].eq("Macomb County Jail").sum())
q5_jail_people = q5_source.loc[q5_source["q5_jail_group"].eq("Macomb County Jail"), "unique_identifier"].nunique()
q5_correctional_facility_records = int(q5_source["q5_jail_group"].eq("Macomb Correctional Facility").sum())
q5_neither_records = int(q5_source["q5_jail_group"].eq("Neither named facility").sum())
_q5_neither = q5_source["q5_jail_group"].eq("Neither named facility")
q5_different_facility_records = int((_q5_neither & _named_facility_reference).sum())
q5_custodial_records = int(
    (_q5_neither & ~_named_facility_reference & _method.eq("CUSTODIAL ARREST")).sum()
)
q5_no_reference_records = int(
    (_q5_neither & ~_named_facility_reference & ~_method.eq("CUSTODIAL ARREST")).sum()
)
q5_different_facility_sentence = (
    f"{q5_different_facility_records:,} records name a different local facility."
    if q5_different_facility_records
    else ""
)
q5_missing_person_ids = int(q5_source["unique_identifier"].isna().sum())
q5_jail_share = 100 * q5_jail_records / q5_records if q5_records else float("nan")
# %%
q5_summary = render_markdown_template('macomb-question-5-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections["question_5"] = q5_summary
markdown(q5_summary, 'macomb-question-5-summary')

# %%
# Question 5 visualization: arrest records by recorded location.
q5_source["report_location"] = q5_source["arrest_city"].fillna("").astype(str).str.strip()
_city_aliases = {"MT CLEMENS": "Mount Clemens", "MT. CLEMENS": "Mount Clemens", "CLINTON TWP": "Clinton Township", "CLINTON TWP.": "Clinton Township"}
_city_upper = q5_source["report_location"].str.upper()
q5_source["report_location"] = _city_upper.map(_city_aliases).fillna(q5_source["report_location"])
_landmark_upper = q5_source["arrest_landmark"].fillna("").astype(str).str.upper()
q5_source.loc[_landmark_upper.str.contains("MACOMB COUNTY JAIL", na=False), "report_location"] = "Macomb County Jail"
q5_source.loc[_landmark_upper.str.contains("MACOMB CORRECTIONAL FACILITY", na=False), "report_location"] = "Macomb Correctional Facility"
_other_location = (
    q5_source["report_location"].eq("")
    | _landmark_upper.str.contains(r"\bDETROIT\b", na=False)
)
q5_source.loc[_other_location, "report_location"] = "Missing/Unspecified/Other"
q5_location_summary = (
    q5_source.groupby("report_location", as_index=False)
    .agg(arrest_records=("report_location", "size"))
    .sort_values(["arrest_records", "report_location"], ascending=[True, True])
)
if int(q5_location_summary["arrest_records"].sum()) != len(q5_source):
    raise RuntimeError("Question 5 locations do not reconcile to the arrest records.")
fig, ax = plt.subplots(figsize=(10, 6.5))
_location_colors = [
    "#D89B4A" if location == "Macomb County Jail" else "#8B5E83" if location == "Macomb Correctional Facility" else "#B8C4CE"
    for location in q5_location_summary["report_location"]
]
ax.barh(q5_location_summary["report_location"], q5_location_summary["arrest_records"], color=_location_colors)
ax.set_title("ICE arrest records by recorded location in Macomb County")
ax.set_xlabel("Arrest records")
ax.set_ylabel("")
ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.grid(True, axis="x", alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
figman.render(fig, Q5_FIGURE_PATH.stem,
               alt_text="ICE arrest records by recorded location in Macomb County")

# %% [markdown] tags=["markdown-template:macomb-question-5-data-sheet-note", "data-guide:locations", "report_internal"]
# ### Question 5 Arrest locations
#
# The data sheet `macomb_arrests` contains the arrest date, city, underlying landmark, method, person identifier, and source fields.

# %%
q5_data_sheet_note = render_markdown_template('macomb-question-5-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.

# %%
# Review each recorded landmark and its mapping to the Section 5 chart.
q5_landmark_review = q5_source.assign(
    arrest_landmark=(q5_source["arrest_landmark"].fillna("").astype(str).str.strip().replace("", "Missing/Unspecified/Other")),
    arrest_method_review=(q5_source["arrest_method"].fillna("").astype(str).str.strip().replace("", "Missing/Unspecified/Other")),
).groupby("arrest_landmark", as_index=False).agg(
    arrest_records=("arrest_landmark", "size"),
    chart_locations=("report_location", lambda values: ", ".join(sorted(values.unique()))),
    facility_classification=("q5_jail_group", "first"),
    apprehension_methods=("arrest_method_review", lambda values: "; ".join(f"{method}: {count:,}" for method, count in values.value_counts().items())),
).sort_values(["arrest_records", "arrest_landmark"], ascending=[False, True]).reset_index(drop=True)
display(q5_landmark_review)



# %% [markdown]
# ## 6. What happens to people detained by ICE in Macomb County?

# %% [markdown] tags=["markdown-template:macomb-question-6-summary"]
# **{q6_people:,} individuals** enter the ICE deportation pipeline in this analysis, with {q6_jail_starts:,} of their journeys beginning in Macomb County Jail, and {q6_journeys_with_first_detention_stint:,} resulting in ICE detention.
#
# For most people in this group, the detention journey ended in removal: **ICE recorded removals in {q6_removed:,} of the {q6_journey_records:,} journeys ({q6_removed_pct:.1f}%)**. Another {q6_bonded:,} ended with release on bond. Other endings included voluntary departure, court orders, and transfers to another agency. For {q6_exit_unknown:,} journeys, the available records do not show how detention ended.
#
# {q6_outcome_table_markdown}
#
# The analysis period ends on {END_DATE:%B %-d, %Y}. The linked detention records contain events through **{q6_latest_detention_event:%B %-d, %Y}**, the latest event date observed in these records.
#
# The diagram shows the facilities people passed through. **{q6_north_lake_first:,} journeys have North Lake Correctional Facility as their first linked detention stint.** It displays up to three detention stints; {q6_truncated_paths:,} journeys continue into “Later stints (not shown).” Their paths are truncated in the diagram, but their final recorded outcomes are included in the totals above.

# %%
# Question 6: build one journey per accepted Macomb County arrest.
# Multiple arrests for the same person remain multiple journeys.
q6_arrests = q4_arrests.copy().reset_index(drop=True)
# Reuse the exact stable journey IDs created by get_arrest_journeys.
_q6_journey_id_by_source = (
    county_journeys[["journey_id", "person_id", "file_original_arrest", "sheet_original_arrest", "row_original_arrest"]]
    .drop_duplicates()
    .set_index(["person_id", "file_original_arrest", "sheet_original_arrest", "row_original_arrest"])["journey_id"]
    .to_dict()
)
q6_arrests["journey_id"] = [
    _q6_journey_id_by_source.get((r.unique_identifier, r.file_original, r.sheet_original, r.row_original))
    for r in q6_arrests.itertuples(index=False)
]
q6_arrests = q6_arrests.loc[q6_arrests["journey_id"].notna()].copy()
if q6_arrests.empty:
    raise RuntimeError(f"No {REPORT_NAME} Question 6 arrests matched the established Macomb journey IDs.")
_landmark = q6_arrests["arrest_landmark"].fillna("").astype(str).str.upper()
_city = q6_arrests["arrest_city"].fillna("").astype(str).str.strip()
_city = _city.str.upper().map(_city_aliases).fillna(_city)
q6_arrests["start_location"] = np.select(
    [_landmark.str.contains("MACOMB COUNTY JAIL", na=False), _city.ne("")],
    ["Macomb County Jail", _city],
    default="Unknown",
)
# Keep the raw mutually exclusive location in the data sheet, but group the
# long tail of city labels in the figure so the entry column remains readable.
_special_start_locations = {"Macomb County Jail", "Unknown"}
_city_start_counts = q6_arrests.loc[
    ~q6_arrests["start_location"].isin(_special_start_locations), "start_location"
].value_counts()
_q6_top_start_cities = set(_city_start_counts.head(8).index)
q6_arrests["start_location_display"] = q6_arrests["start_location"].where(
    q6_arrests["start_location"].isin(_special_start_locations)
    | q6_arrests["start_location"].isin(_q6_top_start_cities),
    "Other",
)

# The canonical linked-stint table is the only journey source for both the
# data sheets and the figure. Preserve ungrouped facility identities here.
_q6_ids = set(q6_arrests['journey_id'])
q6_canonical_journeys = county_journeys.loc[
    county_journeys['journey_id'].isin(_q6_ids)
].copy()
if q6_canonical_journeys.loc[q6_canonical_journeys.stop_order.eq(0), 'journey_id'].nunique() != len(q6_arrests):
    raise RuntimeError('Canonical journey cohort does not reconcile to the accepted journey arrests.')
q6_journeys = q6_arrests.copy()
print(f'Question 6 canonical arrest journeys: {len(q6_journeys):,}')

# %%
# Question 6 Sankey: use the canonical linked-stint journey structure.

# Restrict the established long-form journey table to the Macomb County arrest cohort.
# This retains every linked detention stint and the shared endpoint logic.
_q6_ids = set(q6_arrests["journey_id"].dropna())
q6_chart_journeys = q6_canonical_journeys.copy()
if q6_chart_journeys.empty:
    raise RuntimeError(f"No established Macomb journeys matched the {REPORT_NAME} Question 6 arrest cohort.")

# Replace the apprehension labels and explicitly group the long tail before
# summarizing. Keep Macomb County Jail visible independently of the city cutoff.
_q6_start_by_journey = q6_arrests.set_index("journey_id")["start_location_display"].to_dict()
_q6_apprehensions = q6_chart_journeys["event_type"].eq("apprehension")
q6_chart_journeys.loc[_q6_apprehensions, "location"] = q6_chart_journeys.loc[_q6_apprehensions, "journey_id"].map(_q6_start_by_journey)
q6_chart_journeys.loc[_q6_apprehensions, "facility_code"] = None

_q6_special_entries = {"Macomb County Jail", "Unknown"}
_q6_top_cities = set(q6_arrests.loc[~q6_arrests["start_location"].isin(_q6_special_entries), "start_location"].value_counts().head(8).index)
for idx in q6_chart_journeys.index[_q6_apprehensions]:
    value = q6_chart_journeys.at[idx, "location"]
    if value in _q6_special_entries:
        label = value if value == "Unknown" else f"{value} (MI)"
    elif value in _q6_top_cities:
        label = f"{value} (MI)"
    else:
        label = "Other (MI)"
    q6_chart_journeys.at[idx, "location"] = label

_q6_detentions = q6_chart_journeys["event_type"].eq("detention")
_q6_detention_rows = q6_chart_journeys.loc[_q6_detentions].copy()
def _q6_state_label(value):
    value = str(value).strip().upper() if pd.notna(value) else ""
    return "MI" if value in {"MI", "MICHIGAN"} else "Out-of-State" if value else "Unknown"
_q6_detention_rows["_state_label"] = _q6_detention_rows["state"].map(_q6_state_label)
_q6_detention_rows["_facility_key"] = list(zip(_q6_detention_rows["stop_order"], _q6_detention_rows["location"], _q6_detention_rows["facility_code"].fillna("")))
_q6_top_facilities: set[JourneyFacilityKey] = set()
for _stage, _stage_rows in _q6_detention_rows.groupby("stop_order"):
    _counts = _stage_rows.groupby(["location", "facility_code"], dropna=False).size().sort_values(ascending=False).head(5)
    _q6_top_facilities.update(
        JourneyFacilityKey(_stage, location, code if pd.notna(code) else "")
        for (location, code), _ in _counts.items()
    )
for idx, row in _q6_detention_rows.iterrows():
    key = JourneyFacilityKey(
        row.stop_order, row.location, row.facility_code if pd.notna(row.facility_code) else ""
    )
    state_label = row["_state_label"]
    if key in _q6_top_facilities:
        q6_chart_journeys.at[idx, "location"] = f"{row.location} ({state_label})"
    else:
        q6_chart_journeys.at[idx, "location"] = f"Other ({state_label})"
        q6_chart_journeys.at[idx, "facility_code"] = None

# The labels above already perform the desired grouping; a high helper cutoff
# prevents it from replacing those explicit Other (MI)/(Out-of-State) labels.
q6_flows = summarize_journey_flows(q6_chart_journeys, max_stops=3, top_n=100)

from deportation.cafe_tables import canonical_journey_labels
q6_stage_labels = canonical_journey_labels(q6_chart_journeys, q6_flows)


# %%
# Add the completed Question 6 journey narrative.
q6_people = q6_journeys["unique_identifier"].dropna().nunique()
q6_journeys_with_first_detention_stint = q6_chart_journeys.loc[
    q6_chart_journeys["event_type"].eq("detention") & q6_chart_journeys["stop_order"].eq(1), "journey_id"
].nunique()
q6_jail_starts = q6_journeys["start_location"].eq("Macomb County Jail").sum()
q6_journey_records = len(q6_journeys)
q6_excluded_arrests = len(q4_arrests) - q6_journey_records
if q6_excluded_arrests != int(q4_arrests["unique_identifier"].isna().sum()):
    raise RuntimeError("Excluded journey arrests are not explained by missing person identifiers.")
# Summarize complete journeys, including outcomes beyond the displayed stints.
q6_outcome_counts = q6_stage_labels['journey_outcome'].value_counts()
if int(q6_outcome_counts.sum()) != q6_journey_records:
    raise RuntimeError('Journey outcomes do not reconcile to the journey cohort.')
q6_removed = int(q6_outcome_counts.get('Recorded exit: Removed', 0))
q6_removed_pct = 100 * q6_removed / q6_journey_records
q6_bonded = int(q6_outcome_counts.get('Recorded exit: Bonded Out - IJ', 0))
q6_exit_unknown = int(q6_outcome_counts.get('End of available records (exit unknown)', 0))
q6_outcome_table_lines = ['| Recorded outcome | Journeys |', '| --- | ---: |']
for outcome, count in q6_outcome_counts.items():
    outcome_label = str(outcome).removeprefix('Recorded exit: ')
    outcome_label = {
        'Bonded Out - IJ': 'Released on bond — immigration judge',
        'Relief Granted by IJ': 'Relief granted by immigration judge',
        'U.S. Marshals or other agency (explain in Detention Comments)': 'U.S. Marshals or other agency',
    }.get(outcome_label, outcome_label)
    q6_outcome_table_lines.append(f'| {outcome_label} | {count:,} |')
q6_outcome_table_lines.append(f'| **Total** | **{q6_journey_records:,}** |')
q6_outcome_table_markdown = '\n'.join(q6_outcome_table_lines)
q6_truncated_paths = int(q6_stage_labels['remaining_location'].eq('Later stints (not shown)').sum())
q6_north_lake_first = q6_canonical_journeys.loc[
    q6_canonical_journeys['event_type'].eq('detention')
    & q6_canonical_journeys['stop_order'].eq(1)
    & q6_canonical_journeys['location'].eq('NORTH LAKE CORRECTIONAL FACILITY'),
    'journey_id',
].nunique()
q6_event_dates = pd.concat([
    pd.to_datetime(q6_canonical_journeys.loc[q6_canonical_journeys['event_type'].eq('detention'), column], utc=True)
    for column in ['entered_at', 'left_at', 'stay_book_out_date_time']
])
q6_latest_detention_event = q6_event_dates.max().tz_convert('America/Detroit')
# %%
q6_summary = render_markdown_template('macomb-question-6-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections["question_6"] = q6_summary
markdown(q6_summary, 'macomb-question-6-summary')

# %%
total = q6_chart_journeys.loc[q6_chart_journeys.stop_order.eq(0), "journey_id"].nunique()
q6_fig = create_journey_sankey(
    q6_flows, total,
    title="Macomb County arrest-to-ICE-detention journeys",
    footnote="Width = arrest journeys. Starts use the recorded arrest landmark or city; less-common cities are grouped as Other. Gray nodes are recorded outcomes.",
    first_stage_label="Entry location",
)
if q6_fig is None:
    raise RuntimeError("No flows were available to draw the Macomb journey Sankey.")
figman.render(q6_fig, Q6_JOURNEY_FIGURE_PATH.stem,
               alt_text="Macomb County arrest-to-ICE-detention journeys")

# %% [markdown] tags=["markdown-template:macomb-question-6-data-sheet-note", "data-guide:journeys", "report_internal"]
# ### Question 6 Detention journeys and outcomes
#
# The arrest data sheet `macomb_arrests` contains one row per arrest record and includes journey information where a journey could be constructed: the starting location, detainer relationship, intermediate locations, and final outcome. The data sheet `macomb_detention_stints` contains the linked facility stints and transfers.

# %%
q6_data_sheet_note = render_markdown_template('macomb-question-6-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.

# %%
# Four self-contained event tables support the complete Macomb County report.
from deportation.cafe_tables import (
    build_detainer_requests, build_arrests, build_stints, build_matches,
)
# Keep all available dates for candidate matching; restrict requests only when
# building the reporting-window request sheet. Missing person IDs remain there.
handoff_detainers = query("""
    SELECT * FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
""", con=con)
# Shared field contracts document the common source data and export structure.
from deportation.locality_tables import build_locality_table_specs

handoff_tables = {}
handoff_table_specs = build_locality_table_specs(
    table_prefix=TABLE_PREFIX,
    locality_name='Macomb',
    county_name='Macomb County',
    jail_name='Macomb County Jail',
)

(handoff_tables[DETAINER_REQUESTS_TABLE], handoff_table_specs[DETAINER_REQUESTS_TABLE]) = build_detainer_requests(
    handoff_detainers, START_DATE, END_DATE, table=handoff_table_specs[DETAINER_REQUESTS_TABLE], return_table=True,
)
(handoff_tables[ARRESTS_TABLE], handoff_table_specs[ARRESTS_TABLE]) = build_arrests(
    q5_source, q6_arrests, q6_stage_labels, q6_canonical_journeys, table=handoff_table_specs[ARRESTS_TABLE], return_table=True,
)
(handoff_tables[DETENTION_STINTS_TABLE], handoff_table_specs[DETENTION_STINTS_TABLE]) = build_stints(
    q6_canonical_journeys, handoff_tables[ARRESTS_TABLE], table=handoff_table_specs[DETENTION_STINTS_TABLE], return_table=True,
)
(handoff_tables[ARREST_DETAINER_MATCHES_TABLE], handoff_table_specs[ARREST_DETAINER_MATCHES_TABLE]) = build_matches(
    handoff_tables[ARRESTS_TABLE], handoff_detainers,
    facility_label='Macomb County Jail',
    table=handoff_table_specs[ARREST_DETAINER_MATCHES_TABLE], return_table=True,
)

# Reconcile the exported event rows to every primary report aggregation.
_handoff_requests = handoff_tables[DETAINER_REQUESTS_TABLE]
_handoff_arrests = handoff_tables[ARRESTS_TABLE]
assert len(_handoff_requests) == q1_requests
assert len(_handoff_arrests) == len(q4_arrests)
assert _handoff_arrests.journey_status.eq('Included').sum() == len(q6_journeys)
_handoff_monthly = _handoff_requests.groupby('detainer_prepare_month').size()
assert _handoff_monthly.reindex(q1_monthly.month.dt.strftime('%Y-%m'), fill_value=0).tolist() == q1_monthly.request_count.tolist()
_handoff_groups = _handoff_requests.groupby('disposition_group').size()
assert _handoff_groups.reindex(q2_report_groups.report_group, fill_value=0).tolist() == q2_report_groups.request_count.tolist()
_handoff_criminality = _handoff_requests.loc[_handoff_requests.detainer_lift_reason.eq('Booked into Detention')].groupby(['detainer_prepare_month', 'criminality_group']).size()
_q3_index = pd.MultiIndex.from_arrays([q3_monthly.month.dt.strftime('%Y-%m'), q3_monthly.criminality])
assert _handoff_criminality.reindex(_q3_index, fill_value=0).tolist() == q3_monthly.request_count.tolist()
_handoff_arrest_monthly = _handoff_arrests.groupby('apprehension_month').size()
assert _handoff_arrest_monthly.reindex(pd.to_datetime(q4_monthly.month).dt.strftime('%Y-%m'), fill_value=0).tolist() == q4_monthly.arrest_records.tolist()
_handoff_settings = _handoff_arrests.groupby(['apprehension_month', 'arrest_setting']).size()
_q5_index = pd.MultiIndex.from_arrays([q5_long.month.dt.strftime('%Y-%m'), q5_long.q5_jail_group])
assert _handoff_settings.reindex(_q5_index, fill_value=0).tolist() == q5_long.arrest_records.tolist()

# Preview each data sheet before exporting. The full event rows are retained.
for _sheet_name, _sheet in handoff_tables.items():
    print(f'{_sheet_name}: {len(_sheet):,} rows; {len(_sheet.columns)} columns')
    display(_sheet.head(10))


# %% tags=["macomb_table_example"]
# Small example of the metadata-aware Table interface.
# The production builders will register each field beside its calculation.
from deportation.table_metadata import Column, Table

_example_table = Table(
    "macomb_table_example",
    "Small demonstration of an analyst-facing table contract.",
)
_example_table.add_column(Column(
    "include_in_analysis",
    "Whether this row is eligible for analysis.",
    "Copied from the analysis inclusion rule.",
)).add_column(Column(
    "request_id",
    "Stable identifier for one detainer request.",
    "Generated from the source request coordinates.",
))

_example_frame = handoff_tables[DETAINER_REQUESTS_TABLE][[
    "include_in_analysis", "request_id"
]].head(2)
_example_tsv = _example_table.to_csv(_example_frame, sep="\t", index=False)
print(_example_table.docs_to_output())
print(_example_tsv.splitlines()[0])


# %%


# %% [markdown] tags=["report_internal"]
# **Generate report and handoff files**
#
# Assemble the report after all six questions have run.

# %% [markdown] tags=["markdown-template:macomb-faq", "report_internal"]
# # Frequently asked questions
#
# **What period does the report cover?** The report covers {REPORTING_PERIOD}. The end date is the last day of the latest complete month with Macomb County Jail detainer data; requests are selected by detainer preparation date and arrests by arrest date within that same period. Linked detention records are followed beyond the arrest cutoff and contain events through {q6_latest_detention_event:%B %-d, %Y}.
#
# **How did we identify Macomb County Jail detainer requests?** The analysis selects requests sent to Macomb County Jail in Mt. Clemens. It excludes requests sent to Macomb Correctional Facility, a state prison in New Haven. The [Macomb County Sheriff's Office contact page](https://www.macombgov.org/node/60/location/macomb-county-sheriffs-office) and [2025 annual report](https://www.macombgov.org/sites/default/files/files/2026-05/MCSOAnnualReport2025.pdf) identify the county jail at the Mt. Clemens address.
#
# **How were Macomb County arrest incidents assigned to the county?** Arrests are assigned using the apprehension city, the Missouri Census Data Center's 2020 U.S. place-to-county crosswalk (available through its [geographic reference page](https://mcdc.missouri.edu/geography/reference/)), and project-maintained Michigan aliases. A record whose normalized city maps to multiple counties is included in every matching county cohort. Those county totals can overlap and should not be summed as unique arrests; the city name alone does not establish which county an individual arrest occurred in.
#
# **Why are the county arrest and named-facility counts different?** The county arrest cohort is assigned using the recorded apprehension city and geographic references. The named-facility count is separate and requires the recorded arrest landmark to name Macomb County Jail or Macomb Correctional Facility. The latter is a Michigan state prison. Records naming neither facility can still be part of the Macomb County city-based arrest cohort.
#
# **What do detainer dispositions establish?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes `Detainer Lift Reason` as the “reason detainer lifted.” The field records ICE's disposition; DDP cautions that it does not by itself establish local agency policy or action.
#
# - **`Booked into Detention`** — {q2_booked_count:,} requests. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say this indicates ICE took custody of the person subject to the detainer.
# - **`Detainer Declined by LEA`** — {q2_declined_count:,} requests. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say this indicates the local agency did not comply with the detainer.
# - **`Missing / Unspecified`** — {q2_missing_count:,} requests have a blank reason. The [DDP FAQ](https://deportationdata.org/docs/ice.html) notes that a blank may mean the person remains in criminal custody, the detainer was not honored, or ICE has not yet updated the record.
# - **`Other`** — {q2_other_count:,} requests with these exact source labels:
# {q2_other_reason_bullets}
#   - The DDP codebook gives “ICE decided not to pursue the case” as an example of another reason a detainer may be lifted. It does not define each `Other` source label separately.
#
# Candidate arrest-detainer overlaps use recorded person identifiers and dates; they show association and timing, not that a detainer caused an arrest or that a county action enabled it.
#
# {NO_DECLINES_FAQ}
#
# {BOOKED_IS_NOT_DEPORTED_FAQ}
#
# **How are requests, people, and duplicates counted?** There are **{q1_requests_missing_person_id:,} retained requests without a person identifier** in the reporting period. Request totals count retained request records; person totals count distinct recorded person identifiers, and one person may have multiple requests or appear in multiple months. Source rows flagged as duplicates are excluded; a disposition literally labeled `Duplicate` is an ICE-recorded outcome and is separate from the source duplicate flag.
#
# **What does the criminality classification show?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes the three recorded source categories:
#
# - **`1 Convicted Criminal`** — “at least one criminal conviction.”
# - **`2 Pending Criminal Charges`** — no conviction and “at least one criminal charge.”
# - **`3 Other Immigration Violator`** — “no charges or convictions.”
# - **`Missing / Unknown`** — this report's group for blank values or values outside the three recognized source labels.
#
# These are ICE-recorded classifications at detainer preparation, not independent findings by this report. Counts describe recorded classifications among requests with a recorded `Booked into Detention` outcome; they do not establish why ICE took custody or whether a charge led to detention.
#
# **What does “Missing/Unspecified/Other” mean in the arrest-location chart?** It includes records with a blank city label or an arrest landmark mentioning Detroit, even though the recorded apprehension city placed them in the Macomb County cohort. Less-common county cities are shown separately rather than grouped into this category.
#
# **How were facility locations identified in the arrest-location chart?** Records are labeled Macomb County Jail or Macomb Correctional Facility when the recorded arrest landmark names that facility. Other records are distributed among their recorded cities and the “Missing/Unspecified/Other” category described above. Macomb Correctional Facility is a state prison, not a jail.
#
# **How were arrest-to-detention journeys identified, and what do they show?** Starting locations use Macomb County Jail when the arrest landmark names the jail, otherwise the recorded city, or Unknown when neither is available. A matched detainer does not determine the starting location. City-only starts do not identify a specific facility. Arrests are linked to stays within the source matching window described in the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays). A stay is a continuous detention episode that may contain multiple facility stints; a journey follows one accepted county arrest into its linked stay and stints. Journey IDs require a person identifier and source-row coordinates, so arrests missing those fields are excluded from journey construction. Of the {q4_records:,} arrest records, {q6_excluded_arrests:,} could not be included because the person identifier was missing; excluded records remain included in the arrest totals. A journey may end at apprehension when no stay is linked, and some stays have no successfully matched arrest. Booking can precede the recorded apprehension. Ties or missing event times make event order uncertain; the journey records retain quality flags and the chart uses the constructed event order; source-flagged duplicates are excluded but repeated visits to a facility remain. Later facilities may be outside Macomb County. Journey outcomes use a hierarchy of recorded departure, open detention record, recorded release or transfer, and `Unknown` when the fields do not support a clearer label. The charts show recorded administrative sequences, not proof that a detainer or local agency caused an arrest, detention, transfer, release, or departure.

# %%
INPUT_SOURCES = inputs.sources_markdown()  # where each input this report read came from, for the guide below
GUIDE_REPRODUCE_REF = "reproduce-v2"  # the tag of this repository that holds the hosted script
GUIDE_REPRODUCE_SECTION = reproduce_section(REPRODUCE_PUBLICATION, GUIDE_REPRODUCE_REF)  # "" unless the run was given a publication

# %% [markdown] tags=["markdown-template:macomb-guide-methods", "data-guide:methods", "report_internal"]
# ## Methods and source records
#
# ### Where the input data came from
#
# The report read only the files listed below. The run's `manifest.json` records each file's SHA-256 and where it came from.
#
# {INPUT_SOURCES}
#
# **What period does the report cover?** The report covers {REPORTING_PERIOD}. The end date is the last day of the latest complete month with Macomb County Jail detainer data; requests are selected by detainer preparation date and arrests by arrest date within that same period. Linked detention records are followed beyond the arrest cutoff and contain events through {q6_latest_detention_event:%B %-d, %Y}.
#
# **How did we identify Macomb County Jail detainer requests?** The analysis selects detainer records with facility code `MACCOMI`, whose label is `MACOMB CO.MT.CLEMENS,MI.` and city is `MT. CLEMENS`. It excludes `MIMACOM`, separately labeled `MACOMB CORRECTIONAL FACILITY` in New Haven. The [Macomb County Sheriff's Office contact page](https://www.macombgov.org/node/60/location/macomb-county-sheriffs-office) and [2025 annual report](https://www.macombgov.org/sites/default/files/files/2026-05/MCSOAnnualReport2025.pdf) identify the county jail at the Mt. Clemens address.
#
# **How were Macomb County arrest incidents assigned to the county?** Arrests are assigned using the apprehension city, the Missouri Census Data Center's 2020 U.S. place-to-county crosswalk (available through its [geographic reference page](https://mcdc.missouri.edu/geography/reference/)), and project-maintained Michigan aliases. A record whose normalized city maps to multiple counties is included in every matching county cohort. Those county totals can overlap and should not be summed as unique arrests; the city name alone does not establish which county an individual arrest occurred in. The Michigan alias reference used for this report is included as `mi_place_aliases.csv` in the Macomb report export; the full crosswalk is listed under where the input data came from, above. Review `apprehension_city_common_case`, `county_status`, `candidate_counties`, `match_type`, `duplicate_drop_row`, and source coordinates in `macomb_arrests`. The [U.S. Census Bureau lists Macomb County's FIPS code as 26099](https://www.census.gov/quickfacts/fact/table/macombcountymichigan/TAW120222).
#
# **Why are the county arrest and named-facility counts different?** The county arrest cohort is assigned using the recorded apprehension city and geographic references. The named-facility count is separate and requires the recorded arrest landmark to name Macomb County Jail or Macomb Correctional Facility. The latter is a Michigan state prison. Records naming neither facility can still be part of the Macomb County city-based arrest cohort.
#
# **What do detainer dispositions establish?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes `Detainer Lift Reason` as the “reason detainer lifted.” The field records ICE's disposition; DDP cautions that it does not by itself establish local agency policy or action.
#
# - **`Booked into Detention`** — {q2_booked_count:,} requests. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say this indicates ICE took custody of the person subject to the detainer.
# - **`Detainer Declined by LEA`** — {q2_declined_count:,} requests. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say this indicates the local agency did not comply with the detainer.
# - **`Missing / Unspecified`** — {q2_missing_count:,} requests have a blank reason. The [DDP FAQ](https://deportationdata.org/docs/ice.html) notes that a blank may mean the person remains in criminal custody, the detainer was not honored, or ICE has not yet updated the record.
# - **`Other`** — {q2_other_count:,} requests with these exact source labels:
# {q2_other_reason_bullets}
#   - The DDP codebook gives “ICE decided not to pursue the case” as an example of another reason a detainer may be lifted. It does not define each `Other` source label separately.
#
# Candidate arrest-detainer overlaps use recorded person identifiers and dates; they show association and timing, not that a detainer caused an arrest or that a county action enabled it. The exact disposition remains in `detainer_lift_reason` in `macomb_detainer_requests` and `macomb_arrest_detainer_matches`.
#
# **How are requests, people, and duplicates counted?** There are **{q1_requests_missing_person_id:,} retained requests without a person identifier** in the reporting period. Request totals count retained request records; person totals count distinct nonblank `unique_identifier` values, and one person may have multiple requests or appear in multiple months. Source rows marked by `duplicate_drop_row` are excluded; a disposition literally labeled `Duplicate` is an ICE-recorded outcome and is separate from the source duplicate flag.
#
# **What does the criminality classification show?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes the three source categories recorded in `detainer_prepared_criminality`:
#
# - **`1 Convicted Criminal`** — “at least one criminal conviction.”
# - **`2 Pending Criminal Charges`** — no conviction and “at least one criminal charge.”
# - **`3 Other Immigration Violator`** — “no charges or convictions.”
# - **`Missing / Unknown`** — this report's group for blank values or values outside the three recognized source labels.
#
# These are ICE-recorded classifications at detainer preparation, not independent findings by this report. Counts describe recorded classifications among requests with a recorded `Booked into Detention` outcome; they do not establish why ICE took custody or whether a charge led to detention. Review `detainer_prepared_criminality` and `criminality_group` in `macomb_detainer_requests`.
#
# **What does “Missing/Unspecified/Other” mean in the arrest-location chart?** It includes records with a blank city label or an arrest landmark mentioning Detroit, even though the recorded apprehension city placed them in the Macomb County cohort. Less-common county cities are shown separately rather than grouped into this category.
#
# **How were facility locations identified in the arrest-location chart?** The analysis labels a record Macomb County Jail when `event_landmark` contains `MACOMB COUNTY JAIL`, and Macomb Correctional Facility when it contains `MACOMB CORRECTIONAL FACILITY`. In the data sheet, records naming neither facility have the `arrest_setting` classification `Neither named facility`. The chart distributes those records among their recorded cities and the “Missing/Unspecified/Other” category described above. Macomb Correctional Facility is a state prison, not a jail. Review `event_landmark` and `arrest_setting` in `macomb_arrests`.
#
# **How were arrest-to-detention journeys identified, and what do they show?** Starting locations use Macomb County Jail when the arrest landmark names the jail, otherwise the recorded city, or Unknown when neither is available. A matched detainer does not determine the starting location. City-only starts do not identify a specific facility. Arrests are linked to stays within the source matching window described in the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays). A stay is a continuous detention episode that may contain multiple facility stints; a journey follows one accepted county arrest into its linked stay and stints. Journey IDs require a person identifier and source-row coordinates, so arrests missing those fields are excluded from journey construction. Of the {q4_records:,} arrest records, {q6_excluded_arrests:,} could not be included because the person identifier was missing; excluded records remain included in the arrest totals. A journey may end at apprehension when no stay is linked, and some stays have no successfully matched arrest. Booking can precede the recorded apprehension. Ties or missing event times make event order uncertain; the journey records retain quality flags and the chart uses the constructed event order; source-flagged duplicates are excluded but repeated visits to a facility remain. Later facilities may be outside Macomb County. Journey outcomes use a hierarchy of recorded departure, open detention record, recorded release or transfer, and `Unknown` when the fields do not support a clearer label. The charts show recorded administrative sequences, not proof that a detainer or local agency caused an arrest, detention, transfer, release, or departure. Review `macomb_arrests` and `macomb_detention_stints`, including source coordinates, facility codes, and timestamps.
#
# **How can I check the source records behind a classification?** The companion data sheets retain relevant original fields and source file, sheet, and row coordinates. Use `macomb_detainer_requests` for facility selection and dispositions, `macomb_arrests` for county and jail classification, and `macomb_arrest_detainer_matches` for candidate arrest-detainer comparisons. The notebook records the facility and geographic references used for these choices.{GUIDE_REPRODUCE_SECTION}

# %%
# All six Macomb County questions have completed report entries by this point.
expected_report_keys = [f'question_{number}' for number in range(1, 7)]
missing_report_keys = [key for key in expected_report_keys if key not in report_sections]
if missing_report_keys:
    raise RuntimeError(f'Missing {REPORT_NAME} report sections: {missing_report_keys}')
# Only worth asking when the data records no declines at all.
NO_DECLINES_FAQ = "" if q2_declined_count else (
    "**Does having no recorded declines mean the jail honors every request?** No. "
    f"ICE records {q2_booked_count:,} of {q1_requests:,} requests as booked into detention. "
    "The others have a blank or other reason, which does not show whether the jail honored them. "
    "The [DDP FAQ](https://deportationdata.org/docs/ice.html) notes that a blank may mean the person remains in criminal custody, "
    "the detainer was not honored, or ICE has not yet updated the record."
)
report_faq = render_markdown_template('macomb-faq', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_data_table_lines = [
    '## Data tables',
    '',
    'The analysis is accompanied by four data sheets. Each has one row per event or candidate match at the grain described below. The paired documentation files provide the meaning of every field and how the field was derived. Names are shown without file extensions so they can be used as spreadsheet or document names.',
    '',
]
for _table_name, _table_spec in handoff_table_specs.items():
    report_data_table_lines.extend([
        f'### {_table_name}',
        '',
        _table_spec.description,
        '',
        '| Column | Description |',
        '| --- | --- |',
        *[
            f'| `{_column.name}` | {_column.description} |'
            for _column in _table_spec.columns.values()
        ],
        '',
        f'Data sheet: `{_table_name}`',
        f'Column definitions: `{_table_name}_definitions`',
        f'Column derivations: `{_table_name}_derivations`',
        '',
        '#### Column derivations',
        '',
        _table_spec.docs_to_output(template='* **{{column_name}}**: {{column_derivation}}'),
        '',
    ])
report_data_tables = '\n'.join(report_data_table_lines).rstrip()

# %% [markdown] tags=["data-guide:data-tables", "report_internal"]
# {report_data_tables}

# %%
markdown(report_faq, 'macomb-faq')

# %%
# Copy the project-maintained Michigan aliases alongside the report outputs so
# readers can review the exact local reference data used for place matching.
ALIAS_EXPORT_PATH = ANALYSIS_DIR / michigan_aliases_path.name
shutil.copy2(michigan_aliases_path, ALIAS_EXPORT_PATH)
print(f'Copied Michigan place aliases to {ALIAS_EXPORT_PATH}')

# Export the validated, previewed sheets. Dates use ISO notation and source
# timestamp timezone offsets remain available in date-time columns.
for _sheet_name, _sheet in handoff_tables.items():
    if _sheet_name in handoff_table_specs:
        handoff_table_specs[_sheet_name].to_csv(_sheet, HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    else:
        _sheet.to_csv(HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    print(f'Wrote {HANDOFF_PATHS[_sheet_name]}')

# Validate handoff outputs after creating the tables in this cell. Table files
# are produced here; figure files are written with the report in the last cell.
for required_path in [*HANDOFF_PATHS.values(), ALIAS_EXPORT_PATH]:
    if not required_path.is_file():
        raise FileNotFoundError(f'Missing {REPORT_NAME} handoff artifact: {required_path}')


# The first production table owns separate definition and derivation documents.
import subprocess

_pandoc = shutil.which("pandoc")
if _pandoc is None:
    raise RuntimeError("Pandoc is required to generate per-table DOCX documentation.")
for _table_name, _table_spec in handoff_table_specs.items():
    _doc_variants = {
        "definitions": (
            "Column definitions",
            "* **{{column_name}}**: {{column_description}}",
        ),
        "derivations": (
            "Column derivations",
            "* **{{column_name}}**: {{column_derivation}}",
        ),
    }
    for _variant_name, (_variant_title, _variant_template) in _doc_variants.items():
        _table_md_path = TABLE_DOCS_DIR / f"{_table_name}_{_variant_name}.md"
        _table_docx_path = TABLE_DOCS_DIR / f"{_table_name}_{_variant_name}.docx"
        _table_markdown = (
            f"# {_table_spec.name}: {_variant_title}\n\n"
            f"{_table_spec.description}\n\n"
            + _table_spec.docs_to_output(template=_variant_template)
            + "\n"
        )
        _table_md_path.write_text(_table_markdown, encoding="utf-8")
        subprocess.run(
            [_pandoc, _table_md_path.name, "-o", _table_docx_path.name, "-f", "markdown-implicit_figures"],
            check=True, cwd=str(TABLE_DOCS_DIR),
        )
        print(f"Wrote {_table_md_path}")
        print(f"Wrote {_table_docx_path}")

# %%
# Render after all calculations; the exporter writes the companion guide from these sections.
for section_name, section_text in render_tagged_markdown_cells(
    'data-guide', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH,
):
    emit({"kind": "guide", "name": section_name, "text": section_text}, **{"text/markdown": section_text})

# %% [markdown] tags=["report_internal"]
# # Internal: Report final output

# %% tags=["report_internal"]
session.write(report, ANALYSIS_DIR, guide_stem='Macomb_County_Data_and_Methods_Guide')
for required_path in [Q1_FIGURE_PATH, Q2_FIGURE_PATH, Q3_FIGURE_PATH, Q4_FIGURE_PATH, Q5_FIGURE_PATH, Q6_JOURNEY_FIGURE_PATH]:
    if not required_path.is_file():
        raise FileNotFoundError(f'Missing {REPORT_NAME} handoff artifact: {required_path}')
print(f'Wrote {REPORT_PATH}')

# %%
