# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     notebook_metadata_filter: all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
#   language_info:
#     codemirror_mode:
#       name: ipython
#       version: 3
#     file_extension: .py
#     mimetype: text/x-python
#     name: python
#     nbconvert_exporter: python
#     pygments_lexer: ipython3
#     version: 3.14.7
# ---

# %% [markdown] tags=["report_internal"]
# # Novi Police Department ICE Data Report
#
# This notebook produces the six-question report and its supporting data sheets.
#

# %% [markdown] tags=["report_internal"]
# ## Internal: Notebook setup and data checks

# %% tags=["parameters"]
# Papermill may override this with a temporary output directory during tests.
# Leave it as None for normal interactive runs, which write to ../exports.
OUTPUT_ROOT = None
# Papermill overrides this with the path to the input .ipynb it is executing.
TEMPLATE_NOTEBOOK_PATH = None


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
from IPython.display import Markdown, display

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
    else Path(NOTEBOOK_DIR) / "novi_pd_report.ipynb"
)

# Import project utilities
from deportation.config import (
    BASE_DIR,
    PARQUET_DIR,
    DATASET_FILES,
    REFERENCE_FILES,
    validate_required_files,
)
from deportation.db import get_default_con, query
from deportation.report_templates import render_markdown_template
from deportation.analysis import (
    get_dataset_inventory,
    fmt_table,
)

# Fail early with paths and setup instructions instead of a later missing-view or
# missing-file error.  The reference inputs include the County Jails utilization
# file used by the Pax population analysis.
validate_required_files(DATASET_FILES, label="core Deportation Data Parquet files")
validate_required_files(REFERENCE_FILES, label="project reference and County Jails input files")

# Route generated artifacts to a test directory when Papermill supplies OUTPUT_ROOT.
LOCALITY_NAME = "Novi"
CITY_NAME = LOCALITY_NAME  # Novi
# Novi is a city, so there is no county FIPS cohort; see "City cohort" below.
# NOVI-TODO: the detainer facility is the Novi Police Department lockup
# (ICE facility code NVIPDMI), not a county jail. Confirm that is the intended analogue.
DETAINER_FACILITY_CODE = "NVIPDMI"
JAIL_NAME = "Novi Police Department"
REPORT_NAME = CITY_NAME
OUTPUT_BASE_DIR = Path(OUTPUT_ROOT) if OUTPUT_ROOT else Path(BASE_DIR) / "exports"

# Report configuration. Set arrest dates here to limit the county cohort;
# None keeps the full available arrest-date range.
start_date = None
end_date = None

# Output locations are grouped here so they are easy to find and adjust.
TABLE_PREFIX = 'novi_pd'
DETAINER_REQUESTS_TABLE = f"{TABLE_PREFIX}_detainer_requests"
ARRESTS_TABLE = f"{TABLE_PREFIX}_arrests"
DETENTION_STINTS_TABLE = f"{TABLE_PREFIX}_detention_stints"
ARREST_DETAINER_MATCHES_TABLE = f"{TABLE_PREFIX}_arrest_detainer_matches"

ANALYSIS_DIR = OUTPUT_BASE_DIR / 'analysis-novi-pd'
TABLE_DOCS_DIR = ANALYSIS_DIR
REPORT_PATH = ANALYSIS_DIR / 'ANALYSIS-NOVI-PD.md'
Q1_FIGURE_PATH = ANALYSIS_DIR / 'novi_pd_detainer_requests_by_month.png'
Q2_FIGURE_PATH = ANALYSIS_DIR / 'novi_pd_detainer_disposition_groups.png'
Q3_FIGURE_PATH = ANALYSIS_DIR / 'novi_pd_honored_detainers_criminality_by_month.png'
Q4_FIGURE_PATH = ANALYSIS_DIR / 'novi_pd_arrests_by_month.png'
Q5_FIGURE_PATH = ANALYSIS_DIR / 'novi_pd_arrests_by_evidence.png'
Q6_JOURNEY_FIGURE_PATH = ANALYSIS_DIR / 'novi_pd_arrest_detention_journeys_sankey.png'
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

from deportation.novi_compat import FigureManager
from deportation.report_figures import create_journey_sankey


# Reproducible tab-separated exports for spreadsheet review. The export cell
# creates this directory when it runs; no files are written during setup.
EXPORT_DIR = str(OUTPUT_BASE_DIR)
EXPORT_FILES = {
    "novi_arrest_journeys": "novi_arrest_journeys.tsv",
    "four_county_jail_admissions": "four_county_jail_admissions.tsv",
    "facility_daily_population": "facility_daily_population.tsv",
    "novi_detainers": "novi_detainers.tsv",
}
SANKEY_PNG_PATH = os.path.join(EXPORT_DIR, "novi_arrest_journeys_sankey.png")


# %%
# Initialize DuckDB connection with views registered over all source Parquet files
con = get_default_con()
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
inventory_df = get_dataset_inventory(con=con)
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
    '{REFERENCE_FILES['mcdc_place_county_crosswalk']}',
    header=true, all_varchar=true, encoding='latin-1'
)
""")

con.execute(f"""
CREATE OR REPLACE VIEW mi_place_aliases AS
SELECT *
FROM read_csv_auto(
    '{REFERENCE_FILES['michigan_place_aliases']}',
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
offense_codebook_path = os.path.join(BASE_DIR, 'data', 'ice_criminal_offense_levels_business_rules.tsv')
offense_codebook = pd.read_csv(offense_codebook_path, sep='\t', dtype=str).fillna('')
offense_codebook.columns = [column.strip() for column in offense_codebook.columns]
display(offense_codebook.head(10))
print(f'{len(offense_codebook):,} offense-code rows loaded from {offense_codebook_path}')

# %% [markdown] tags=["report_internal"]
# ## Internal: County cohort and linked journeys
#
# These checks build the county arrest cohort and trace linked detention records. Detainer requests use a separate facility-based selection.

# %%
from deportation.locality_reports import Locality
from deportation.novi_cohorts import cohort_overlap, get_novi_city_arrests, get_novi_pd_arrests

# Two cohorts (see deportation/novi_cohorts.py), analyzed separately by two
# reports; a person can be in both.
#   city cohort: Michigan arrests with city Novi OR landmark exactly "NOVI, MI"
#   Novi PD cohort: local-custody arrests in Novi (CAP Local Incarceration, or
#     Custodial Arrest with the NOVI, MI landmark), labeled by whether the person
#     has a Novi PD detainer on any date (same linking as the Oakland/Macomb reports).
# NOVI-TODO: confirm both definitions (see plans/NOVI-TODO.md).
county_locality = Locality(
    county_fips="26125",  # Oakland County; only used for the shared Locality type
    state_abbreviation="MI",
    state_name="MICHIGAN",
    alias_view="mi_place_aliases",
)
novi_city_cohort = get_novi_city_arrests(con)
novi_pd_cohort = get_novi_pd_arrests(con)
cohort_counts = cohort_overlap(novi_city_cohort, novi_pd_cohort)
overlap_both_people = cohort_counts["both_people"]
overlap_city_people = cohort_counts["city_people"]
overlap_pd_people = cohort_counts["pd_people"]

county_candidates = novi_pd_cohort
county_arrests = county_candidates  # helpers already exclude source-flagged duplicates
county_duplicate_arrests = county_arrests.iloc[0:0]
county_ambiguous_arrests = county_arrests.iloc[0:0]

print(f"Accepted {LOCALITY_NAME} {'PD' if True else 'city'} arrest records: {len(county_arrests):,}")
print(cohort_counts)
display(county_arrests.pd_evidence.value_counts().to_frame('records'))
display(county_arrests[["apprehension_date", "apprehension_city_original", "event_landmark", "apprehension_method", "pd_evidence"]].sort_values("apprehension_date"))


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
# Results begin October 1, 2022 (first month of the ICE data) and end at the
# latest complete month in the detainer source. Novi has very few records, so
# the full range is used rather than the Macomb January 2025 start.
# NOVI-TODO: the end month is driven by the latest detainer in the whole source
# (not just Novi's), so a quiet recent month shows as zero rather than missing.

# %%
from collections import OrderedDict

START_DATE = pd.Timestamp('2022-10-01')
latest_detainer_row = con.execute("SELECT MAX(CAST(detainer_prepare_date AS DATE)) FROM detainers").fetchone()
latest_detainer_prepare_date = pd.to_datetime(latest_detainer_row[0])
if pd.isna(latest_detainer_prepare_date):
    raise RuntimeError('No detainer preparation dates are available.')
END_DATE = latest_detainer_prepare_date.to_period('M').start_time - pd.Timedelta(days=1)
if END_DATE < START_DATE:
    raise RuntimeError('The detainer source has no complete month on or after October 1, 2022.')
REPORTING_PERIOD = f"{START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}"

ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
figman = FigureManager(ANALYSIS_DIR, number_figures=False)
TABLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
report_sections = OrderedDict()
months = pd.date_range(START_DATE, END_DATE, freq='MS')

print(f'{REPORT_NAME} reporting window: {START_DATE:%Y-%m-%d} through {END_DATE:%Y-%m-%d}')
print(f'Latest detainer preparation date (all facilities): {latest_detainer_prepare_date:%Y-%m-%d}')
print(f'{REPORT_NAME} output directory: {ANALYSIS_DIR}')

# Question 5 groups arrests by the recorded landmark. Novi arrests are all in one
# city, so the useful distinction is the *kind* of location ICE recorded.
# NOVI-TODO: no Novi landmark names a jail or the police department. "NOVI, MI"
# is a city-level landmark that mostly pairs with CAP Local Incarceration /
# Custodial Arrest methods, which suggests local custody but does not prove it.
Q5_GROUP_NOVI = "local-custody arrest with Novi PD detainer"
Q5_GROUP_STREET = "local-custody arrest, no Novi PD detainer"

HANDOFF_PATHS = OrderedDict([
    (DETAINER_REQUESTS_TABLE, DETAINER_REQUESTS_PATH),
    (ARRESTS_TABLE, ARRESTS_PATH),
    (DETENTION_STINTS_TABLE, DETENTION_STINTS_PATH),
    (ARREST_DETAINER_MATCHES_TABLE, ARREST_DETAINER_MATCHES_PATH),
])

# %% [markdown] tags=["markdown-template:novi-intro"]
# # What happens to people held by the {JAIL_NAME}?
#
# This report follows ICE detainer requests sent to the {JAIL_NAME} and the ICE arrest records that show Novi Police Department custody, then the detention paths and outcomes that followed. It covers {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}. A detainer request is when ICE asks a jail to continue detaining somebody they would otherwise release, typically so that ICE can pick them up and detain them elsewhere.
#
# This analysis is based on data from the [Deportation Data Project](https://deportationdata.org/); for a detailed description of the data and its definitions see [ICE core data codebook](https://deportationdata.org/docs/ice/codebook).  A companion report covers people arrested anywhere in {CITY_NAME}; {overlap_both_people:,} of the {overlap_pd_people:,} people in this report also appear in that one. For how we identified {JAIL_NAME} custody, along with caveats and limitations, see the frequently asked questions at the end of this document.

# %%
report_intro = render_markdown_template(
    'novi-intro', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH,
)
display(Markdown(report_intro))


# %% [markdown] tags=["report_internal"]
# ### Internal: Prepare detainer request totals
#
# The primary measure is the number of deduplicated detainer requests prepared each month. The monthly data sheet retains distinct identified people, requests without a person identifier, and additional within-month requests as audit fields, but those measures are not mixed into the request-volume chart.
#
#

# %% [markdown]
# ## 1. How many Novi Police Department detainer requests did ICE issue?

# %% [markdown] tags=["markdown-template:novi-question-1-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE data records **{q1_requests:,} detainer requests** sent to {JAIL_NAME}. Repeated requests for the same person remain separate requests.


# %%
q1_monthly = query(f"""
    SELECT
        DATE_TRUNC('month', CAST(detainer_prepare_date AS DATE))::DATE AS month,
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id,
        COUNT(unique_identifier) - COUNT(DISTINCT unique_identifier) AS additional_identified_requests
    FROM detainers
    WHERE detention_facility_code = '{DETAINER_FACILITY_CODE}'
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
    WHERE detention_facility_code = '{DETAINER_FACILITY_CODE}'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{START_DATE:%Y-%m-%d}'
                                                     AND DATE '{END_DATE:%Y-%m-%d}'
""", con=con).iloc[0]
q1_source_audit = query(f"""
    SELECT
        COUNT(*) AS source_rows,
        COUNT(*) FILTER (WHERE COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)) AS duplicate_rows_excluded
    FROM detainers
    WHERE detention_facility_code = '{DETAINER_FACILITY_CODE}'
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{START_DATE:%Y-%m-%d}'
                                                     AND DATE '{END_DATE:%Y-%m-%d}'
""", con=con).iloc[0]

q1_monthly['counting_grain'] = 'one row per complete calendar month'

fmt_table(q1_monthly.drop(columns='counting_grain'), title=f'Monthly {JAIL_NAME} Detainer Requests')

# %%
q1_requests = int(q1_period['request_count'])
q1_requests_missing_person_id = int(q1_period['requests_missing_person_id'])
q1_duplicates = int(q1_source_audit['duplicate_rows_excluded'])

# %%
q1_summary = render_markdown_template('novi-question-1-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections['question_1'] = q1_summary
display(Markdown(q1_summary))

# %%
import matplotlib.dates as mdates

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(q1_monthly['month'], q1_monthly['request_count'], marker='o', linewidth=2.2, color='#3569a8')
ax.set_title(f'{JAIL_NAME} detainer requests by month')
ax.set_xlabel('Detainer preparation month')
ax.set_ylabel('Deduplicated detainer requests')
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()

figman.render(fig, Q1_FIGURE_PATH.stem)

# %% [markdown]
# ## 2. What dispositions were recorded for the requests?

# %% [markdown] tags=["markdown-template:novi-question-2-summary"]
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
        WHERE detention_facility_code = '{DETAINER_FACILITY_CODE}'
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
    WHERE detention_facility_code = '{DETAINER_FACILITY_CODE}'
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
        WHERE detention_facility_code = '{DETAINER_FACILITY_CODE}'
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

fmt_table(q2_period, title=f'{JAIL_NAME} Detainer Dispositions, Full Reporting Period')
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
q2_summary = render_markdown_template('novi-question-2-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections['question_2'] = q2_summary
display(Markdown(q2_summary))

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
ax.set_title(f'{JAIL_NAME} detainer requests by recorded disposition', pad=16)
ax.legend(wedges, q2_group_legend, title='Report group', loc='center left', bbox_to_anchor=(0.98, 0.5), frameon=True)
ax.axis('equal')
fig.tight_layout()
figman.render(fig, Q2_FIGURE_PATH.stem)

# %% [markdown] tags=["markdown-template:novi-question-2-data-sheet-note", "novi-data-guide:03-detainers", "report_internal"]
# For more details see the data sheet `novi_pd_detainer_requests`, in particular the `detainer_lift_reason` field.
#
# The data sheet `novi_pd_detainer_requests` contains the preparation date and month, exact source criminality label, `criminality_group`, and lift reason for every request.

# %%
q2_data_sheet_note = render_markdown_template('novi-question-2-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.



# %% [markdown]
# ## 3. What criminality classifications were recorded for requests that resulted in ICE custody?

# %% [markdown] tags=["markdown-template:novi-question-3-summary"]
# **{q3_no_conviction_requests:,} of the {q3_booked_requests:,} requests that resulted in ICE custody ({q3_no_conviction_pct:.1f}%) concerned people ICE classified as having no criminal conviction when the detainer was prepared.** Of those requests, {q3_pending_requests:,} involved pending criminal charges and {q3_other_requests:,} involved neither criminal charges nor convictions. Another {q3_convicted_requests:,} ({q3_convicted_pct:.1f}%) involved people classified as having a criminal conviction. These percentages count requests, not distinct people.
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
        WHERE detention_facility_code = '{DETAINER_FACILITY_CODE}'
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
    WHERE detention_facility_code = '{DETAINER_FACILITY_CODE}'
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
fmt_table(q3_period, title=f'Criminality Classifications Among {JAIL_NAME} Requests Recorded as Booked')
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
q3_summary = render_markdown_template('novi-question-3-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections['question_3'] = q3_summary
display(Markdown(q3_summary))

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
q3_tick_positions = q3_x[::3]
ax.set_xticks(q3_tick_positions)
ax.set_title(f'Criminality classifications among {JAIL_NAME} detainers recorded as booked')
ax.set_xlabel('Detainer preparation month')
ax.set_ylabel('Detainer requests')
ax.set_xticklabels([q3_plot.index[position].strftime('%b\n%Y') for position in q3_tick_positions], rotation=0, fontsize=8)
ax.legend(title='ICE-recorded criminality', bbox_to_anchor=(1.02, 1), loc='upper left')
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
figman.render(fig, Q3_FIGURE_PATH.stem)

# %% [markdown]
# ## 4. How many ICE arrests show Novi Police Department custody?

# %% [markdown] tags=["markdown-template:novi-question-4-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE data contains **{q4_records:,} arrest records ({q4_people:,} people) that show {JAIL_NAME} custody**: local-custody arrests recorded in Novi. Question 5 shows how many of these people also have a {JAIL_NAME} detainer. **{q4_booked_match:,} records have at least one matched {JAIL_NAME} detainer whose recorded lift reason is `Booked into Detention`**; the Deportation Data Project describes that disposition as indicating ICE took custody of the person subject to the detainer.
#
# {overlap_both_people:,} of these people were also arrested in Novi under the city definition used in the companion report.
#
# ### How we decided which arrests show {JAIL_NAME} custody
#
# ICE's arrest data does not say where a person was held before ICE took them, and no record names the {JAIL_NAME}. We therefore infer local custody from two recorded fields, and only for arrests in Novi (city or `NOVI, MI` landmark). An arrest counts as **local custody in Novi** when the apprehension method is `CAP Local Incarceration` (ICE's label for taking someone from local custody), or when the method is `Custodial Arrest` and the landmark is exactly `NOVI, MI`. Whether the person also has a {JAIL_NAME} detainer, on any date, is reported separately and is not needed to be counted. Arrests with other landmarks or methods, such as street arrests, are not included. The table shows every Novi arrest record (city or landmark) and whether it was counted here.
#
# {q4_definition_table_markdown}
#
# ### What became of everyone with a {JAIL_NAME} detainer?
#
# Question 1 counts all {q1_requests:,} detainer requests, covering {q4_detainer_people:,} people. Only some of them have an arrest record in the cohort above, because a detainer asks the jail to hold someone for ICE and does not always lead to an ICE arrest. The table shows what the ICE data records for each person.
#
# {q4_followup_table_markdown}
#
# {q4_followup_note}


# %%
# Question 4: build the Novi arrest cohort and its Novi PD custody-evidence fields.
# The city-based cohort is the established Novi methodology. Local-jail evidence
# uses the separately recorded landmark and apprehension-method fields.
q4_arrests = county_arrests.loc[
    pd.to_datetime(county_arrests["apprehension_date"], errors="coerce").between(
        START_DATE, END_DATE, inclusive="both"
    )
].copy()
if q4_arrests.empty:
    raise RuntimeError(f"No accepted {CITY_NAME} arrest records are available in the {REPORT_NAME} reporting window.")

q4_arrests["arrest_date"] = pd.to_datetime(q4_arrests["apprehension_date"], errors="coerce")
q4_arrests["month"] = q4_arrests["arrest_date"].dt.to_period("M").dt.to_timestamp()
q4_arrests["arrest_landmark"] = q4_arrests["event_landmark"].fillna("").astype(str).str.strip()
q4_arrests["arrest_city"] = q4_arrests["apprehension_city_common_case"].fillna(
    q4_arrests["apprehension_city_original"]
).fillna("").astype(str).str.strip()
q4_arrests["arrest_method"] = q4_arrests["apprehension_method_simple"].fillna(
    q4_arrests["apprehension_method"]
).fillna("Missing / Unspecified").astype(str).str.strip()
# Custody evidence uses the same rule as the Novi PD cohort (deportation/novi_cohorts.py):
# a local-custody signature in Novi. An earlier copy of Macomb's landmark/method regex
# here disagreed with that rule, so the cohort itself is the single source of truth.
_pd_keys = set(zip(novi_pd_cohort.file_original, novi_pd_cohort.sheet_original, novi_pd_cohort.row_original))
q4_arrests["pd_custody_record"] = [
    key in _pd_keys
    for key in zip(q4_arrests.file_original, q4_arrests.sheet_original, q4_arrests.row_original)
]
q4_arrests["pd_custody_evidence"] = np.where(
    q4_arrests["pd_custody_record"], "local_custody_signature", "no_local_custody_signature")

print(f"{REPORT_NAME} Q4 accepted {CITY_NAME} arrest records: {len(q4_arrests):,}")
print(f"{REPORT_NAME} Q4 identified people: {q4_arrests.unique_identifier.nunique():,}")
print(f"Records with a Novi PD local-custody signature: {int(q4_arrests.pd_custody_record.sum()):,}")

# %%
# Link Novi Police Department detainer requests by person identifier and classify
# the recorded preparation date relative to each arrest date.
q4_detainers = query(f"""
    SELECT unique_identifier, detainer_prepare_date, detainer_type,
           detainer_lift_reason, detention_facility, detention_facility_code,
           file_original AS detainer_file_original,
           sheet_original AS detainer_sheet_original,
           row_original AS detainer_row_original
    FROM detainers
    WHERE detention_facility_code = '{DETAINER_FACILITY_CODE}'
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
        pd_custody_evidence_records=("pd_custody_record", "sum"),
    ))
# Distinct-person counts must be computed with the same row-level filter, not
# by summing monthly distinct values.
q4_monthly["pd_custody_evidence_people"] = [
    q4_arrests.loc[q4_arrests["month"].eq(month) & q4_arrests["pd_custody_record"], "unique_identifier"].nunique()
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
    .groupby(["location", "pd_custody_evidence"], as_index=False)
    .agg(arrest_records=("unique_identifier", "size"), identified_people=("unique_identifier", "nunique"))
    .sort_values("arrest_records", ascending=False))
q4_methods = (q4_arrests.assign(method=q4_arrests["arrest_method"].replace("", "Missing / Unspecified"))
    .groupby(["method", "pd_custody_record"], as_index=False)
    .agg(arrest_records=("unique_identifier", "size"), identified_people=("unique_identifier", "nunique"))
    .sort_values("arrest_records", ascending=False))

q4_detail_columns = [
    "unique_identifier", "arrest_date", "month", "arrest_city", "apprehension_state_filled_in",
    "arrest_landmark", "arrest_method", "apprehension_criminality", "pd_custody_evidence", "pd_custody_record",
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
q4_local_records = int(q4_arrests["pd_custody_record"].sum())
q4_local_people = q4_arrests.loc[q4_arrests["pd_custody_record"], "unique_identifier"].nunique()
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
# Reader-facing tables: (1) which Novi arrest records count as Novi PD custody, and
# (2) what the data records for every person with a Novi PD detainer.
from deportation.novi_cohorts import NOVI_LANDMARK

_keys = ["file_original", "sheet_original", "row_original"]
_in_pd = novi_city_cohort[_keys].merge(
    novi_pd_cohort[_keys].assign(_in_pd=True), on=_keys, how="left"
)["_in_pd"].fillna(False).astype(bool)
_def = novi_city_cohort.assign(in_pd=_in_pd.to_numpy())
_lm = _def["event_landmark"].fillna("").str.strip().str.upper()
_def["landmark_group"] = np.select(
    [_lm.eq(NOVI_LANDMARK), _lm.eq("ERO STREET ARREST"), _lm.eq("")],
    [f"`{NOVI_LANDMARK}`", "`ERO STREET ARREST`", "(blank)"], default="Another landmark")
_def["method"] = _def["apprehension_method"].fillna("(blank)")
q4_definition_table = (_def.groupby(["landmark_group", "method"], as_index=False)
    .agg(records=("in_pd", "size"), counted=("in_pd", "sum"))
    .sort_values(["landmark_group", "records"], ascending=[True, False]))
_lines = ["| Recorded landmark | Apprehension method | Arrest records | Counted as Novi PD custody |", "| --- | --- | ---: | ---: |"]
for r in q4_definition_table.itertuples(index=False):
    _lines.append(f"| {r.landmark_group} | {r.method} | {r.records:,} | {int(r.counted):,} |")
_lines.append(f"| **Total** | | **{len(_def):,}** | **{int(_def.in_pd.sum()):,}** |")
q4_definition_table_markdown = "\n".join(_lines)
if int(_def.in_pd.sum()) != len(novi_pd_cohort):
    raise RuntimeError("Definition table does not reconcile to the Novi PD arrest cohort.")

_det = query(f"""
    SELECT unique_identifier, MIN(CAST(detainer_prepare_date AS DATE)) AS first_detainer
    FROM detainers
    WHERE detention_facility_code = '{DETAINER_FACILITY_CODE}'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND unique_identifier IS NOT NULL
    GROUP BY 1
""", con=con)
q4_detainer_people = len(_det)
_arr = query("""
    SELECT unique_identifier, apprehension_date
    FROM arrests WHERE NOT COALESCE(duplicate_drop_row, FALSE) AND unique_identifier IS NOT NULL
""", con=con)
_stays = query("SELECT DISTINCT unique_identifier FROM detention_stays WHERE unique_identifier IS NOT NULL", con=con)
_pd_people = set(novi_pd_cohort.unique_identifier.dropna())
_first_arrest = _arr.merge(_det, on="unique_identifier").assign(
    lag=lambda f: (pd.to_datetime(f.apprehension_date) - pd.to_datetime(f.first_detainer)).dt.days
).query("lag >= 0").groupby("unique_identifier").lag.min()
_det["in_cohort"] = _det.unique_identifier.isin(_pd_people)
_det["later_arrest_lag"] = _det.unique_identifier.map(_first_arrest)
_det["has_stay"] = _det.unique_identifier.isin(set(_stays.unique_identifier))
_det["followup"] = np.select(
    [_det.in_cohort, _det.later_arrest_lag.notna()],
    ["Arrested in Novi PD custody (counted above)", "Later ICE arrest elsewhere or in Novi, not tied to the detainer by date"],
    default="No ICE arrest record")
_order = ["Arrested in Novi PD custody (counted above)", "Later ICE arrest elsewhere or in Novi, not tied to the detainer by date", "No ICE arrest record"]
q4_followup_table = (_det.groupby("followup").agg(
    people=("unique_identifier", "size"), with_stay=("has_stay", "sum"),
    min_lag=("later_arrest_lag", "min"), max_lag=("later_arrest_lag", "max"))
    .reindex(_order).fillna(0))
_lines = ["| What the ICE data records | People | With a linked ICE detention stay | Days from first detainer to arrest |", "| --- | ---: | ---: | --- |"]
for name, r in q4_followup_table.iterrows():
    lag = "" if name == _order[2] else (f"{int(r.min_lag)} to {int(r.max_lag)}" if r.people else "")
    _lines.append(f"| {name} | {int(r.people):,} | {int(r.with_stay):,} | {lag} |")
_lines.append(f"| **Total** | **{len(_det):,}** | **{int(_det.has_stay.sum()):,}** | |")
q4_followup_table_markdown = "\n".join(_lines)
_n_later = int(q4_followup_table.loc[_order[1], "people"])
_n_none = int(q4_followup_table.loc[_order[2], "people"])
q4_followup_note = (
    f"{_n_none:,} of the {len(_det):,} people have no ICE arrest record and no linked detention stay in this data. "
    "Their detainers ended as declined, early release, not amenable to removal, a superseding form, or no longer in custody. "
    f"The {_n_later:,} people with a later arrest were detained by ICE weeks to years afterward; "
    "the ICE data does not show whether that arrest followed the same Novi PD custody, so they are not counted in the cohort. "
   
)

# %%
q4_summary = render_markdown_template('novi-question-4-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections["question_4"] = q4_summary
display(Markdown(q4_summary))

# %%
# Question 4 visualization: monthly Novi arrest-record count.
# The named-facility breakdown is summarized separately in Question 5.
_q4_plot = q4_monthly.copy()
_q4_plot["month"] = pd.to_datetime(_q4_plot["month"])
fig, ax = plt.subplots(figsize=(12, 5.5))
x = np.arange(len(_q4_plot))
ax.bar(x, _q4_plot["arrest_records"], color="#315A7D", width=0.72)
ax.set_title(f"ICE arrest records showing {JAIL_NAME} custody, by month")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.set_xticks(x[::3])
ax.set_xticklabels([month.strftime("%b\n%Y") for month in _q4_plot["month"]][::3], rotation=0, fontsize=8)
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
figman.render(fig, Q4_FIGURE_PATH.stem)

# %% [markdown] tags=["markdown-template:novi-question-4-data-sheet-note", "novi-data-guide:04-arrests", "report_internal"]
# ### Question 4 Arrests
#
# The `novi_pd_arrests` data sheet preserves the arrest date, normalized city, original landmark, method, person identifier, source coordinates, duplicate flag, detainer candidate count, detainer dates, and recorded lift reasons.

# %%
q4_data_sheet_note = render_markdown_template('novi-question-4-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.




# %% [markdown]
# ## 5. What is the evidence of Novi Police Department custody?

# %% [markdown] tags=["markdown-template:novi-question-5-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE reported **{q5_records:,} arrest records identifying {q5_people:,} distinct people**; {q5_missing_person_ids:,} lack{q5_missing_s} a person identifier.
#
# **{q5_with_detainer_records:,} records ({q5_with_detainer_share:.1f}%) are local-custody arrests that also have a {JAIL_NAME} detainer**, and {q5_no_detainer_records:,} are local-custody arrests with no {JAIL_NAME} detainer. Local custody is inferred from the arrest method and landmark, not stated outright, so this is the least certain part of the cohort.


# %%
# Question 5: classify the Novi arrest cohort by recorded landmark type.
q5_source = q4_arrests.copy()
_landmark = q5_source["arrest_landmark"].fillna("").astype(str).str.upper()
_method = q5_source["arrest_method"].fillna("").astype(str).str.upper()
q5_source["q5_jail_group"] = q5_source["pd_evidence"]
q5_group_order = [Q5_GROUP_NOVI, Q5_GROUP_STREET]

# %%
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
q5_monthly = q5_long.pivot(index="month", columns="q5_jail_group", values="arrest_records").reindex(columns=q5_group_order).fillna(0).astype(int)
q5_monthly["total_arrest_records"] = q5_monthly.sum(axis=1)
q5_monthly = q5_monthly.reset_index()
if int(q5_monthly["total_arrest_records"].sum()) != len(q5_source):
    raise RuntimeError("Question 5 landmark groups do not reconcile to the arrest cohort.")
# %%
# Record the completed Question 5 narrative.
q5_records = int(q5_monthly["total_arrest_records"].sum())
q5_people = q5_source["unique_identifier"].nunique()
q5_missing_person_ids = int(q5_source["unique_identifier"].isna().sum())
q5_missing_s = "s" if q5_missing_person_ids == 1 else ""
q5_with_detainer_records = int(q5_source["q5_jail_group"].eq(Q5_GROUP_NOVI).sum())
q5_no_detainer_records = int(q5_source["q5_jail_group"].eq(Q5_GROUP_STREET).sum())
q5_with_detainer_share = 100 * q5_with_detainer_records / q5_records
# %%
q5_summary = render_markdown_template('novi-question-5-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections["question_5"] = q5_summary
display(Markdown(q5_summary))

# %%
# Question 5 visualization: monthly arrest records stacked by landmark type.
q5_colors = {Q5_GROUP_NOVI: "#315A7D", Q5_GROUP_STREET: "#D89B4A"}
q5_plot = q5_monthly.set_index("month")[q5_group_order]
fig, ax = plt.subplots(figsize=(12, 5.5))
q5_x = np.arange(len(q5_plot))
q5_bottom = np.zeros(len(q5_plot))
for group in q5_group_order:
    ax.bar(q5_x, q5_plot[group].to_numpy(), bottom=q5_bottom, label=group, color=q5_colors[group], width=0.8)
    q5_bottom += q5_plot[group].to_numpy()
_ticks = q5_x[::3]
ax.set_xticks(_ticks)
ax.set_xticklabels([q5_plot.index[i].strftime("%b\n%Y") for i in _ticks], fontsize=8)
ax.set_title(f"ICE arrest records showing {JAIL_NAME} custody, by type of evidence")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.legend(title="Evidence", loc="upper left")
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
figman.render(fig, Q5_FIGURE_PATH.stem)

# %% [markdown] tags=["markdown-template:novi-question-5-data-sheet-note", "novi-data-guide:05-locations", "report_internal"]
# ### Question 5 Arrest locations
#
# The data sheet `novi_pd_arrests` contains the arrest date, city, underlying landmark, method, person identifier, and source fields.

# %%
q5_data_sheet_note = render_markdown_template('novi-question-5-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.

# %%
# Review each recorded landmark and its landmark-type group in the Section 5 chart.
q5_landmark_review = q5_source.assign(
    arrest_landmark=(q5_source["arrest_landmark"].fillna("").astype(str).str.strip().replace("", "Missing/Unspecified/Other")),
    arrest_method_review=(q5_source["arrest_method"].fillna("").astype(str).str.strip().replace("", "Missing/Unspecified/Other")),
).groupby("arrest_landmark", as_index=False).agg(
    arrest_records=("arrest_landmark", "size"),
    facility_classification=("q5_jail_group", "first"),
    apprehension_methods=("arrest_method_review", lambda values: "; ".join(f"{method}: {count:,}" for method, count in values.value_counts().items())),
).sort_values(["arrest_records", "arrest_landmark"], ascending=[False, True]).reset_index(drop=True)
display(q5_landmark_review)



# %% [markdown]
# ## 6. What happens to people held by the Novi Police Department?

# %% [markdown] tags=["markdown-template:novi-question-6-summary"]
# **{q6_people:,} individuals** enter the ICE deportation pipeline in this analysis, with {q6_with_detainer_starts:,} of their journeys having a Novi PD detainer on record, and {q6_journeys_with_first_detention_stint:,} resulting in ICE detention.
#
# For most people in this group, the detention journey ended in removal: **ICE recorded removals in {q6_removed:,} of the {q6_journey_records:,} journeys ({q6_removed_pct:.1f}%)**. Another {q6_bonded:,} ended with release on bond. Other endings included voluntary departure, court orders, and transfers to another agency. For {q6_exit_unknown:,} journeys, the available records do not show how detention ended.
#
# {q6_outcome_table_markdown}
#
# The analysis period ends on {END_DATE:%B %-d, %Y}. The linked detention records contain events through **{q6_latest_detention_event:%B %-d, %Y}**, the latest event date observed in these records.
#
# The diagram shows the facilities people passed through. **{q6_north_lake_first:,} journeys have North Lake Correctional Facility as their first linked detention stint.** It displays up to three detention stints; {q6_truncated_paths:,} journeys continue into “Later stints (not shown).” Their paths are truncated in the diagram, but their final recorded outcomes are included in the totals above.
#
#

# %%
# Question 6: build one journey per accepted Novi arrest.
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
    raise RuntimeError(f"No {REPORT_NAME} Question 6 arrests matched the established {LOCALITY_NAME} journey IDs.")
# Journeys start from the type of Novi PD evidence (same grouping as Question 5).
q6_arrests["start_location"] = q6_arrests["pd_evidence"]
q6_arrests["start_location_display"] = q6_arrests["start_location"]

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

# Restrict the established long-form journey table to the Novi arrest cohort.
# This retains every linked detention stint and the shared endpoint logic.
_q6_ids = set(q6_arrests["journey_id"].dropna())
q6_chart_journeys = q6_canonical_journeys.copy()
if q6_chart_journeys.empty:
    raise RuntimeError(f"No established {LOCALITY_NAME} journeys matched the {REPORT_NAME} Question 6 arrest cohort.")

# Replace the apprehension labels and explicitly group the long tail before
# summarizing. Keep Novi Police Department visible independently of the city cutoff.
_q6_start_by_journey = q6_arrests.set_index("journey_id")["start_location_display"].to_dict()
_q6_apprehensions = q6_chart_journeys["event_type"].eq("apprehension")
q6_chart_journeys.loc[_q6_apprehensions, "location"] = q6_chart_journeys.loc[_q6_apprehensions, "journey_id"].map(_q6_start_by_journey)
q6_chart_journeys.loc[_q6_apprehensions, "facility_code"] = None

# Entry labels are the three landmark-type groups; no city grouping is needed.
for idx in q6_chart_journeys.index[_q6_apprehensions]:
    q6_chart_journeys.at[idx, "location"] = f"{q6_chart_journeys.at[idx, 'location']} ({CITY_NAME})"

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
q6_with_detainer_starts = int(q6_journeys["start_location"].eq(Q5_GROUP_NOVI).sum())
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
q6_summary = render_markdown_template('novi-question-6-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections["question_6"] = q6_summary
display(Markdown(q6_summary))

# %%
total = q6_chart_journeys.loc[q6_chart_journeys.stop_order.eq(0), "journey_id"].nunique()
q6_fig = create_journey_sankey(
    q6_flows, total,
    title=f"{CITY_NAME} arrest-to-ICE-detention journeys",
    footnote="Width = arrest journeys. Starts use the type of Novi PD custody evidence. Gray nodes are recorded outcomes.",
    first_stage_label="Entry location",
)
if q6_fig is None:
    raise RuntimeError(f"No flows were available to draw the {LOCALITY_NAME} journey Sankey.")
figman.render(q6_fig, Q6_JOURNEY_FIGURE_PATH.stem)

# %% [markdown] tags=["markdown-template:novi-question-6-data-sheet-note", "novi-data-guide:06-journeys", "report_internal"]
# ### Question 6 Detention journeys and outcomes
#
# The arrest data sheet `novi_pd_arrests` contains one row per arrest record and includes journey information where a journey could be constructed: the starting location, detainer relationship, intermediate locations, and final outcome. The data sheet `novi_pd_detention_stints` contains the linked facility stints and transfers.

# %%
q6_data_sheet_note = render_markdown_template('novi-question-6-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.

# %%
# Four self-contained event tables support the complete Novi report.
from deportation.cafe_tables import (
    build_detainer_requests, build_arrests, build_stints, build_matches,
)
# Keep all available dates for candidate matching; restrict requests only when
# building the reporting-window request sheet. Missing person IDs remain there.
handoff_detainers = query(f"""
    SELECT * FROM detainers
    WHERE detention_facility_code = '{DETAINER_FACILITY_CODE}'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
""", con=con)
# Shared field contracts document the common source data and export structure.
from deportation.locality_tables import build_locality_table_specs

handoff_tables = {}
handoff_table_specs = build_locality_table_specs(
    table_prefix=TABLE_PREFIX,
    locality_name=LOCALITY_NAME,
    county_name=CITY_NAME,
    jail_name=JAIL_NAME,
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
    facility_label=JAIL_NAME,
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


# %% tags=["novi_table_example"]
# Small example of the metadata-aware Table interface.
# The production builders will register each field beside its calculation.
from deportation.table_metadata import Column, Table

_example_table = Table(
    "novi_table_example",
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

# %% [markdown] tags=["markdown-template:novi-faq", "report_internal"]
# # Frequently asked questions
#
# **What period does the report cover?** The report covers {REPORTING_PERIOD}. The end date is the last day of the latest complete month in the ICE detainer data; requests are selected by detainer preparation date and arrests by arrest date within that same period. Linked detention records are followed beyond the arrest cutoff and contain events through {q6_latest_detention_event:%B %-d, %Y}.
#
# **How did we identify {JAIL_NAME} detainer requests?** The analysis selects detainer records with facility code `NVIPDMI`, whose label is `NOVI POLICE DEPT.` and city is `NOVI`. Unlike the county reports, this is a municipal police department rather than a county jail. Detainer counts are small, so percentages should be read with caution.
#
# **How were people held by {JAIL_NAME} identified in the arrest data?** The arrest data does not name {JAIL_NAME} directly, so custody is inferred. An arrest record is included when it is in the Novi city cohort (Michigan, city Novi or landmark `NOVI, MI`) and carries a local-custody signature: arrest method `CAP Local Incarceration`, or method `Custodial Arrest` with the exact landmark `NOVI, MI`. Detainers do not decide inclusion. Records are labeled by whether the person has a {JAIL_NAME} detainer on any date, the same person-level linking used in the Oakland and Macomb reports. Source-flagged duplicates are excluded. These are inferences from recorded fields, not confirmation of where a person was held.
#
# **Why do the detainer and arrest counts not match?** Detainer requests are counted by the receiving facility; arrest records are counted separately. Many detainers have no arrest record in the cohort (for example declined or superseded detainers, or subjects arrested elsewhere much later), and some local-custody arrests have no detainer. The follow-up table in Question 4 shows what became of every person with a detainer.
#
# **What do detainer dispositions establish?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes `Detainer Lift Reason` as the “reason detainer lifted.” The field records ICE's disposition; DDP cautions that it does not by itself establish local agency policy or action.
#
# - **`Booked into Detention`** — {q2_booked_count:,} requests. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say this indicates ICE took custody of the person subject to the detainer.
# - **`Detainer Declined by LEA`** — {q2_declined_count:,} requests. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say this indicates the local agency did not comply with the detainer.
# - **`Missing / Unspecified`** — {q2_missing_count:,} request(s) with a blank reason. The [DDP FAQ](https://deportationdata.org/docs/ice.html) notes that a blank may mean the person remains in criminal custody, the detainer was not honored, or ICE has not yet updated the record.
# - **`Other`** — {q2_other_count:,} requests with these exact source labels:
# {q2_other_reason_bullets}
#   - The DDP codebook gives “ICE decided not to pursue the case” as an example of another reason a detainer may be lifted. It does not define each `Other` source label separately.
#
# Candidate arrest-detainer overlaps use recorded person identifiers and dates; they show association and timing, not that a detainer caused an arrest or that a local action enabled it.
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
# **What do the evidence types in the Question 5 chart mean?** Both types are local-custody arrests in Novi. `Local-custody arrest with Novi PD detainer` means the person also has a {JAIL_NAME} detainer on some date; `local-custody arrest, no Novi PD detainer` means no detainer is recorded for them.
#
# **Can the data show how many people were held at the {JAIL_NAME} lockup?** No. No arrest landmark names the {JAIL_NAME}; `NOVI, MI` is a city-level landmark. Counts here are best read as people with evidence of {JAIL_NAME} custody.
#
# **How were arrest-to-detention journeys identified, and what do they show?** Starting locations use the type of {JAIL_NAME} custody evidence described above. A matched detainer does not determine the starting location. Evidence-type starts do not identify a specific facility. Arrests are linked to stays within the source matching window described in the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays). A stay is a continuous detention episode that may contain multiple facility stints; a journey follows one accepted arrest record into its linked stay and stints. Journey IDs require a person identifier and source-row coordinates, so arrests missing those fields are excluded from journey construction. Of the {q4_records:,} arrest records, {q6_excluded_arrests:,} could not be included because the person identifier was missing; excluded records remain included in the arrest totals. A journey may end at apprehension when no stay is linked, and some stays have no successfully matched arrest. Booking can precede the recorded apprehension. Ties or missing event times make event order uncertain; the journey records retain quality flags and the chart uses the constructed event order; source-flagged duplicates are excluded but repeated visits to a facility remain. Later facilities are generally outside {CITY_NAME}. Journey outcomes use a hierarchy of recorded departure, open detention record, recorded release or transfer, and `Unknown` when the fields do not support a clearer label. The charts show recorded administrative sequences, not proof that a detainer or local agency caused an arrest, detention, transfer, release, or departure.

# %% [markdown] tags=["markdown-template:novi-guide-methods", "novi-data-guide:07-methods", "report_internal"]
# ## Methods and source records
#
# **What period does the report cover?** The report covers {REPORTING_PERIOD}. The end date is the last day of the latest complete month in the ICE detainer data; requests are selected by detainer preparation date and arrests by arrest date within that same period. Linked detention records are followed beyond the arrest cutoff and contain events through {q6_latest_detention_event:%B %-d, %Y}.
#
# **How did we identify {JAIL_NAME} detainer requests?** The analysis selects detainer records with facility code `NVIPDMI`, whose label is `NOVI POLICE DEPT.` and city is `NOVI`. Unlike the county reports, this is a municipal police department rather than a county jail. Detainer counts are small, so percentages should be read with caution.
#
# **How were people held by {JAIL_NAME} identified in the arrest data?** The arrest data does not name {JAIL_NAME} directly, so custody is inferred. An arrest record is included when it is in the Novi city cohort (Michigan, city Novi or landmark `NOVI, MI`) and carries a local-custody signature: arrest method `CAP Local Incarceration`, or method `Custodial Arrest` with the exact landmark `NOVI, MI`. Detainers do not decide inclusion. Records are labeled by whether the person has a {JAIL_NAME} detainer on any date, the same person-level linking used in the Oakland and Macomb reports. Source-flagged duplicates are excluded. These are inferences from recorded fields, not confirmation of where a person was held.
#
# **Why do the detainer and arrest counts not match?** Detainer requests are counted by the receiving facility; arrest records are counted separately. Many detainers have no arrest record in the cohort (for example declined or superseded detainers, or subjects arrested elsewhere much later), and some local-custody arrests have no detainer. The follow-up table in Question 4 shows what became of every person with a detainer.
#
# **What do detainer dispositions establish?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes `Detainer Lift Reason` as the “reason detainer lifted.” The field records ICE's disposition; DDP cautions that it does not by itself establish local agency policy or action.
#
# - **`Booked into Detention`** — {q2_booked_count:,} requests. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say this indicates ICE took custody of the person subject to the detainer.
# - **`Detainer Declined by LEA`** — {q2_declined_count:,} requests. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say this indicates the local agency did not comply with the detainer.
# - **`Missing / Unspecified`** — {q2_missing_count:,} request(s) with a blank reason. The [DDP FAQ](https://deportationdata.org/docs/ice.html) notes that a blank may mean the person remains in criminal custody, the detainer was not honored, or ICE has not yet updated the record.
# - **`Other`** — {q2_other_count:,} requests with these exact source labels:
# {q2_other_reason_bullets}
#   - The DDP codebook gives “ICE decided not to pursue the case” as an example of another reason a detainer may be lifted. It does not define each `Other` source label separately.
#
# Candidate arrest-detainer overlaps use recorded person identifiers and dates; they show association and timing, not that a detainer caused an arrest or that a local action enabled it. The exact disposition remains in `detainer_lift_reason` in `novi_pd_detainer_requests` and `novi_pd_arrest_detainer_matches`.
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
# These are ICE-recorded classifications at detainer preparation, not independent findings by this report. Counts describe recorded classifications among requests with a recorded `Booked into Detention` outcome; they do not establish why ICE took custody or whether a charge led to detention. Review `detainer_prepared_criminality` and `criminality_group` in `novi_pd_detainer_requests`.
#
# **What do the evidence types in the Question 5 chart mean?** Both types are local-custody arrests in Novi. `Local-custody arrest with Novi PD detainer` means the person also has a {JAIL_NAME} detainer on some date; `local-custody arrest, no Novi PD detainer` means no detainer is recorded for them.
#
# **Can the data show how many people were held at the {JAIL_NAME} lockup?** No. No arrest landmark names the {JAIL_NAME}; `NOVI, MI` is a city-level landmark. Counts here are best read as people with evidence of {JAIL_NAME} custody.
#
# **How were arrest-to-detention journeys identified, and what do they show?** Starting locations use the type of {JAIL_NAME} custody evidence described above. A matched detainer does not determine the starting location. Evidence-type starts do not identify a specific facility. Arrests are linked to stays within the source matching window described in the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays). A stay is a continuous detention episode that may contain multiple facility stints; a journey follows one accepted arrest record into its linked stay and stints. Journey IDs require a person identifier and source-row coordinates, so arrests missing those fields are excluded from journey construction. Of the {q4_records:,} arrest records, {q6_excluded_arrests:,} could not be included because the person identifier was missing; excluded records remain included in the arrest totals. A journey may end at apprehension when no stay is linked, and some stays have no successfully matched arrest. Booking can precede the recorded apprehension. Ties or missing event times make event order uncertain; the journey records retain quality flags and the chart uses the constructed event order; source-flagged duplicates are excluded but repeated visits to a facility remain. Later facilities are generally outside {CITY_NAME}. Journey outcomes use a hierarchy of recorded departure, open detention record, recorded release or transfer, and `Unknown` when the fields do not support a clearer label. The charts show recorded administrative sequences, not proof that a detainer or local agency caused an arrest, detention, transfer, release, or departure. Review `novi_pd_arrests` and `novi_pd_detention_stints`, including source coordinates, facility codes, and timestamps.
#
# **How can I check the source records behind a classification?** The companion data sheets retain relevant original fields and source file, sheet, and row coordinates. Use `novi_pd_detainer_requests` for facility selection and dispositions, `novi_pd_arrests` for county and jail classification, and `novi_pd_arrest_detainer_matches` for candidate arrest-detainer comparisons. The notebook records the facility and geographic references used for these choices.

# %%
# All six Novi questions have completed report entries by this point.
expected_report_keys = [f'question_{number}' for number in range(1, 7)]
missing_report_keys = [key for key in expected_report_keys if key not in report_sections]
if missing_report_keys:
    raise RuntimeError(f'Missing {REPORT_NAME} report sections: {missing_report_keys}')
report_faq = render_markdown_template('novi-faq', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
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

# %% [markdown] tags=["novi-data-guide:01-introduction", "report_internal"]
# # {CITY_NAME} Data and Methods Guide
#
# This guide accompanies “ICE detainers, arrests, and detention outcomes in {CITY_NAME}.” It documents the supporting data for {REPORTING_PERIOD}, including source selection, field definitions, and derivations. The main report presents the findings and their limitations.

# %% [markdown] tags=["novi-data-guide:02-supporting-data", "report_internal"]
# ## Supporting data by report question
#
# ### Questions 1 through 3 Detainer requests and classifications

# %% [markdown] tags=["novi-data-guide:08-data-tables", "report_internal"]
# {report_data_tables}

# %%
display(Markdown(report_faq))

# %%
# Copy the project-maintained Michigan aliases alongside the report outputs so
# readers can review the exact local reference data used for place matching.
ALIAS_EXPORT_PATH = ANALYSIS_DIR / Path(REFERENCE_FILES['michigan_place_aliases']).name
shutil.copy2(REFERENCE_FILES['michigan_place_aliases'], ALIAS_EXPORT_PATH)
print(f'Copied Michigan place aliases to {ALIAS_EXPORT_PATH}')

# Export the validated, previewed sheets. Dates use ISO notation and source
# timestamp timezone offsets remain available in date-time columns.
for _sheet_name, _sheet in handoff_tables.items():
    if _sheet_name in handoff_table_specs:
        handoff_table_specs[_sheet_name].to_csv(_sheet, HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    else:
        _sheet.to_csv(HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    print(f'Wrote {HANDOFF_PATHS[_sheet_name]}')

# Validate handoff outputs after creating the tables in this cell. Figure files
# are produced earlier in the notebook; table files are produced here.
for required_path in [*HANDOFF_PATHS.values(), ALIAS_EXPORT_PATH, Q1_FIGURE_PATH, Q2_FIGURE_PATH, Q3_FIGURE_PATH, Q4_FIGURE_PATH, Q5_FIGURE_PATH, Q6_JOURNEY_FIGURE_PATH]:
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
from deportation.data_methods_export import write_data_and_methods_guide
from deportation.report_templates import render_tagged_markdown_cells

report_guide = '\n\n'.join(text for _, text in sorted(render_tagged_markdown_cells(
    'novi-data-guide',
    globals(),
    notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH,
)))
GUIDE_PATH, GUIDE_DOCX_PATH = write_data_and_methods_guide(
    report_guide, ANALYSIS_DIR,
    title=f'{CITY_NAME} Data and Methods Guide',
    stem='Novi_PD_Data_and_Methods_Guide',
)
print(f'Wrote {GUIDE_PATH}')
print(f'Wrote {GUIDE_DOCX_PATH}')

# %% [markdown] tags=["report_internal"]
# # Internal: Report final output

# %%
from deportation.novi_report_export import NOVI_PD_FIGURE_ALT, write_novi_report

REPORT_PATH, REPORT_DOCX_PATH = write_novi_report(
    REPORT_TEMPLATE_NOTEBOOK_PATH, ANALYSIS_DIR,
    report_stem="ANALYSIS-NOVI-PD",
    figure_alt=NOVI_PD_FIGURE_ALT,
)
print(f'Wrote {REPORT_PATH}')
print(f'Wrote {REPORT_DOCX_PATH}')

# %%
