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
#     display_name: .venv (3.14.7)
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
# # Macomb County ICE Data Report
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
from typing import Optional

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
    else Path(NOTEBOOK_DIR) / "macomb_county_report.ipynb"
)

# Import project utilities
from deportation.config import (
    BASE_DIR,
    CODE_DIR,
    PARQUET_DIR,
    DATASET_FILES,
    REFERENCE_FILES,
    validate_required_files,
    DATASET_LABELS,
    CRIMINALITY_LABELS,
    THREAT_LEVEL_LABELS,
    APPREHENSION_METHOD_LABELS,
    MICHIGAN_FACILITIES,
)
from deportation.db import get_default_con, query, read_table
from deportation.report_templates import render_markdown_template
from deportation.analysis import (
    get_dataset_inventory,
    get_arrest_trends,
    get_state_arrest_breakdown,
    get_facility_stats,
    get_calhoun_summary,
    fmt_table,
)

# Fail early with paths and setup instructions instead of a later missing-view or
# missing-file error.  The reference inputs include the County Jails utilization
# file used by the Pax population analysis.
validate_required_files(DATASET_FILES, label="core Deportation Data Parquet files")
validate_required_files(REFERENCE_FILES, label="project reference and County Jails input files")

# Route generated artifacts to a test directory when Papermill supplies OUTPUT_ROOT.
OUTPUT_BASE_DIR = Path(OUTPUT_ROOT) if OUTPUT_ROOT else Path(BASE_DIR) / "exports"

# Plotting & Display Configuration
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.figsize'] = (11, 5)
plt.rcParams['font.size'] = 11

def save_macomb_figure(fig, path):
    """Save a chart to its semantic report filename and return the figure."""
    path = Path(path)
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    return fig

def display_macomb_figure(fig, path):
    """Display a saved figure with its semantic filename in notebook output."""
    path = Path(path)
    display(fig, metadata={'filename': path.name})

def display_macomb_report_section(markdown, fig, path):
    """Render prose around its report figure and display the image inline."""
    image_name = Path(path).name
    marker = f"<!-- macomb-figure:{image_name} -->"
    before, separator, after = markdown.partition(marker)
    if not separator:
        raise ValueError(f"Missing report figure marker for {image_name}")
    if before.strip():
        display(Markdown(before.strip()))
    display_macomb_figure(fig, path)
    if after.strip():
        display(Markdown(after.strip()))

# Reproducible tab-separated exports for spreadsheet review. The export cell
# creates this directory when it runs; no files are written during setup.
EXPORT_DIR = str(OUTPUT_BASE_DIR)
EXPORT_FILES = {
    "macomb_arrest_journeys": "macomb_arrest_journeys.tsv",
    "four_county_jail_admissions": "four_county_jail_admissions.tsv",
    "facility_daily_population": "facility_daily_population.tsv",
    "macomb_detainers": "macomb_detainers.tsv",
}
SANKEY_PNG_PATH = os.path.join(EXPORT_DIR, "macomb_arrest_journeys_sankey.png")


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
from deportation.locality_reports import Locality, get_locality_arrest_cohort

# Shared arrest-date controls apply to the cohort, exclusions table, and journeys.
# TODO - Let's set this at the top in a configuration cell, it is buried here
macomb_locality = Locality(
    county_fips="26099",
    state_abbreviation="MI",
    state_name="MICHIGAN",
    alias_view="mi_place_aliases",
)
macomb_start_date = None
macomb_end_date = None
macomb_cohort = get_locality_arrest_cohort(
    macomb_locality,
    start_date=macomb_start_date, end_date=macomb_end_date, con=con,
)
macomb_candidates = macomb_cohort.candidates
macomb_arrests = macomb_cohort.accepted
macomb_ambiguous_arrests = macomb_cohort.ambiguous
macomb_duplicate_arrests = macomb_cohort.duplicates

print(f"Candidate arrest records: {len(macomb_candidates):,}")
print(f"Excluded for ambiguous county: {len(macomb_ambiguous_arrests):,}")
print(f"Excluded source-flagged duplicates among unambiguous arrests: {len(macomb_duplicate_arrests):,}")
print(f"Accepted Macomb arrest records (macomb_arrests): {len(macomb_arrests):,}")


# %% [markdown] tags=["report_internal"]
# ## Internal: Journey data
#
# Preview journey coverage and event ordering before report assembly.
#

# %%
from deportation import summarize_journey_flows
from deportation.locality_reports import get_locality_arrest_journeys

macomb_journeys, macomb_invalid_source_rows = get_locality_arrest_journeys(
    macomb_arrests, macomb_locality, con=con,
)
print(f"Accepted source arrests excluded from journeys for missing person/source identifiers: {macomb_invalid_source_rows:,}")

arrest_stops = macomb_journeys.loc[macomb_journeys.stop_order.eq(0)]
journey_quality = pd.Series({
    "Arrest-linked journeys": len(arrest_stops),
    "Distinct people": arrest_stops.person_id.nunique(),
    "Recorded detention stints": macomb_journeys.event_type.eq("detention").sum(),
    "Arrests without a linked detention stay": arrest_stops.has_detention_stay.eq(False).sum(),
    "Linked stays without matched stints": (arrest_stops.has_detention_stay & arrest_stops.recorded_stints.eq(0)).sum(),
    "Journeys with missing/tied stint entry times": arrest_stops.order_uncertain.sum(),
    "Journeys with booking before apprehension": arrest_stops.booking_before_apprehension.sum(),
    "Journeys with a stint count mismatch": arrest_stops.stint_count_mismatch.sum(),
}, name="Count")
display(journey_quality.to_frame())
preview_ids = arrest_stops.journey_id.head(3)
display(macomb_journeys.loc[macomb_journeys.journey_id.isin(preview_ids), [
    "person_id", "journey_id", "stay_id", "stop_order", "event_type", "location",
    "facility_code", "entered_at", "left_at",
]])



# %% [markdown] tags=["report_internal"]
# ## Internal: Reporting window setup
#
# Results begin January 1, 2025 and end at the latest complete month in the detainer source.

# %%
from collections import OrderedDict
from pathlib import Path

MACOMB_START_DATE = pd.Timestamp('2025-01-01')
# TODO - This constant shouldn't be hidden here, let's figure out what to do about it
macomb_source_max_date = pd.to_datetime(
    con.execute("""
        SELECT MAX(CAST(detainer_prepare_date AS DATE))
        FROM detainers
        WHERE detention_facility_code = 'MACCOMI'
    """).fetchone()[0]
)
if pd.isna(macomb_source_max_date):
    raise RuntimeError('No Macomb County Jail detainer preparation dates are available.') # TODO - "Macomb" shouldn't be hardcoded here
MACOMB_END_DATE = macomb_source_max_date.to_period('M').start_time - pd.Timedelta(days=1)
if MACOMB_END_DATE < MACOMB_START_DATE:
    raise RuntimeError('The Macomb County Jail detainer source has no complete month on or after January 1, 2025.')
MACOMB_REPORTING_PERIOD = f"{MACOMB_START_DATE:%B %-d, %Y} through {MACOMB_END_DATE:%B %-d, %Y}"

MACOMB_ANALYSIS_DIR = OUTPUT_BASE_DIR / 'analysis-macomb' # TODO - This constant should be at the top of the file where it's visible
MACOMB_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
MACOMB_TABLE_DOCS_DIR = MACOMB_ANALYSIS_DIR
MACOMB_TABLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
MACOMB_REPORT_PATH = MACOMB_ANALYSIS_DIR / 'ANALYSIS-MACOMB.md'  # TODO - This constant should be at the top of the file where it's visible
MACOMB_Q1_FIGURE_PATH = MACOMB_ANALYSIS_DIR / 'macomb_detainer_requests_by_month.png'
MACOMB_Q2_FIGURE_PATH = MACOMB_ANALYSIS_DIR / 'macomb_detainer_disposition_groups.png'
MACOMB_Q3_FIGURE_PATH = MACOMB_ANALYSIS_DIR / 'macomb_honored_detainers_criminality_by_month.png'
MACOMB_Q4_FIGURE_PATH = MACOMB_ANALYSIS_DIR / 'macomb_county_arrests_by_month.png'
MACOMB_Q5_FIGURE_PATH = MACOMB_ANALYSIS_DIR / 'macomb_arrests_by_location.png'
macomb_report_sections = OrderedDict()
macomb_months = pd.date_range(MACOMB_START_DATE, MACOMB_END_DATE, freq='MS')

# TODO: In general let's get rid of the MACOMB-named variables
print(f'Macomb County reporting window: {MACOMB_START_DATE:%Y-%m-%d} through {MACOMB_END_DATE:%Y-%m-%d}')
print(f'Latest Macomb County Jail detainer preparation date: {macomb_source_max_date:%Y-%m-%d}')
print(f'Macomb County output directory: {MACOMB_ANALYSIS_DIR}')
MACOMB_Q6_JOURNEY_FIGURE_PATH = MACOMB_ANALYSIS_DIR / 'macomb_arrest_detention_journeys_sankey.png'

# Question 5 classifies only landmarks that explicitly name these facilities.
MACOMB_JAIL_LANDMARK = "MACOMB COUNTY JAIL"
MACOMB_CORRECTIONAL_LANDMARK = "MACOMB CORRECTIONAL FACILITY"

MACOMB_DETAINER_REQUESTS_PATH = MACOMB_ANALYSIS_DIR / 'macomb_detainer_requests.tsv'
MACOMB_ARRESTS_PATH = MACOMB_ANALYSIS_DIR / 'macomb_arrests.tsv'
MACOMB_DETENTION_STINTS_PATH = MACOMB_ANALYSIS_DIR / 'macomb_detention_stints.tsv'
MACOMB_ARREST_DETAINER_MATCHES_PATH = MACOMB_ANALYSIS_DIR / 'macomb_arrest_detainer_matches.tsv'
MACOMB_HANDOFF_PATHS = OrderedDict([
    ('macomb_detainer_requests', MACOMB_DETAINER_REQUESTS_PATH),
    ('macomb_arrests', MACOMB_ARRESTS_PATH),
    ('macomb_detention_stints', MACOMB_DETENTION_STINTS_PATH),
    ('macomb_arrest_detainer_matches', MACOMB_ARREST_DETAINER_MATCHES_PATH),
])

# %% [markdown] tags=["markdown-template:macomb-intro"]
# # Macomb County Jail detainer analysis
#
# This report examines ICE detainer requests recorded for Macomb County Jail from {MACOMB_START_DATE:%B %-d, %Y} through {MACOMB_END_DATE:%B %-d, %Y}.  A detainer request is when ICE asks a jail to continue detaining somebody they would otherwise release, typically so that ICE can pick them up and detain them elsewhere.
#
# This analysis is based on data from the [Deportation Data Project](https://deportationdata.org/); for a detailed desscription of the data and its definitions see [ICE core data codebook](https://deportationdata.org/docs/ice/codebook).  For details on how we identified locations in Macomb county, along with caveats and limitations, see the frequently asked questions at the end of this document.

# %%
macomb_report_intro = render_markdown_template(
    'macomb-intro', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH,
)
display(Markdown(macomb_report_intro))


# %% [markdown] tags=["report_internal"]
# ### Internal: Prepare detainer request totals
#
# The primary measure is the number of deduplicated detainer requests prepared each month. The monthly data sheet retains distinct identified people, requests without a person identifier, and additional within-month requests as audit fields, but those measures are not mixed into the request-volume chart.

# %% [markdown] tags=["markdown-template:macomb-question-1", "report_internal"]
# ## 1. How many Macomb County Jail detainer requests did ICE issue?
#
# From {MACOMB_START_DATE:%B %-d, %Y} through {MACOMB_END_DATE:%B %-d, %Y}, ICE data records **{macomb_q1_requests:,} detainer requests** sent to Macomb County Jail. Repeated requests for the same person remain separate requests.
#
# TODO: Do we need the below special HTML comment?
#
# <!-- macomb-figure:macomb_detainer_requests_by_month.png -->
#
#

# %%
macomb_q1_monthly = query(f"""
    SELECT
        DATE_TRUNC('month', CAST(detainer_prepare_date AS DATE))::DATE AS month,
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id,
        COUNT(unique_identifier) - COUNT(DISTINCT unique_identifier) AS additional_identified_requests
    FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{MACOMB_START_DATE:%Y-%m-%d}'
                                                     AND DATE '{MACOMB_END_DATE:%Y-%m-%d}'
    GROUP BY 1
    ORDER BY 1
""", con=con)
macomb_q1_monthly['month'] = pd.to_datetime(macomb_q1_monthly['month'])
macomb_q1_monthly = (
    macomb_q1_monthly.set_index('month').reindex(macomb_months, fill_value=0)
    .rename_axis('month').reset_index()
)
for column in ['request_count', 'identified_people', 'requests_missing_person_id', 'additional_identified_requests']:
    macomb_q1_monthly[column] = macomb_q1_monthly[column].astype(int)

macomb_q1_period = query(f"""
    SELECT
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id,
        COUNT(unique_identifier) - COUNT(DISTINCT unique_identifier) AS additional_identified_requests
    FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{MACOMB_START_DATE:%Y-%m-%d}'
                                                     AND DATE '{MACOMB_END_DATE:%Y-%m-%d}'
""", con=con).iloc[0]
macomb_q1_source_audit = query(f"""
    SELECT
        COUNT(*) AS source_rows,
        COUNT(*) FILTER (WHERE COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)) AS duplicate_rows_excluded
    FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{MACOMB_START_DATE:%Y-%m-%d}'
                                                     AND DATE '{MACOMB_END_DATE:%Y-%m-%d}'
""", con=con).iloc[0]

macomb_q1_monthly['counting_grain'] = 'one row per complete calendar month'

fmt_table(macomb_q1_monthly.drop(columns='counting_grain'), title='Monthly Macomb County Jail Detainer Requests')

# %%
import matplotlib.dates as mdates

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(macomb_q1_monthly['month'], macomb_q1_monthly['request_count'], marker='o', linewidth=2.2, color='#3569a8')
ax.set_title('Macomb County Jail detainer requests by month')
ax.set_xlabel('Detainer preparation month')
ax.set_ylabel('Deduplicated detainer requests')
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
macomb_q1_figure = save_macomb_figure(fig, MACOMB_Q1_FIGURE_PATH)

# %%
macomb_q1_requests = int(macomb_q1_period['request_count'])
macomb_q1_missing_identifier_count = int(macomb_q1_period['requests_missing_person_id'])
macomb_q1_duplicates = int(macomb_q1_source_audit['duplicate_rows_excluded'])
macomb_report_sections['question_1'] = render_markdown_template('macomb-question-1', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
display_macomb_report_section(
    macomb_report_sections['question_1'], macomb_q1_figure, MACOMB_Q1_FIGURE_PATH,
)

# %% [markdown] tags=["markdown-template:macomb-question-2", "report_internal"]
# ## 2. What dispositions were recorded for the requests?
#
# ICE recorded **{macomb_q2_booked_request_count:,} of {macomb_q1_requests:,} requests ({macomb_q2_booked_request_share_pct:.1f}%) as booked into detention**, involving {macomb_q2_booked_identified_people:,} individuals. The remaining {macomb_q2_non_booked_requests:,} requests have another or missing recorded disposition.
#
# {macomb_q2_declined_sentence}
#
# {macomb_q2_table_markdown}
#
# <!-- macomb-figure:macomb_detainer_disposition_groups.png -->
#
#
# For more details see the data sheet `macomb_detainer_requests`, in particular the `detainer_lift_reason` field.
#

# %%
macomb_q2_observed = query(f"""
    WITH filtered AS (
        SELECT
            DATE_TRUNC('month', CAST(detainer_prepare_date AS DATE))::DATE AS month,
            COALESCE(NULLIF(TRIM(detainer_lift_reason), ''), 'Missing / Unspecified') AS disposition,
            unique_identifier
        FROM detainers
        WHERE detention_facility_code = 'MACCOMI'
          AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
          AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{MACOMB_START_DATE:%Y-%m-%d}'
                                                         AND DATE '{MACOMB_END_DATE:%Y-%m-%d}'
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
macomb_q2_observed['month'] = pd.to_datetime(macomb_q2_observed['month'])

macomb_q2_disposition_order = [
    'Booked into Detention',
    'Detainer Declined by LEA',
    *sorted(d for d in macomb_q2_observed['disposition'].unique() if d not in {'Booked into Detention', 'Detainer Declined by LEA'}),
]
macomb_q2_grid = pd.MultiIndex.from_product(
    [macomb_months, macomb_q2_disposition_order], names=['month', 'disposition']
).to_frame(index=False)
macomb_q2_month_totals = macomb_q1_monthly[[
    'month', 'request_count', 'identified_people'
]].rename(columns={
    'request_count': 'month_total_requests',
    'identified_people': 'month_total_identified_people',
})
macomb_q2_monthly = macomb_q2_grid.merge(
    macomb_q2_observed.drop(columns=['month_total_requests', 'month_total_identified_people', 'request_share_pct']),
    on=['month', 'disposition'], how='left'
).merge(macomb_q2_month_totals, on='month', how='left')
for column in ['request_count', 'identified_people', 'requests_missing_person_id', 'month_total_requests', 'month_total_identified_people']:
    macomb_q2_monthly[column] = macomb_q2_monthly[column].fillna(0).astype(int)
macomb_q2_monthly['request_share_pct'] = np.where(
    macomb_q2_monthly['month_total_requests'].gt(0),
    (100 * macomb_q2_monthly['request_count'] / macomb_q2_monthly['month_total_requests']).round(1),
    np.nan,
)
macomb_q2_monthly['counting_grain'] = 'one row per complete calendar month and recorded disposition'

macomb_q2_period = query(f"""
    SELECT
        COALESCE(NULLIF(TRIM(detainer_lift_reason), ''), 'Missing / Unspecified') AS disposition,
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id
    FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{MACOMB_START_DATE:%Y-%m-%d}'
                                                     AND DATE '{MACOMB_END_DATE:%Y-%m-%d}'
    GROUP BY 1
    ORDER BY request_count DESC, disposition
""", con=con)
macomb_q2_period['request_share_pct'] = (100 * macomb_q2_period['request_count'] / macomb_q1_requests).round(1)
macomb_q2_report_groups = query(f"""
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
          AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{MACOMB_START_DATE:%Y-%m-%d}'
                                                         AND DATE '{MACOMB_END_DATE:%Y-%m-%d}'
    )
    SELECT
        report_group,
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id
    FROM classified
    GROUP BY report_group
""", con=con)
macomb_q2_report_group_order = [
    'Booked into Detention', 'Detainer Declined by LEA', 'Missing / Unspecified', 'Other'
]
macomb_q2_report_groups['report_order'] = macomb_q2_report_groups['report_group'].map(
    {name: index for index, name in enumerate(macomb_q2_report_group_order)}
)
macomb_q2_report_groups = macomb_q2_report_groups.sort_values('report_order').drop(columns='report_order').reset_index(drop=True)
macomb_q2_report_groups['request_share_pct'] = (
    100 * macomb_q2_report_groups['request_count'] / macomb_q1_requests
).round(1)
if int(macomb_q2_report_groups['request_count'].sum()) != macomb_q1_requests:
    raise RuntimeError('Question 2 report groups do not reconcile to the Question 1 request denominator.')

fmt_table(macomb_q2_period, title='Macomb County Jail Detainer Dispositions, Full Reporting Period')
display(macomb_q2_monthly.head(12))

# %%
macomb_q2_group_colors = ['#2e7d32', '#b71c1c', '#9e9e9e', '#3569a8']
macomb_q2_group_counts = macomb_q2_report_groups['request_count'].astype(int).to_numpy()
macomb_q2_group_legend = [
    f"{row.report_group}: {int(row.request_count):,} ({float(row.request_share_pct):.1f}%)"
    for row in macomb_q2_report_groups.itertuples(index=False)
]
fig, ax = plt.subplots(figsize=(9, 6.5))
wedges, _, _ = ax.pie(
    macomb_q2_group_counts,
    colors=macomb_q2_group_colors,
    startangle=90,
    counterclock=False,
    autopct=lambda pct: f'{pct:.1f}%' if pct >= 2 else '',
    pctdistance=0.7,
    textprops={'fontsize': 11},
    wedgeprops={'edgecolor': 'white', 'linewidth': 1.2},
)
ax.set_title('Macomb County Jail detainer requests by recorded disposition', pad=16)
ax.legend(wedges, macomb_q2_group_legend, title='Report group', loc='center left', bbox_to_anchor=(0.98, 0.5), frameon=True)
ax.axis('equal')
fig.tight_layout()
macomb_q2_figure = save_macomb_figure(fig, MACOMB_Q2_FIGURE_PATH)

# %%
macomb_q2_booked = macomb_q2_report_groups.loc[macomb_q2_report_groups['report_group'].eq('Booked into Detention')]
if len(macomb_q2_booked) != 1:
    raise RuntimeError('Expected exactly one Booked into Detention disposition row.')
macomb_q2_booked = macomb_q2_booked.iloc[0]
macomb_q2_declined = macomb_q2_report_groups.loc[macomb_q2_report_groups['report_group'].eq('Detainer Declined by LEA')]
macomb_q2_declined_requests = int(macomb_q2_declined['request_count'].iloc[0]) if len(macomb_q2_declined) else 0
if macomb_q2_declined_requests == 0:
    macomb_q2_declined_sentence = 'No requests are explicitly recorded as `Detainer Declined by LEA`.'
elif macomb_q2_declined_requests == 1:
    macomb_q2_declined_sentence = 'One request is explicitly recorded as `Detainer Declined by LEA`.'
else:
    macomb_q2_declined_sentence = f'{macomb_q2_declined_requests:,} requests are explicitly recorded as `Detainer Declined by LEA`.'
macomb_q2_non_booked_requests = macomb_q1_requests - int(macomb_q2_booked['request_count'])
macomb_q2_other_source_labels = macomb_q2_period.loc[
    ~macomb_q2_period['disposition'].isin({'Booked into Detention', 'Detainer Declined by LEA', 'Missing / Unspecified'}),
    'disposition',
].tolist()
macomb_q2_other_labels_text = ', '.join(f'`{label}`' for label in macomb_q2_other_source_labels)
macomb_q2_other_source_rows = macomb_q2_period.loc[
    macomb_q2_period['disposition'].isin(macomb_q2_other_source_labels)
]
macomb_q2_other_reason_bullets = '\n'.join(
    f"  - `{row.disposition}` — {int(row.request_count):,} request"
    f"{'s' if int(row.request_count) != 1 else ''}"
    for row in macomb_q2_other_source_rows.itertuples(index=False)
)
macomb_q2_booked_count = int(macomb_q2_booked['request_count'])
macomb_q2_declined_count = int(macomb_q2_declined['request_count'].iloc[0]) if len(macomb_q2_declined) else 0
macomb_q2_missing_count = int(
    macomb_q2_report_groups.loc[
        macomb_q2_report_groups['report_group'].eq('Missing / Unspecified'), 'request_count'
    ].sum()
)
macomb_q2_other_count = int(
    macomb_q2_report_groups.loc[macomb_q2_report_groups['report_group'].eq('Other'), 'request_count'].sum()
)
macomb_q2_report_table = macomb_q2_report_groups.rename(columns={
    'report_group': 'Disposition group',
    'request_count': 'Requests',
    'identified_people': 'Identified people',
    'requests_missing_person_id': 'Requests missing person ID',
    'request_share_pct': 'Share of requests',
})
macomb_q2_report_table['Share of requests'] = macomb_q2_report_table['Share of requests'].map(lambda value: f'{value:.1f}%')
macomb_q2_headers = list(macomb_q2_report_table.columns)
macomb_q2_table_lines = [
    '| ' + ' | '.join(macomb_q2_headers) + ' |',
    '| ' + ' | '.join(['---'] * len(macomb_q2_headers)) + ' |',
]
for row in macomb_q2_report_table.itertuples(index=False, name=None):
    macomb_q2_table_lines.append('| ' + ' | '.join(str(value) for value in row) + ' |')
macomb_q2_table_markdown = '\n'.join(macomb_q2_table_lines)
macomb_q2_booked_identified_people = int(macomb_q2_booked['identified_people'])
macomb_q2_booked_request_count = int(macomb_q2_booked['request_count'])
macomb_q2_booked_request_share_pct = float(macomb_q2_booked['request_share_pct'])
macomb_report_sections['question_2'] = render_markdown_template('macomb-question-2', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
display_macomb_report_section(
    macomb_report_sections['question_2'], macomb_q2_figure, MACOMB_Q2_FIGURE_PATH,
)

# %% [markdown] tags=["markdown-template:macomb-question-3", "report_internal"]
# ## 3. What criminality classifications are recorded for honored detainers?
#
# Among the **{macomb_q3_booked_requests:,} retained requests** that ICE recorded as `Booked into Detention`, the source records the criminality classifications shown below.
#
# {macomb_q3_table_markdown}
#
# The stacked bar chart shows how the recorded composition changes by detainer request month. The data sheet `macomb_detainer_requests` contains the preparation date and month, exact source criminality label, `criminality_group`, and lift reason for every request. 
#
# <!-- macomb-figure:macomb_honored_detainers_criminality_by_month.png -->
#

# %%
# Question 3: monthly criminality composition among requests recorded as booked into detention.
macomb_q3_monthly_observed = query(f"""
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
          AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{MACOMB_START_DATE:%Y-%m-%d}'
                                                         AND DATE '{MACOMB_END_DATE:%Y-%m-%d}'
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
macomb_q3_monthly_observed['month'] = pd.to_datetime(macomb_q3_monthly_observed['month'])
macomb_q3_categories = [
    '1 Convicted Criminal',
    '2 Pending Criminal Charges',
    '3 Other Immigration Violator',
    'Missing / Unknown',
]
macomb_q3_grid = pd.MultiIndex.from_product(
    [macomb_months, macomb_q3_categories], names=['month', 'criminality']
).to_frame(index=False)
macomb_q3_month_totals = macomb_q3_monthly_observed[
    ['month', 'month_total_booked_requests', 'month_total_booked_identified_people']
].drop_duplicates('month')
macomb_q3_monthly = macomb_q3_grid.merge(
    macomb_q3_monthly_observed,
    on=['month', 'criminality'], how='left'
).drop(columns=['month_total_booked_requests', 'month_total_booked_identified_people'], errors='ignore').merge(
    macomb_q3_month_totals, on='month', how='left'
)
for column in ['request_count', 'identified_people', 'requests_missing_person_id', 'month_total_booked_requests', 'month_total_booked_identified_people']:
    macomb_q3_monthly[column] = macomb_q3_monthly[column].fillna(0).astype(int)
macomb_q3_monthly['request_share_pct'] = np.where(
    macomb_q3_monthly['month_total_booked_requests'].gt(0),
    (100 * macomb_q3_monthly['request_count'] / macomb_q3_monthly['month_total_booked_requests']).round(1),
    np.nan,
)
macomb_q3_monthly['counting_grain'] = 'one row per complete calendar month and criminality classification among booked requests'
macomb_q3_period = macomb_q3_monthly.groupby('criminality', as_index=False).agg(
    request_count=('request_count', 'sum'),
    identified_people=('identified_people', 'sum'),
    requests_missing_person_id=('requests_missing_person_id', 'sum'),
)
# Use a direct period query as the reconciliation denominator. The monthly
# denominator is repeated once per criminality category in the export, so taking
# max() or summing the raw rows would not be a reliable period total.
macomb_q3_booked_period = query(f"""
    SELECT COUNT(*) AS booked_request_count
    FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND detainer_lift_reason = 'Booked into Detention'
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{MACOMB_START_DATE:%Y-%m-%d}'
                                                     AND DATE '{MACOMB_END_DATE:%Y-%m-%d}'
""", con=con).iloc[0]
macomb_q3_booked_request_total = int(macomb_q3_booked_period['booked_request_count'])
macomb_q3_monthly_denominator_total = int(
    macomb_q3_month_totals['month_total_booked_requests'].sum()
)
macomb_q3_period['request_share_pct'] = np.where(
    macomb_q3_booked_request_total > 0,
    (100 * macomb_q3_period['request_count'] / macomb_q3_booked_request_total).round(1),
    np.nan,
)
macomb_q3_period['report_order'] = macomb_q3_period['criminality'].map({name: i for i, name in enumerate(macomb_q3_categories)})
macomb_q3_period = macomb_q3_period.sort_values('report_order').drop(columns='report_order').reset_index(drop=True)
if int(macomb_q3_period['request_count'].sum()) != macomb_q3_booked_request_total:
    raise RuntimeError('Question 3 criminality categories do not reconcile to the direct booked-request total.')
if macomb_q3_monthly_denominator_total != macomb_q3_booked_request_total:
    raise RuntimeError('Question 3 monthly booked-request denominators do not reconcile to the direct booked-request total.')
fmt_table(macomb_q3_period, title='Criminality Classifications Among Macomb County Jail Requests Recorded as Booked')
display(macomb_q3_monthly.head(12))

# %%
# Stacked monthly bars show the composition of ICE-recorded criminality classifications.
macomb_q3_plot = macomb_q3_monthly.pivot(index='month', columns='criminality', values='request_count').reindex(
    index=macomb_months, columns=macomb_q3_categories, fill_value=0
)
q3_colors = ['#7b2cbf', '#f28e2b', '#4e79a7', '#9e9e9e']
fig, ax = plt.subplots(figsize=(11, 5.5))
macomb_q3_plot.plot(kind='bar', stacked=True, ax=ax, color=q3_colors, width=0.82)
ax.set_title('Criminality classifications among Macomb County Jail detainers recorded as booked')
ax.set_xlabel('Detainer preparation month')
ax.set_ylabel('Retained detainer requests')
ax.set_xticklabels([date.strftime('%b\n%Y') for date in macomb_q3_plot.index], rotation=0)
ax.legend(title='ICE-recorded criminality', bbox_to_anchor=(1.02, 1), loc='upper left')
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
macomb_q3_figure = save_macomb_figure(fig, MACOMB_Q3_FIGURE_PATH)

# %%
# Add the completed Question 3 narrative to the ordered report map.
macomb_q3_booked_requests = macomb_q3_booked_request_total
macomb_q3_unknown_requests = int(macomb_q3_period.loc[macomb_q3_period['criminality'].eq('Missing / Unknown'), 'request_count'].sum())
macomb_q3_table = macomb_q3_period.rename(columns={
    'criminality': 'Criminality classification',
    'request_count': 'Booked requests',
    'identified_people': 'Identified people',
    'requests_missing_person_id': 'Requests missing person ID',
    'request_share_pct': 'Share of booked requests',
}).copy()
macomb_q3_table['Share of booked requests'] = macomb_q3_table['Share of booked requests'].map(lambda value: f'{value:.1f}%')
macomb_q3_headers = list(macomb_q3_table.columns)
macomb_q3_table_lines = [
    '| ' + ' | '.join(macomb_q3_headers) + ' |',
    '| ' + ' | '.join(['---'] * len(macomb_q3_headers)) + ' |',
]
for row in macomb_q3_table.itertuples(index=False, name=None):
    macomb_q3_table_lines.append('| ' + ' | '.join(str(value) for value in row) + ' |')
macomb_q3_table_markdown = '\n'.join(macomb_q3_table_lines)
macomb_q3_unknown_share_pct = 100 * macomb_q3_unknown_requests / macomb_q3_booked_requests
macomb_report_sections['question_3'] = render_markdown_template('macomb-question-3', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
display_macomb_report_section(
    macomb_report_sections['question_3'], macomb_q3_figure, MACOMB_Q3_FIGURE_PATH,
)

# %% [markdown] tags=["markdown-template:macomb-question-4", "report_internal"]
# ## 4. How many ICE arrests are recorded in Macomb County?
#
# From {MACOMB_START_DATE:%B %-d, %Y} through {MACOMB_END_DATE:%B %-d, %Y}, ICE data contains **{macomb_q4_records:,} arrest records assigned to Macomb County using the recorded apprehension city**. Question 5 shows the recorded locations for these arrests. **{macomb_q4_booked_match:,} records have at least one matched Macomb County Jail detainer whose recorded lift reason is `Booked into Detention`**; the Deportation Data Project describes that disposition as indicating ICE took custody of the person subject to the detainer.
#
# <!-- macomb-figure:macomb_county_arrests_by_month.png -->
#
# The `macomb_arrests` data sheet preserves the arrest date, normalized city, original landmark, method, person identifier, source coordinates, duplicate flag, detainer candidate count, detainer dates, and recorded lift reasons.

# %%
# Question 4: build the Macomb County arrest cohort and explicit local-jail evidence fields.
# The city-based cohort is the established Macomb methodology. Local-jail evidence
# uses the separately recorded landmark and apprehension-method fields.
macomb_q4_arrests = macomb_arrests.loc[
    pd.to_datetime(macomb_arrests["apprehension_date"], errors="coerce").between(
        MACOMB_START_DATE, MACOMB_END_DATE, inclusive="both"
    )
].copy()
if macomb_q4_arrests.empty:
    raise RuntimeError("No accepted Macomb County arrest records are available in the Macomb County reporting window.")

macomb_q4_arrests["arrest_date"] = pd.to_datetime(macomb_q4_arrests["apprehension_date"], errors="coerce")
macomb_q4_arrests["month"] = macomb_q4_arrests["arrest_date"].dt.to_period("M").dt.to_timestamp()
macomb_q4_arrests["arrest_landmark"] = macomb_q4_arrests["event_landmark"].fillna("").astype(str).str.strip()
macomb_q4_arrests["arrest_city"] = macomb_q4_arrests["apprehension_city_common_case"].fillna(
    macomb_q4_arrests["apprehension_city_original"]
).fillna("").astype(str).str.strip()
macomb_q4_arrests["arrest_method"] = macomb_q4_arrests["apprehension_method_simple"].fillna(
    macomb_q4_arrests["apprehension_method"]
).fillna("Missing / Unspecified").astype(str).str.strip()
_landmark_upper = macomb_q4_arrests["arrest_landmark"].str.upper()
_method_upper = macomb_q4_arrests["arrest_method"].str.upper()
# A named jail/correctional/detention landmark is the strongest available
# local-jail indicator. CAP Local Incarceration is retained as method evidence.
macomb_q4_arrests["local_jail_evidence"] = np.select(
    [
        _landmark_upper.str.contains(r"JAIL|DETENTION|CORRECTIONAL", regex=True, na=False),
        _method_upper.eq("CUSTODIAL ARREST") & _method_upper.str.contains("INCARCERATION", na=False),
        _method_upper.eq("CAP LOCAL INCARCERATION"),
    ],
    ["named_local_jail_or_detention_landmark", "custodial_incarceration_method", "cap_local_incarceration_method"],
    default="no_explicit_local_jail_evidence",
)
macomb_q4_arrests["local_jail_record"] = macomb_q4_arrests["local_jail_evidence"].ne("no_explicit_local_jail_evidence")

print(f"Macomb County Q4 accepted Macomb County arrest records: {len(macomb_q4_arrests):,}")
print(f"Macomb County Q4 identified people: {macomb_q4_arrests.unique_identifier.nunique():,}")
print(f"Records with explicit local-jail evidence: {int(macomb_q4_arrests.local_jail_record.sum()):,}")

# %%
# Link Macomb County Jail detainer requests by person identifier and classify
# the recorded preparation date relative to each arrest date.
macomb_q4_detainers = query(f"""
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
macomb_q4_detainers["detainer_date"] = pd.to_datetime(macomb_q4_detainers["detainer_prepare_date"], errors="coerce")
macomb_q4_detainers = macomb_q4_detainers.loc[macomb_q4_detainers["detainer_date"].notna()].copy()

# Build one compact arrest-level row. Multiple detainers for one person are
# retained as candidate counts and summarized; they are not silently exploded.
_detainers_by_person = {pid: group.sort_values(["detainer_date", "detainer_row_original"], na_position="last")
                        for pid, group in macomb_q4_detainers.groupby("unique_identifier", dropna=True)}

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
    unique_relations = sorted(set(relations.tolist()))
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

macomb_q4_arrests = pd.concat([macomb_q4_arrests, macomb_q4_arrests.apply(_q4_detainer_link, axis=1)], axis=1)
macomb_q4_arrests["detainer_booked_outcome"] = np.where(
    macomb_q4_arrests["detainer_booked_into_detention"], "Booked into Detention", "Not recorded as booked"
)
print(macomb_q4_arrests["detainer_date_relationship"].value_counts(dropna=False).to_string())

# %%
# Question 4 monthly and breakdown data sheets.
macomb_q4_monthly = (macomb_q4_arrests.groupby("month", as_index=False)
    .agg(
        arrest_records=("unique_identifier", "size"),
        identified_people=("unique_identifier", "nunique"),
        local_jail_evidence_records=("local_jail_record", "sum"),
    ))
# Distinct-person counts must be computed with the same row-level filter, not
# by summing monthly distinct values.
macomb_q4_monthly["local_jail_evidence_people"] = [
    macomb_q4_arrests.loc[macomb_q4_arrests["month"].eq(month) & macomb_q4_arrests["local_jail_record"], "unique_identifier"].nunique()
    for month in macomb_q4_monthly["month"]
]
for status, column in [
    ("matched one detainer", "detainer_matched_records"),
    ("ambiguous multiple detainers", "detainer_ambiguous_records"),
    ("no matching detainer", "detainer_no_match_records"),
]:
    macomb_q4_monthly[column] = [
        int((macomb_q4_arrests.loc[macomb_q4_arrests["month"].eq(month), "detainer_match_status"] == status).sum())
        for month in macomb_q4_monthly["month"]
    ]
for relation, column in [
    ("detainer before arrest", "detainer_before_arrest_records"),
    ("detainer same date as arrest", "detainer_same_date_records"),
    ("detainer after arrest", "detainer_after_arrest_records"),
    ("ambiguous", "detainer_ambiguous_date_records"),
    ("no matching detainer", "detainer_no_match_date_records"),
]:
    macomb_q4_monthly[column] = [
        int((macomb_q4_arrests.loc[macomb_q4_arrests["month"].eq(month), "detainer_date_relationship"] == relation).sum())
        for month in macomb_q4_monthly["month"]
    ]
macomb_q4_monthly["month"] = macomb_q4_monthly["month"].dt.strftime("%Y-%m-%d")

macomb_q4_locations = (macomb_q4_arrests.assign(location=macomb_q4_arrests["arrest_landmark"].replace("", "Missing / Unspecified"))
    .groupby(["location", "local_jail_evidence"], as_index=False)
    .agg(arrest_records=("unique_identifier", "size"), identified_people=("unique_identifier", "nunique"))
    .sort_values("arrest_records", ascending=False))
macomb_q4_methods = (macomb_q4_arrests.assign(method=macomb_q4_arrests["arrest_method"].replace("", "Missing / Unspecified"))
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
q4_detail = macomb_q4_arrests[[c for c in q4_detail_columns if c in macomb_q4_arrests.columns]].copy()

# %%
# Question 4 visualization: monthly Macomb County arrest-record count.
# The named-facility breakdown is summarized separately in Question 5.
_macomb_q4_plot = macomb_q4_monthly.copy()
_macomb_q4_plot["month"] = pd.to_datetime(_macomb_q4_plot["month"])
fig, ax = plt.subplots(figsize=(12, 5.5))
x = np.arange(len(_macomb_q4_plot))
ax.bar(x, _macomb_q4_plot["arrest_records"], color="#315A7D", width=0.72)
ax.set_title("Macomb County ICE arrest records by month")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.set_xticks(x)
ax.set_xticklabels([month.strftime("%b\n%Y") for month in _macomb_q4_plot["month"]], rotation=0)
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
macomb_q4_figure = save_macomb_figure(fig, MACOMB_Q4_FIGURE_PATH)

# %%
# Record the completed Question 4 narrative.
macomb_q4_records = len(macomb_q4_arrests)
macomb_q4_people = macomb_q4_arrests["unique_identifier"].nunique()
macomb_q4_local_records = int(macomb_q4_arrests["local_jail_record"].sum())
macomb_q4_local_people = macomb_q4_arrests.loc[macomb_q4_arrests["local_jail_record"], "unique_identifier"].nunique()
macomb_q4_no_match = int(macomb_q4_arrests["detainer_match_status"].eq("no matching detainer").sum())
macomb_q4_booked_match = int(macomb_q4_arrests["detainer_booked_into_detention"].sum())
macomb_q4_2026 = macomb_q4_arrests.loc[macomb_q4_arrests["arrest_date"].dt.year.eq(2026)].copy()
macomb_q4_2026_records = len(macomb_q4_2026)
macomb_q4_2026_people = macomb_q4_2026["unique_identifier"].nunique()
macomb_q4_relation_table = (macomb_q4_arrests["detainer_date_relationship"].value_counts()
                          .rename_axis("Date relationship").rename("Arrest records").to_frame())
macomb_q4_location_preview = macomb_q4_locations.head(10).to_string(index=False)
macomb_q4_method_preview = macomb_q4_methods.to_string(index=False)
macomb_report_sections['question_4'] = render_markdown_template('macomb-question-4', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
display_macomb_report_section(
    macomb_report_sections["question_4"], macomb_q4_figure, MACOMB_Q4_FIGURE_PATH,
)


# %% [markdown] tags=["markdown-template:macomb-question-5", "report_internal"]
# ## 5. Where in Macomb County is ICE arresting people?
#
# From {MACOMB_START_DATE:%B %-d, %Y} through {MACOMB_END_DATE:%B %-d, %Y}, ICE reported **{macomb_q5_records:,} arrest records involving {macomb_q5_people:,} individuals**. **{macomb_q5_macomb_records:,} records ({macomb_q5_macomb_share:.1f}%) involving {macomb_q5_macomb_people:,} identified people name Macomb County Jail** in the recorded arrest landmark. 
#
# The chart shows the recorded apprehension city and lists Macomb County Jail separately. One record names [Macomb Correctional Facility]((https://www.michigan.gov/corrections/prisons/macomb-correctional-facility)), a state prison in New Haven.  Records with no usable location, or a location outside of Macomb County, are grouped as Missing/Unspecified/Other.
#
# <!-- macomb-figure:macomb_arrests_by_location.png -->
#
# The data sheet `macomb_arrests` contains the arrest date, city, underlying landmark, method, person identifier, and source fields. The landmark review table below shows how recorded landmarks map to the locations in this chart.
#

# %%
# Question 5: classify the Macomb County arrest cohort by named facility.
macomb_q5_source = macomb_q4_arrests.copy()
_landmark = macomb_q5_source["arrest_landmark"].fillna("").astype(str).str.upper()
_method = macomb_q5_source["arrest_method"].fillna("").astype(str).str.upper()
_named_facility_reference = _landmark.str.contains(r"JAIL|DETENTION|CORRECTIONAL", regex=True, na=False)

macomb_q5_source["q5_jail_group"] = np.select(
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
macomb_q5_group_order = [
    "Macomb County Jail",
    "Macomb Correctional Facility",
    "Neither named facility",
]
macomb_q5_rows = []
for month in macomb_months:
    month_rows = macomb_q5_source.loc[macomb_q5_source["month"].eq(month)]
    for group in macomb_q5_group_order:
        group_rows = month_rows.loc[month_rows["q5_jail_group"].eq(group)]
        macomb_q5_rows.append({
            "month": month,
            "q5_jail_group": group,
            "arrest_records": int(len(group_rows)),
            "identified_people": int(group_rows["unique_identifier"].nunique()),
        })
macomb_q5_long = pd.DataFrame(macomb_q5_rows)
macomb_q5_monthly = macomb_q5_long.pivot(index="month", columns="q5_jail_group", values=["arrest_records", "identified_people"]).fillna(0)
macomb_q5_monthly.columns = [f"{metric}_{group.lower().replace(' ', '_').replace('-', '_')}" for metric, group in macomb_q5_monthly.columns]
macomb_q5_monthly = macomb_q5_monthly.reset_index()
macomb_q5_monthly["total_arrest_records"] = macomb_q5_monthly[[f"arrest_records_{g.lower().replace(' ', '_').replace('-', '_')}" for g in macomb_q5_group_order]].sum(axis=1).astype(int)
macomb_q5_monthly["total_identified_people"] = [
    int(macomb_q5_source.loc[macomb_q5_source["month"].eq(month), "unique_identifier"].nunique())
    for month in macomb_q5_monthly["month"]
]
macomb_q5_monthly["macomb_county_jail_share_pct"] = (
    100 * macomb_q5_monthly["arrest_records_macomb_county_jail"]
    / macomb_q5_monthly["total_arrest_records"].replace(0, np.nan)
).round(1)

# Each monthly category must reconcile to the full Macomb County cohort.
_category_cols = [f"arrest_records_{g.lower().replace(' ', '_').replace('-', '_')}" for g in macomb_q5_group_order]
if not (macomb_q5_monthly["total_arrest_records"] == macomb_q5_monthly[_category_cols].sum(axis=1)).all():
    raise RuntimeError("Question 5 facility categories do not reconcile to the monthly arrest cohort.")
# %%
# Question 5 visualization: arrest records by recorded location.
macomb_q5_source["report_location"] = macomb_q5_source["arrest_city"].fillna("").astype(str).str.strip()
_city_aliases = {"MT CLEMENS": "Mount Clemens", "MT. CLEMENS": "Mount Clemens", "CLINTON TWP": "Clinton Township", "CLINTON TWP.": "Clinton Township"}
_city_upper = macomb_q5_source["report_location"].str.upper()
macomb_q5_source["report_location"] = _city_upper.map(_city_aliases).fillna(macomb_q5_source["report_location"])
_landmark_upper = macomb_q5_source["arrest_landmark"].fillna("").astype(str).str.upper()
macomb_q5_source.loc[_landmark_upper.str.contains("MACOMB COUNTY JAIL", na=False), "report_location"] = "Macomb County Jail"
macomb_q5_source.loc[_landmark_upper.str.contains("MACOMB CORRECTIONAL FACILITY", na=False), "report_location"] = "Macomb Correctional Facility"
_other_location = (
    macomb_q5_source["report_location"].eq("")
    | _landmark_upper.str.contains(r"\bDETROIT\b", na=False)
)
macomb_q5_source.loc[_other_location, "report_location"] = "Missing/Unspecified/Other"
macomb_q5_location_summary = (
    macomb_q5_source.groupby("report_location", as_index=False)
    .agg(arrest_records=("report_location", "size"))
    .sort_values(["arrest_records", "report_location"], ascending=[True, True])
)
if int(macomb_q5_location_summary["arrest_records"].sum()) != len(macomb_q5_source):
    raise RuntimeError("Question 5 locations do not reconcile to the arrest records.")
fig, ax = plt.subplots(figsize=(10, 6.5))
_location_colors = [
    "#D89B4A" if location == "Macomb County Jail" else "#8B5E83" if location == "Macomb Correctional Facility" else "#B8C4CE"
    for location in macomb_q5_location_summary["report_location"]
]
ax.barh(macomb_q5_location_summary["report_location"], macomb_q5_location_summary["arrest_records"], color=_location_colors)
ax.set_title("ICE arrest records by recorded location in Macomb County")
ax.set_xlabel("Arrest records")
ax.set_ylabel("")
ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.grid(True, axis="x", alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
macomb_q5_figure = save_macomb_figure(fig, MACOMB_Q5_FIGURE_PATH)

# %%
# Record the completed Question 5 narrative.
macomb_q5_records = int(macomb_q5_monthly["total_arrest_records"].sum())
macomb_q5_people = macomb_q5_source["unique_identifier"].nunique()
macomb_q5_macomb_records = int(macomb_q5_source["q5_jail_group"].eq("Macomb County Jail").sum())
macomb_q5_macomb_people = macomb_q5_source.loc[macomb_q5_source["q5_jail_group"].eq("Macomb County Jail"), "unique_identifier"].nunique()
macomb_q5_macomb_correctional_records = int(macomb_q5_source["q5_jail_group"].eq("Macomb Correctional Facility").sum())
macomb_q5_neither_records = int(macomb_q5_source["q5_jail_group"].eq("Neither named facility").sum())
_q5_neither = macomb_q5_source["q5_jail_group"].eq("Neither named facility")
macomb_q5_different_facility_records = int((_q5_neither & _named_facility_reference).sum())
macomb_q5_custodial_records = int(
    (_q5_neither & ~_named_facility_reference & _method.eq("CUSTODIAL ARREST")).sum()
)
macomb_q5_no_reference_records = int(
    (_q5_neither & ~_named_facility_reference & ~_method.eq("CUSTODIAL ARREST")).sum()
)
macomb_q5_different_facility_sentence = (
    f"{macomb_q5_different_facility_records:,} records name a different local facility."
    if macomb_q5_different_facility_records
    else ""
)
macomb_q5_macomb_share = 100 * macomb_q5_macomb_records / macomb_q5_records if macomb_q5_records else float("nan")
macomb_report_sections['question_5'] = render_markdown_template('macomb-question-5', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
display_macomb_report_section(
    macomb_report_sections["question_5"], macomb_q5_figure, MACOMB_Q5_FIGURE_PATH,
)

# %%
# Review each recorded landmark and its mapping to the Section 5 chart.
macomb_q5_landmark_review = macomb_q5_source.assign(
    arrest_landmark=(macomb_q5_source["arrest_landmark"].fillna("").astype(str).str.strip().replace("", "Missing/Unspecified/Other")),
    arrest_method_review=(macomb_q5_source["arrest_method"].fillna("").astype(str).str.strip().replace("", "Missing/Unspecified/Other")),
).groupby("arrest_landmark", as_index=False).agg(
    arrest_records=("arrest_landmark", "size"),
    chart_locations=("report_location", lambda values: ", ".join(sorted(values.unique()))),
    facility_classification=("q5_jail_group", "first"),
    apprehension_methods=("arrest_method_review", lambda values: "; ".join(f"{method}: {count:,}" for method, count in values.value_counts().items())),
).sort_values(["arrest_records", "arrest_landmark"], ascending=[False, True]).reset_index(drop=True)
display(macomb_q5_landmark_review)

# %% [markdown] tags=["markdown-template:macomb-question-6", "report_internal"]
# ## 6. What happens to people detained by ICE in Macomb County?
#
# ICE data contains **{macomb_q6_journey_records:,} Macomb County arrest journeys involving {macomb_q6_people:,} individuals**. {macomb_q6_detainer:,} journeys begin in the Macomb County Jail.
#
# The diagram follows up to three later linked ICE detention stints and then a final recorded dispositionm, shown as an exit if and where their journey ends.  **{macomb_q6_stay1:,} journeys** have at least one qualifying ICE stay after the arrest.
#
# <!-- macomb-figure:macomb_arrest_detention_journeys_sankey.png -->
#
# The data sheet `macomb_arrests` contains one row per accepted arrest journey, including the starting location, detainer relationship, intermediate locations, and final outcome. The data sheet `macomb_detention_stints` contains the linked facility stints and transfers.

# %%
# Question 6: build one journey per accepted Macomb County arrest.
# Multiple arrests for the same person remain multiple journeys.
macomb_q6_arrests = macomb_q4_arrests.copy().reset_index(drop=True)
# Reuse the exact stable journey IDs created by get_arrest_journeys.
_q6_journey_id_by_source = (
    macomb_journeys[["journey_id", "person_id", "file_original_arrest", "sheet_original_arrest", "row_original_arrest"]]
    .drop_duplicates()
    .set_index(["person_id", "file_original_arrest", "sheet_original_arrest", "row_original_arrest"])["journey_id"]
    .to_dict()
)
macomb_q6_arrests["journey_id"] = [
    _q6_journey_id_by_source.get((r.unique_identifier, r.file_original, r.sheet_original, r.row_original))
    for r in macomb_q6_arrests.itertuples(index=False)
]
macomb_q6_arrests = macomb_q6_arrests.loc[macomb_q6_arrests["journey_id"].notna()].copy()
if macomb_q6_arrests.empty:
    raise RuntimeError("No Macomb County Question 6 arrests matched the established Macomb journey IDs.")
_landmark = macomb_q6_arrests["arrest_landmark"].fillna("").astype(str).str.upper()
_city = macomb_q6_arrests["arrest_city"].fillna("").astype(str).str.strip()
_detainer = pd.to_numeric(macomb_q6_arrests["detainer_candidate_count"], errors="coerce").fillna(0).gt(0)
macomb_q6_arrests["start_location"] = np.select(
    [_detainer, _landmark.str.contains("MACOMB COUNTY JAIL", na=False), _city.ne("")],
    ["Macomb County Jail — Detainer", "Macomb County Jail — No Detainer", _city],
    default="Unknown",
)
# Keep the raw mutually exclusive location in the data sheet, but group the
# long tail of city labels in the figure so the entry column remains readable.
_special_start_locations = {"Macomb County Jail — Detainer", "Macomb County Jail — No Detainer", "Unknown"}
_city_start_counts = macomb_q6_arrests.loc[
    ~macomb_q6_arrests["start_location"].isin(_special_start_locations), "start_location"
].value_counts()
_macomb_q6_top_start_cities = set(_city_start_counts.head(8).index)
macomb_q6_arrests["start_location_display"] = macomb_q6_arrests["start_location"].where(
    macomb_q6_arrests["start_location"].isin(_special_start_locations)
    | macomb_q6_arrests["start_location"].isin(_macomb_q6_top_start_cities),
    "Other",
)
# Mt. Clemens is the city associated with Macomb County Jail; label city-only
# entries explicitly so they are not mistaken for records at the jail itself.
macomb_q6_arrests.loc[macomb_q6_arrests["start_location_display"].isin(["Mt Clemens", "Mt. Clemens", "Mount Clemens"]), "start_location_display"] += " (Non-Jail)"

# The canonical linked-stint table is the only journey source for both the
# data sheets and the figure. Preserve ungrouped facility identities here.
_macomb_q6_ids = set(macomb_q6_arrests['journey_id'])
macomb_q6_canonical_journeys = macomb_journeys.loc[
    macomb_journeys['journey_id'].isin(_macomb_q6_ids)
].copy()
if macomb_q6_canonical_journeys.loc[macomb_q6_canonical_journeys.stop_order.eq(0), 'journey_id'].nunique() != len(macomb_q6_arrests):
    raise RuntimeError('Canonical journey cohort does not reconcile to the accepted journey arrests.')
macomb_q6_journeys = macomb_q6_arrests.copy()
print(f'Question 6 canonical arrest journeys: {len(macomb_q6_journeys):,}')

# %%
# Question 6 Sankey: use the canonical linked-stint journey structure.
from collections import defaultdict
from textwrap import fill
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle

# Restrict the established long-form journey table to the Macomb County arrest cohort.
# This retains every linked detention stint and the shared endpoint logic.
_macomb_q6_ids = set(macomb_q6_arrests["journey_id"].dropna())
macomb_q6_chart_journeys = macomb_q6_canonical_journeys.copy()
if macomb_q6_chart_journeys.empty:
    raise RuntimeError("No established Macomb journeys matched the Macomb County Question 6 arrest cohort.")

# Replace the apprehension labels and explicitly group the long tail before
# summarizing. This keeps both Macomb County Jail categories visible even when
# one falls below the ordinary top-five cutoff.
_q6_start_by_journey = macomb_q6_arrests.set_index("journey_id")["start_location_display"].to_dict()
_q6_apprehensions = macomb_q6_chart_journeys["event_type"].eq("apprehension")
macomb_q6_chart_journeys.loc[_q6_apprehensions, "location"] = macomb_q6_chart_journeys.loc[_q6_apprehensions, "journey_id"].map(_q6_start_by_journey)
macomb_q6_chart_journeys.loc[_q6_apprehensions, "facility_code"] = None

_q6_special_entries = {"Macomb County Jail — Detainer", "Macomb County Jail — No Detainer", "Unknown"}
_q6_top_cities = set(macomb_q6_arrests.loc[~macomb_q6_arrests["start_location"].isin(_q6_special_entries), "start_location"].value_counts().head(8).index)
for idx in macomb_q6_chart_journeys.index[_q6_apprehensions]:
    value = macomb_q6_chart_journeys.at[idx, "location"]
    if value in _q6_special_entries:
        label = value if value == "Unknown" else f"{value} (MI)"
    elif value.removesuffix(" (Non-Jail)") in _q6_top_cities:
        label = f"{value} (MI)"
    else:
        label = "Other (MI)"
    macomb_q6_chart_journeys.at[idx, "location"] = label

_q6_detentions = macomb_q6_chart_journeys["event_type"].eq("detention")
_q6_detention_rows = macomb_q6_chart_journeys.loc[_q6_detentions].copy()
def _q6_state_label(value):
    value = str(value).strip().upper() if pd.notna(value) else ""
    return "MI" if value in {"MI", "MICHIGAN"} else "Out-of-State" if value else "Unknown"
_q6_detention_rows["_state_label"] = _q6_detention_rows["state"].map(_q6_state_label)
_q6_detention_rows["_facility_key"] = list(zip(_q6_detention_rows["stop_order"], _q6_detention_rows["location"], _q6_detention_rows["facility_code"].fillna("")))
_q6_top_facilities = set()
for _stage, _stage_rows in _q6_detention_rows.groupby("stop_order"):
    _counts = _stage_rows.groupby(["location", "facility_code"], dropna=False).size().sort_values(ascending=False).head(5)
    _q6_top_facilities.update((_stage, location, code if pd.notna(code) else "") for (location, code), _ in _counts.items())
for idx, row in _q6_detention_rows.iterrows():
    key = (row.stop_order, row.location, row.facility_code if pd.notna(row.facility_code) else "")
    state_label = row["_state_label"]
    if key in _q6_top_facilities:
        macomb_q6_chart_journeys.at[idx, "location"] = f"{row.location} ({state_label})"
    else:
        macomb_q6_chart_journeys.at[idx, "location"] = f"Other ({state_label})"
        macomb_q6_chart_journeys.at[idx, "facility_code"] = None

# The labels above already perform the desired grouping; a high helper cutoff
# prevents it from replacing those explicit Other (MI)/(Out-of-State) labels.
macomb_q6_flows = summarize_journey_flows(macomb_q6_chart_journeys, max_stops=3, top_n=100)

# Preserve the exact figure stages, including endpoints at each stage, for
# independent spreadsheet reconstruction of every Sankey band.
from deportation.cafe_tables import canonical_journey_labels
macomb_q6_stage_labels = canonical_journey_labels(macomb_q6_chart_journeys, macomb_q6_flows)


node_info, incoming, outgoing = {}, defaultdict(int), defaultdict(int)
for edge in macomb_q6_flows.itertuples(index=False):
    src, dst = (edge.source_stage, edge.source_key), (edge.target_stage, edge.target_key)
    node_info[src] = (edge.source_label, edge.source_type)
    node_info[dst] = (edge.target_label, edge.target_type)
    outgoing[src] += edge.journeys
    incoming[dst] += edge.journeys
stages = sorted({stage for stage, _ in node_info})
weights = {node: max(incoming[node], outgoing[node]) for node in node_info}
stage_nodes = {
    stage: sorted([node for node in node_info if node[0] == stage],
                  key=lambda node: (node_info[node][1] == "endpoint", -weights[node], node[1]))
    for stage in stages
}
total = macomb_q6_chart_journeys.loc[macomb_q6_chart_journeys.stop_order.eq(0), "journey_id"].nunique()
counts_per_inch = max(total, 1) / 6
gap = counts_per_inch * .18
labels = {node: fill(node_info[node][0], 26) + f"\n{weights[node]:,} journeys" for node in node_info}
slots = {node: max(weights[node], len(labels[node].splitlines()) * .19 * counts_per_inch) for node in node_info}
height = max(sum(slots[node] for node in nodes) + gap * (len(nodes) - 1) for nodes in stage_nodes.values())
positions = {}
for stage, nodes in stage_nodes.items():
    y = height
    for node in nodes:
        y -= slots[node]
        positions[node] = (stage, y + (slots[node] - weights[node]) / 2)
        y -= gap

fig, ax = plt.subplots(figsize=(24, height / counts_per_inch + 3))
colors = {"apprehension": "#315A7D", "detention": "#428C99", "endpoint": "#8B8178"}
source_used, target_used = defaultdict(float), defaultdict(float)
node_width = .025
for edge in macomb_q6_flows.itertuples(index=False):
    src, dst = (edge.source_stage, edge.source_key), (edge.target_stage, edge.target_key)
    sx, sy = positions[src]; tx, ty = positions[dst]
    sy += source_used[src]; ty += target_used[dst]
    source_used[src] += edge.journeys; target_used[dst] += edge.journeys
    sx += node_width; mid = (sx + tx) / 2; w = edge.journeys
    vertices = [(sx, sy), (mid, sy), (mid, ty), (tx, ty), (tx, ty+w), (mid, ty+w), (mid, sy+w), (sx, sy+w), (sx, sy)]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=colors[node_info[dst][1]], alpha=.22, edgecolor="none"))
for node, (x, y) in positions.items():
    label, kind = node_info[node]
    ax.add_patch(Rectangle((x, y), node_width, weights[node], color=colors[kind]))
    ax.text(x + node_width + .015, y + weights[node] / 2, labels[node], fontsize=10, va="center", ha="left", color="#253443", bbox=dict(facecolor="white", alpha=.88, edgecolor="none", pad=1.5))
for stage in stages:
    title = "Entry location" if stage == 0 else ("Remaining records / outcome" if stage > 3 else f"Detention stint {stage} / outcome")
    ax.text(stage, height + gap * 1.1, title, fontsize=12, fontweight="bold")
ax.set_xlim(-.05, max(stages) + .95); ax.set_ylim(-gap, height + gap * 2); ax.axis("off")
fig.suptitle("Macomb County arrest-to-ICE-detention journeys", fontsize=18, x=.06, ha="left")
fig.text(.06, .015, "Width = arrest journeys. Macomb County Jail entry categories take priority; less-common locations are grouped as Other. Gray nodes are recorded outcomes.", fontsize=11)
fig.subplots_adjust(left=.05, right=.99, top=.89, bottom=.09)
macomb_q6_figure = save_macomb_figure(fig, MACOMB_Q6_JOURNEY_FIGURE_PATH)

# %%
# Add the completed Question 6 journey narrative.
macomb_q6_people = macomb_q6_journeys["unique_identifier"].dropna().nunique()
macomb_q6_stay1 = macomb_q6_chart_journeys.loc[
    macomb_q6_chart_journeys["event_type"].eq("detention") & macomb_q6_chart_journeys["stop_order"].eq(1), "journey_id"
].nunique()
macomb_q6_detainer = macomb_q6_journeys["start_location"].eq("Macomb County Jail — Detainer").sum()
macomb_q6_journey_records = len(macomb_q6_journeys)
macomb_q6_report = render_markdown_template('macomb-question-6', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
macomb_report_sections["question_6"] = macomb_q6_report
display_macomb_report_section(
    macomb_q6_report, macomb_q6_figure, MACOMB_Q6_JOURNEY_FIGURE_PATH,
)

# %%
# Four self-contained event tables support the complete Macomb County report.
from deportation.cafe_tables import (
    build_detainer_requests, build_arrests, build_stints, build_matches,
)
# Keep all available dates for candidate matching; restrict requests only when
# building the reporting-window request sheet. Missing person IDs remain there.
macomb_handoff_detainers = query("""
    SELECT * FROM detainers
    WHERE detention_facility_code = 'MACCOMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
""", con=con)
# Shared field contracts document the common source data and export structure.
from deportation.locality_tables import build_locality_table_specs

macomb_handoff_tables = {}
macomb_handoff_table_specs = build_locality_table_specs(
    table_prefix='macomb',
    locality_name='Macomb',
    county_name='Macomb County',
    jail_name='Macomb County Jail',
)

(macomb_handoff_tables['macomb_detainer_requests'], macomb_handoff_table_specs['macomb_detainer_requests']) = build_detainer_requests(
    macomb_handoff_detainers, MACOMB_START_DATE, MACOMB_END_DATE, table=macomb_handoff_table_specs['macomb_detainer_requests'], return_table=True,
)
(macomb_handoff_tables['macomb_arrests'], macomb_handoff_table_specs['macomb_arrests']) = build_arrests(
    macomb_q5_source, macomb_q6_arrests, macomb_q6_stage_labels, macomb_q6_canonical_journeys, table=macomb_handoff_table_specs['macomb_arrests'], return_table=True,
)
(macomb_handoff_tables['macomb_detention_stints'], macomb_handoff_table_specs['macomb_detention_stints']) = build_stints(
    macomb_q6_canonical_journeys, macomb_handoff_tables['macomb_arrests'], table=macomb_handoff_table_specs['macomb_detention_stints'], return_table=True,
)
(macomb_handoff_tables['macomb_arrest_detainer_matches'], macomb_handoff_table_specs['macomb_arrest_detainer_matches']) = build_matches(
    macomb_handoff_tables['macomb_arrests'], macomb_handoff_detainers,
    facility_label='Macomb County Jail',
    table=macomb_handoff_table_specs['macomb_arrest_detainer_matches'], return_table=True,
)

# Reconcile the exported event rows to every primary report aggregation.
_handoff_requests = macomb_handoff_tables['macomb_detainer_requests']
_handoff_arrests = macomb_handoff_tables['macomb_arrests']
assert len(_handoff_requests) == macomb_q1_requests
assert len(_handoff_arrests) == len(macomb_q4_arrests)
assert _handoff_arrests.journey_status.eq('Included').sum() == len(macomb_q6_journeys)
_handoff_monthly = _handoff_requests.groupby('detainer_prepare_month').size()
assert _handoff_monthly.reindex(macomb_q1_monthly.month.dt.strftime('%Y-%m'), fill_value=0).tolist() == macomb_q1_monthly.request_count.tolist()
_handoff_groups = _handoff_requests.groupby('disposition_group').size()
assert _handoff_groups.reindex(macomb_q2_report_groups.report_group, fill_value=0).tolist() == macomb_q2_report_groups.request_count.tolist()
_handoff_criminality = _handoff_requests.loc[_handoff_requests.detainer_lift_reason.eq('Booked into Detention')].groupby(['detainer_prepare_month', 'criminality_group']).size()
_q3_index = pd.MultiIndex.from_arrays([macomb_q3_monthly.month.dt.strftime('%Y-%m'), macomb_q3_monthly.criminality])
assert _handoff_criminality.reindex(_q3_index, fill_value=0).tolist() == macomb_q3_monthly.request_count.tolist()
_handoff_arrest_monthly = _handoff_arrests.groupby('apprehension_month').size()
assert _handoff_arrest_monthly.reindex(pd.to_datetime(macomb_q4_monthly.month).dt.strftime('%Y-%m'), fill_value=0).tolist() == macomb_q4_monthly.arrest_records.tolist()
_handoff_settings = _handoff_arrests.groupby(['apprehension_month', 'arrest_setting']).size()
_q5_index = pd.MultiIndex.from_arrays([macomb_q5_long.month.dt.strftime('%Y-%m'), macomb_q5_long.q5_jail_group])
assert _handoff_settings.reindex(_q5_index, fill_value=0).tolist() == macomb_q5_long.arrest_records.tolist()

# Preview each data sheet before exporting. The full event rows are retained.
for _sheet_name, _sheet in macomb_handoff_tables.items():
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

_example_frame = macomb_handoff_tables["macomb_detainer_requests"][[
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
# **What period does the report cover?** The report covers {MACOMB_REPORTING_PERIOD}. The end date is the last day of the latest complete month with Macomb County Jail detainer data; the window is based on detainer preparation dates.
#
# **How did we identify Macomb County Jail detainer requests?** The analysis selects detainer records with facility code `MACCOMI`, whose  label is `MACOMB CO.MT.CLEMENS,MI.` and city is `MT. CLEMENS`. It excludes `MIMACOM`, separately labeled `MACOMB CORRECTIONAL FACILITY` in New Haven. The [Macomb County Sheriff's Office contact page](https://www.macombgov.org/node/60/location/macomb-county-sheriffs-office) and [2025 annual report](https://www.macombgov.org/sites/default/files/files/2026-05/MCSOAnnualReport2025.pdf) identify the county jail at the Mt. Clemens address.
#
# TODO should we really exclude cities that cross counties?
# **How were Macomb County arrest incidents assigned to the county?** Arrests are assigned using the apprehension city, the Missouri Census Data Center's 2020 U.S. place-to-county crosswalk (available through its [geographic reference page](https://census.missouri.edu/geography/reference/)), and project-maintained Michigan aliases. The Michigan alias reference used for this report is included as `mi_place_aliases.csv` in the Macomb report export; the full crosswalk remains available in the project repository at `data/geography/us_place_to_county_2020_mcdc.csv`. Review `apprehension_city_common_case`, `county_status`, `candidate_counties`, `match_type`, `duplicate_drop_row`, and source coordinates in `macomb_arrests`. The [U.S. Census Bureau lists Macomb County's FIPS code as 26099](https://www.census.gov/quickfacts/fact/table/macombcountymichigan/TAW120222).
#
# **Why are the county arrest and named-facility counts different?** The county arrest cohort is assigned using the recorded apprehension city and geographic references. The named-facility count is separate and requires the recorded arrest landmark to name Macomb County Jail or Macomb Correctional Facility. The latter is a Michigan state prison. Records naming neither facility can still be part of the Macomb County city-based arrest cohort.
#
# **What do detainer dispositions establish?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes `Detainer Lift Reason` as the “reason detainer lifted.” The field records ICE's disposition; DDP cautions that it does not by itself establish local agency policy or action.
#
# - **`Booked into Detention`** — {macomb_q2_booked_count:,} requests. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say this indicates ICE took custody of the person subject to the detainer.
# - **`Detainer Declined by LEA`** — {macomb_q2_declined_count:,} requests. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say this indicates the local agency did not comply with the detainer.
# - **`Missing / Unspecified`** — {macomb_q2_missing_count:,} requests have a blank reason. The [DDP FAQ](https://deportationdata.org/docs/ice.html) notes that a blank may mean the person remains in criminal custody, the detainer was not honored, or ICE has not yet updated the record.
# - **`Other`** — {macomb_q2_other_count:,} requests with these exact source labels:
# {macomb_q2_other_reason_bullets}
#   - The DDP codebook gives “ICE decided not to pursue the case” as an example of another reason a detainer may be lifted. It does not define each `Other` source label separately.
#
# Candidate arrest-detainer overlaps use recorded person identifiers and dates; they show association and timing, not that a detainer caused an arrest or that a county action enabled it. The exact disposition remains in `detainer_lift_reason` in `macomb_detainer_requests` and `macomb_arrest_detainer_matches`.
#
# **How are requests, people, and duplicates counted?** There are **{macomb_q1_missing_identifier_count:,} retained requests without a person identifier** in the reporting period. Request totals count retained request records; person totals count distinct nonblank `unique_identifier` values, and one person may have multiple requests or appear in multiple months. Source rows marked by `duplicate_drop_row` are excluded; a disposition literally labeled `Duplicate` is an ICE-recorded outcome and is separate from the source duplicate flag.
#
# **What does the criminality classification show?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes the three source categories recorded in `detainer_prepared_criminality`:
#
# - **`1 Convicted Criminal`** — “at least one criminal conviction.”
# - **`2 Pending Criminal Charges`** — no conviction and “at least one criminal charge.”
# - **`3 Other Immigration Violator`** — “no charges or convictions.”
# - **`Missing / Unknown`** — this report's group for blank values or values outside the three recognized source labels.
#
# These are ICE-recorded classifications at detainer preparation, not independent findings by this report. Counts describe recorded classifications among requests with a recorded `Booked into Detention` outcome; they do not establish why a request was honored or whether a charge led to detention. Review `detainer_prepared_criminality` and `criminality_group` in `macomb_detainer_requests`.
#
# **How were facility locations identified in the arrest-location chart?** The analysis labels a record Macomb County Jail when `event_landmark` contains `MACOMB COUNTY JAIL`, and Macomb Correctional Facility when it contains `MACOMB CORRECTIONAL FACILITY`. Records naming neither are grouped as `Neither named facility`; they can still belong to the city-based Macomb County arrest cohort. Macomb Correctional Facility is a state prison, not a jail. Review `event_landmark` and `arrest_setting` in `macomb_arrests`.
#
# **How were arrest-to-detention journeys identified, and what do they show?** Arrests are linked to stays within the source matching window described in the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays). A stay is a continuous detention episode that may contain multiple facility stints; a journey follows one accepted county arrest into its linked stay and stints. Journey IDs require a person identifier and source-row coordinates, so arrests missing those fields are excluded from journey construction; a journey may end at apprehension when no stay is linked, and some stays have no successfully matched arrest. Booking can precede the recorded apprehension. Ties or missing event times make event order uncertain, and those sequences are excluded from the chart; source-flagged duplicates are excluded but repeated visits to a facility remain. Later facilities may be outside Macomb County. Journey outcomes use a hierarchy of recorded departure, open detention record, recorded release or transfer, and `Unknown` when the fields do not support a clearer label. The charts show recorded administrative sequences, not proof that a detainer or local agency caused an arrest, detention, transfer, release, or departure. Review `macomb_arrests` and `macomb_detention_stints`, including source coordinates, facility codes, and timestamps.
#
# **How can I check the source records behind a classification?** The companion data sheets retain relevant original fields and source file, sheet, and row coordinates. Use `macomb_detainer_requests` for facility selection and dispositions, `macomb_arrests` for county and jail classification, and `macomb_arrest_detainer_matches` for candidate arrest-detainer comparisons. The notebook records the facility and geographic references used for these choices.

# %%
# All six Macomb County questions have completed report entries by this point.
macomb_report_pending_sections = OrderedDict()
for key, section in macomb_report_pending_sections.items():
    macomb_report_sections.setdefault(key, section)

expected_macomb_report_keys = [f'question_{number}' for number in range(1, 7)]
missing_macomb_report_keys = [key for key in expected_macomb_report_keys if key not in macomb_report_sections]
if missing_macomb_report_keys:
    raise RuntimeError(f'Missing Macomb County report sections: {missing_macomb_report_keys}')
macomb_report_faq = render_markdown_template('macomb-faq', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
macomb_report_data_tables = [
    '## Data Tables',
    '',
    'The analysis is accompanied by four data sheets. Each has one row per event or candidate match at the grain described below. The paired documentation files provide the meaning of every field and how the field was derived. Names are shown without file extensions so they can be used as spreadsheet or document names.',
    '',
]
for _table_name, _table_spec in macomb_handoff_table_specs.items():
    macomb_report_data_tables.extend([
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
    ])
macomb_report_data_tables = '\n'.join(macomb_report_data_tables).rstrip()

# %%
display(Markdown(macomb_report_faq))

# %% [markdown]
# # Data Tables

# %%
# Copy the project-maintained Michigan aliases alongside the report outputs so
# readers can review the exact local reference data used for place matching.
MACOMB_ALIAS_EXPORT_PATH = MACOMB_ANALYSIS_DIR / Path(REFERENCE_FILES['michigan_place_aliases']).name
shutil.copy2(REFERENCE_FILES['michigan_place_aliases'], MACOMB_ALIAS_EXPORT_PATH)
print(f'Copied Michigan place aliases to {MACOMB_ALIAS_EXPORT_PATH}')

# Export the validated, previewed sheets. Dates use ISO notation and source
# timestamp timezone offsets remain available in date-time columns.
for _sheet_name, _sheet in macomb_handoff_tables.items():
    if _sheet_name in macomb_handoff_table_specs:
        macomb_handoff_table_specs[_sheet_name].to_csv(_sheet, MACOMB_HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    else:
        _sheet.to_csv(MACOMB_HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    print(f'Wrote {MACOMB_HANDOFF_PATHS[_sheet_name]}')

# Validate handoff outputs after creating the tables in this cell. Figure files
# are produced earlier in the notebook; table files are produced here.
for required_path in [*MACOMB_HANDOFF_PATHS.values(), MACOMB_ALIAS_EXPORT_PATH, MACOMB_Q1_FIGURE_PATH, MACOMB_Q2_FIGURE_PATH, MACOMB_Q3_FIGURE_PATH, MACOMB_Q4_FIGURE_PATH, MACOMB_Q5_FIGURE_PATH, MACOMB_Q6_JOURNEY_FIGURE_PATH]:
    if not required_path.is_file():
        raise FileNotFoundError(f'Missing Macomb County handoff artifact: {required_path}')


# The first production table owns separate definition and derivation documents.
import subprocess

_pandoc = shutil.which("pandoc")
if _pandoc is None:
    raise RuntimeError("Pandoc is required to generate per-table DOCX documentation.")
for _table_name, _table_spec in macomb_handoff_table_specs.items():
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
        _table_md_path = MACOMB_TABLE_DOCS_DIR / f"{_table_name}_{_variant_name}.md"
        _table_docx_path = MACOMB_TABLE_DOCS_DIR / f"{_table_name}_{_variant_name}.docx"
        _table_markdown = (
            f"# {_table_spec.name}: {_variant_title}\n\n"
            f"{_table_spec.description}\n\n"
            + _table_spec.docs_to_output(template=_variant_template)
            + "\n"
        )
        _table_md_path.write_text(_table_markdown, encoding="utf-8")
        subprocess.run(
            [_pandoc, _table_md_path.name, "-o", _table_docx_path.name, "-f", "markdown-implicit_figures"],
            check=True, cwd=str(MACOMB_TABLE_DOCS_DIR),
        )
        print(f"Wrote {_table_md_path}")
        print(f"Wrote {_table_docx_path}")

# %%
display(Markdown(macomb_report_data_tables))

# %% [markdown] tags=["report_internal"]
# # Internal: Report final output

# %%
from deportation.macomb_report_export import write_macomb_report

MACOMB_REPORT_PATH, MACOMB_REPORT_DOCX_PATH = write_macomb_report(
    REPORT_TEMPLATE_NOTEBOOK_PATH, MACOMB_ANALYSIS_DIR,
)
print(f'Wrote {MACOMB_REPORT_PATH}')
print(f'Wrote {MACOMB_REPORT_DOCX_PATH}')
