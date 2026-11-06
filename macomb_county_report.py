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

# %% [markdown]
# # Macomb County Report
#
# This standalone notebook prepares shared Macomb arrest/journey data, performs the Macomb County analyses, and generates the Macomb County report and companion artifacts.
#
# ## County mapping assumptions for local review
#
# - Detainer requests use source facility code `MACCOMI`, whose source label is `MACOMB CO.MT.CLEMENS,MI.` and source city is `MT. CLEMENS`. The code is selected from those source fields and the county jail location; it should be checked by someone familiar with Macomb County. `MIMACOM` is separately labeled `MACOMB CORRECTIONAL FACILITY` in New Haven and is not included as the county jail.
# - The exact arrest landmark used for jail-specific evidence is `MACOMB COUNTY JAIL, MT. CLEMENS, MI`. Other Mount Clemens and Macomb-related labels remain separate. The [official county contact page](https://www.macombgov.org/node/60/location/macomb-county-sheriffs-office) lists the Sheriff’s Office at 43565 Elizabeth Road in Mt. Clemens; the [Sheriff’s Office 2025 annual report](https://www.macombgov.org/sites/default/files/files/2026-05/MCSOAnnualReport2025.pdf) identifies the Macomb County Jail at that address.
# - The county-based arrest cohort uses county FIPS `26099` and the existing city-to-county crosswalk, alias, ambiguity, and duplicate rules. These city-name assignments are not address-level geocoding. The [U.S. Census Bureau lists Macomb County's FIPS code as 26099](https://www.census.gov/quickfacts/fact/table/macombcountymichigan/TAW120222).
# - The reporting window starts January 1, 2025 and ends at the last day of the latest complete month with Macomb detainer data.
#
# These facility-code and landmark choices are surfaced here for review and confirmation by a Macomb County reviewer.
#

# %% [markdown]
# ## Setup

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
import sys
import warnings
from pathlib import Path
from typing import Optional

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


# %% [markdown]
# ## 1. Dataset Inventory & Verification
#
# High-level summary of the five core tables: row counts, unique individuals (`unique_identifier`), date ranges, and on-disk file sizes.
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


# %% [markdown]
# ### Geographic reference files
#
# These reference files support place-to-county classification for arrest cities. The MCDC crosswalk is the primary joinable table; the Census Gazetteer files provide a national place and county reference for validation. The local alias table records spelling, abbreviation, and township variants that need explicit handling.
#
# - `../data/geography/us_place_to_county_2020_mcdc.csv` — Missouri Census Data Center 2020 place-to-county crosswalk; fields include state abbreviation, place name, place FIPS, county FIPS, population, and percent of place in county.
# - `../data/geography/census_gazetteer_2025/2025_gaz_place_26.txt` — 2025 Census Gazetteer places for Michigan.
# - `../data/geography/census_gazetteer_2025/2025_gaz_counties_26.txt` — 2025 Census Gazetteer counties for Michigan.
# - `../data/geography/mi_place_aliases.csv` — project-maintained Michigan aliases and township labels; `match_type` distinguishes Census-place aliases from township or unincorporated labels.
#
# The crosswalk covers incorporated Census places and some CDPs, but township, facility, and landmark labels require aliases or separate treatment.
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

# %% [markdown]
# ### Most serious conviction codebook
#
# The local TSV is a tab-separated crosswalk for `most_serious_conviction_code` values. It supplies the crime category, NCIC charge category, charge label, parameters, and default ICE criminal offense level. The source file is `../data/ice_criminal_offense_levels_business_rules.tsv`.

# %%
# Load and preview the locally converted ICE offense-code crosswalk.
offense_codebook_path = os.path.join(BASE_DIR, 'data', 'ice_criminal_offense_levels_business_rules.tsv')
offense_codebook = pd.read_csv(offense_codebook_path, sep='\t', dtype=str).fillna('')
offense_codebook.columns = [column.strip() for column in offense_codebook.columns]
display(offense_codebook.head(10))
print(f'{len(offense_codebook):,} offense-code rows loaded from {offense_codebook_path}')

# %%
# Join a bounded sample of detention stays to inspect available code labels.
stay_codes = query("""
    SELECT most_serious_conviction_code, COUNT(*) AS stay_records
    FROM detention_stays
    WHERE most_serious_conviction_code IS NOT NULL
    GROUP BY 1
    ORDER BY stay_records DESC
    LIMIT 10
""", con=con)
stay_codes['most_serious_conviction_code'] = stay_codes['most_serious_conviction_code'].astype(str).str.strip()
offense_codebook['Crime Code'] = offense_codebook['Crime Code'].astype(str).str.strip()
numeric_code = offense_codebook['Crime Code'].str.fullmatch(r'\d+')
offense_codebook.loc[numeric_code, 'Crime Code'] = offense_codebook.loc[numeric_code, 'Crime Code'].str.zfill(4)
codebook_preview = stay_codes.merge(
    offense_codebook,
    left_on='most_serious_conviction_code',
    right_on='Crime Code',
    how='left',
)
display(codebook_preview)

# %% [markdown]
# ## Shared Macomb County cohort and journeys
#
# The opening cells select Michigan arrest records by `apprehension_city_common_case` using the Missouri Census Data Center crosswalk and the project alias table. County candidates are counted **before** selecting Macomb (`county_fips = '26099'`). Cities matching multiple counties are excluded and shown in full below.
#
# - **Arrest cohort:** `macomb_arrests` is a pandas DataFrame of accepted source arrests, excluding ambiguous county assignments and source-flagged duplicate rows. No landmark fallback is applied; a shared label such as `ERO STREET ARREST` cannot expand the cohort.
# - **Transfer pipeline:** the exact source arrests in this DataFrame are followed through linked stays and stints. Downstream detention facilities may be outside Macomb County.
# - **Detainers:** requests are a separate dataset, selected using Macomb facility identifiers and names in the Detainers subsection. They do not use the arrest cohort.
#
# Township aliases retain `match_type = 'township_or_unincorporated'`. They support county assignment but are not incorporated Census places. These are name-based assignments using 2020 reference geography, not exact arrest-address geocoding. Missing or unmatched cities are outside this cohort.

# %%
from deportation.locality_reports import Locality, get_locality_arrest_cohort

# Shared arrest-date controls apply to the cohort, exclusions table, and journeys.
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


# %% [markdown]
# ### Macomb County arrest-linked journeys
#
# The cells below use the exact source rows in `macomb_arrests`, then fetch their linked detention stays and stints. DuckDB reads the large Parquet files; the selected journeys are returned as a pandas DataFrame. A **journey** is one source arrest and its linked detention stay; one person may have multiple journeys.
#
# `macomb_journeys` retains every recorded stint, source ID, facility code, and timestamp.
#
# Links come from the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays): arrests are matched within a window around stay entry. Apprehension is displayed as stage 0, but booking can precede the recorded arrest. Stints are ordered by entry time; ties or missing times are flagged, with deterministic ordering for inspection. The chart excludes those uncertain sequences by default. Source duplicate flags are applied; repeated visits to the same facility are retained.
#
# **Scope:** only stays linked to the accepted, unambiguous Macomb arrest cohort above. County-ambiguous records remain excluded even if they share a landmark with an accepted arrest.
#
# A **stay** is a continuous detention episode. It may contain one or more facility-level **stints**. A **journey** is the analysis record anchored to one arrest: it starts with the apprehension and follows that arrest into its linked stay and stints. A journey can end at apprehension when no stay is linked, and a person can have multiple journeys. Some stays may exist without a successfully matched arrest.
#
# Journey IDs require the person identifier and source-row coordinates. The analysis reports and excludes source arrest rows missing those fields rather than fabricating an identifier; the underlying source records remain available in the joined data.
#

# %%
from deportation import summarize_journey_flows, summarize_journey_routes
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



# %% [markdown]
# ### Macomb County Analysis
#
# This section begins a detainer-centered analysis of Macomb County Jail records. It starts on January 1, 2025 and ends at the latest complete month in the detainer source. Request counts and identified-person counts are reported separately because one person can have more than one request.
#
# The source records what ICE entered as the disposition of a request. `Booked into Detention` is used as an operational measure of a request recorded as honored; it is not an independent observation of every action taken by Macomb County. This first pass covers request volume and dispositions. Later questions will compare these records with arrests and detention events without treating a time sequence as proof of causation.

# %% [markdown] tags=["report_internal"]
# #### Setup and reporting window
#
# All Macomb County results begin on January 1, 2025. Because the latest Macomb County Jail detainer record falls in a partial month, the analysis ends on the final day of the preceding month.

# %%
from collections import OrderedDict
from pathlib import Path

MACOMB_START_DATE = pd.Timestamp('2025-01-01')
macomb_source_max_date = pd.to_datetime(
    con.execute("""
        SELECT MAX(CAST(detainer_prepare_date AS DATE))
        FROM detainers
        WHERE detention_facility_code = 'MACCOMI'
    """).fetchone()[0]
)
if pd.isna(macomb_source_max_date):
    raise RuntimeError('No Macomb County Jail detainer preparation dates are available.')
MACOMB_END_DATE = macomb_source_max_date.to_period('M').start_time - pd.Timedelta(days=1)
if MACOMB_END_DATE < MACOMB_START_DATE:
    raise RuntimeError('The Macomb County Jail detainer source has no complete month on or after January 1, 2025.')

MACOMB_ANALYSIS_DIR = OUTPUT_BASE_DIR / 'analysis-macomb'
MACOMB_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
MACOMB_TABLE_DOCS_DIR = MACOMB_ANALYSIS_DIR
MACOMB_TABLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
MACOMB_REPORT_PATH = MACOMB_ANALYSIS_DIR / 'ANALYSIS-MACOMB.md'
MACOMB_Q1_FIGURE_PATH = MACOMB_ANALYSIS_DIR / 'macomb_detainer_requests_by_month.png'
MACOMB_Q2_FIGURE_PATH = MACOMB_ANALYSIS_DIR / 'macomb_detainer_disposition_groups.png'
MACOMB_Q3_FIGURE_PATH = MACOMB_ANALYSIS_DIR / 'macomb_honored_detainers_criminality_by_month.png'
MACOMB_Q4_FIGURE_PATH = MACOMB_ANALYSIS_DIR / 'macomb_county_arrests_by_month.png'
MACOMB_Q5_FIGURE_PATH = MACOMB_ANALYSIS_DIR / 'macomb_local_jail_arrests_by_month.png'
macomb_report_sections = OrderedDict()
macomb_months = pd.date_range(MACOMB_START_DATE, MACOMB_END_DATE, freq='MS')

print(f'Macomb County reporting window: {MACOMB_START_DATE:%Y-%m-%d} through {MACOMB_END_DATE:%Y-%m-%d}')
print(f'Latest Macomb County Jail detainer preparation date: {macomb_source_max_date:%Y-%m-%d}')
print(f'Macomb County output directory: {MACOMB_ANALYSIS_DIR}')
MACOMB_Q6_JOURNEY_FIGURE_PATH = MACOMB_ANALYSIS_DIR / 'macomb_arrest_detention_journeys_sankey.png'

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


# %% [markdown]
# #### 1. How many Macomb County Jail detainer requests are recorded?
#
# The primary measure is the number of deduplicated detainer requests prepared each month. The monthly data sheet retains distinct identified people, requests without a person identifier, and additional within-month requests as audit fields, but those measures are not mixed into the request-volume chart.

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
fig.savefig(MACOMB_Q1_FIGURE_PATH, dpi=180, bbox_inches='tight')
plt.show()
print(f'Wrote {MACOMB_Q1_FIGURE_PATH}')

# %% [markdown] tags=["markdown-template:macomb-question-1", "report_internal"]
# ## 1. How many Macomb County Jail detainer requests are recorded?
#
# From {MACOMB_START_DATE:%B %-d, %Y} through {MACOMB_END_DATE:%B %-d, %Y}, ICE data records **{macomb_q1_requests:,} deduplicated detainer requests** sent to Macomb County Jail. Repeated requests for the same person remain separate requests. The source duplicate flag excludes {macomb_q1_duplicates:,} rows from this total.
#
# The figure shows the monthly request volume.
#
# ![Monthly Macomb County Jail detainer requests](macomb_detainer_requests_by_month.png)
#
# The data sheet `macomb_detainer_requests` contains one row per retained request, including the preparation date and month, person identifier, exact source fields, and duplicate flag.
#
# **Check this answer in the data sheets.** In `macomb_detainer_requests`, count `request_id` to count requests, then group by `detainer_prepare_month` to reproduce the monthly line. Every row is one retained request, including requests with a blank person identifier. Count distinct nonblank `unique_identifier` values only when asking about people. Include all calendar months in the stated reporting period.

# %%
macomb_q1_requests = int(macomb_q1_period['request_count'])
macomb_q1_duplicates = int(macomb_q1_source_audit['duplicate_rows_excluded'])
macomb_report_sections['question_1'] = render_markdown_template('macomb-question-1', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
print(macomb_report_sections['question_1'])

# %% [markdown]
# #### 2. What dispositions were recorded for the requests?
#
# This combines the honored-request and other-disposition questions. `Booked into Detention` is the operational measure of a request that ICE recorded as honored. The report groups the smaller categories as `Other` for presentation, while the monthly data sheet retains every exact source lift reason. Only `Detainer Declined by LEA` explicitly records a declined request.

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
fig.savefig(MACOMB_Q2_FIGURE_PATH, dpi=180, bbox_inches='tight')
plt.show()
print(f'Wrote {MACOMB_Q2_FIGURE_PATH}')

# %% [markdown] tags=["markdown-template:macomb-question-2", "report_internal"]
# ## 2. What dispositions were recorded for the requests?
#
# This analysis treats `Booked into Detention` as the operational measure of a request that ICE recorded as honored. The Deportation Data Project documents the detainer lift-reason field and cautions that it should not be read as direct evidence of a local agency's broader policy or actions; see its [detainer data release documentation](https://deportationdata.org/news/2026-09-08-detainers-release.html). Under that definition, ICE recorded **{macomb_q2_booked_request_count:,} of {macomb_q1_requests:,} requests ({macomb_q2_booked_request_share_pct:.1f}%) as booked into detention**, involving {macomb_q2_booked_identified_people:,} identified people. The remaining {macomb_q2_non_booked_requests:,} requests have another or missing recorded disposition.
#
# {macomb_q2_declined_sentence} The report's `Other` group combines {macomb_q2_other_labels_text} for presentation. It does not imply that those source outcomes have the same meaning or that they were all honored or refused. These are ICE-recorded outcomes, not independent observations of every action taken by Macomb County.
#
# {macomb_q2_table_markdown}
#
# The pie chart uses the same four period-level groups as the table. The exact denominator is {macomb_q1_requests:,} deduplicated requests.
#
# ![Macomb County Jail detainer disposition groups](macomb_detainer_disposition_groups.png)
#
# The data sheet `macomb_detainer_requests` retains each request's exact `detainer_lift_reason` alongside the presentation `disposition_group`, preparation month, person identifier, and duplicate flag. It does not replace smaller source categories with `Other`.
#
# **Check this answer in the data sheets.** In `macomb_detainer_requests`, group by `disposition_group` and count `request_id` to reproduce the period table and chart. Use `detainer_lift_reason` to inspect exact recorded reasons, and add `detainer_prepare_month` to examine change over time. For people, count distinct nonblank `unique_identifier` values within the selected group; do not add monthly person counts to obtain a period total.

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
print(macomb_report_sections['question_2'])

# %% [markdown]
# #### 3. What criminality classifications are recorded for honored detainers?
#
# This question describes the criminality classification ICE recorded when it prepared a detainer that was later recorded as `Booked into Detention`. The unit is a retained detainer request, summarized by the month of detainer preparation. Missing or unrecognized values remain visible as `Missing / Unknown`.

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
fig.savefig(MACOMB_Q3_FIGURE_PATH, dpi=180, bbox_inches='tight')
plt.show()
print(f'Wrote {MACOMB_Q3_FIGURE_PATH}')

# %% [markdown] tags=["markdown-template:macomb-question-3", "report_internal"]
# ## 3. What criminality classifications are recorded for honored detainers?
#
# Among the **{macomb_q3_booked_requests:,} retained requests** that ICE recorded as `Booked into Detention`, the source records the criminality classifications shown below. These are classifications ICE recorded when preparing the detainer; they are not an independent legal finding made by this analysis.
#
# {macomb_q3_table_markdown}
#
# The stacked bar chart shows how the recorded composition changes by detainer preparation month. The data sheet `macomb_detainer_requests` contains the preparation date and month, exact source criminality label, `criminality_group`, and lift reason for every request. `Missing / Unknown` combines blank values and values outside the three documented source labels so that unclassified records remain in the denominator. In total, **{macomb_q3_unknown_requests:,} booked requests ({macomb_q3_unknown_share_pct:.1f}%)** have no recognized criminality classification in this analysis.
#
# ![Monthly criminality classifications among honored detainers](macomb_honored_detainers_criminality_by_month.png)
#
# The chart and counts describe recorded classifications among requests with a recorded booked outcome. They do not establish why a request was honored, whether the underlying charge led to detention, or a causal relationship between criminality and the outcome.
#
# **Check this answer in the data sheets.** Filter `macomb_detainer_requests` to `detainer_lift_reason = Booked into Detention`. Group by `detainer_prepare_month` and `criminality_group` and count `request_id` to reproduce the stacked bars. For the period table, group by `criminality_group` and divide each request count by all requests remaining after the booked-outcome filter. Use the unmodified `detainer_prepared_criminality` to inspect what was grouped as missing or unknown.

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
print(macomb_report_sections['question_3'])

# %%
# Question 4: build the Macomb County arrest cohort and explicit local-jail evidence fields.
# The city-based cohort is the established Macomb methodology. Local-jail evidence
# is a separate, conservative label based on recorded landmark/method fields.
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
# The local-jail subset is reserved for Question 5.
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
fig.savefig(MACOMB_Q4_FIGURE_PATH, dpi=180, bbox_inches="tight")
plt.show()
print(f"Wrote {MACOMB_Q4_FIGURE_PATH}")

# Keep the local-jail comparison chart as a Question 5 handoff artifact.
fig, ax = plt.subplots(figsize=(12, 5.5))
ax.bar(x, _macomb_q4_plot["local_jail_evidence_records"], color="#D89B4A", width=0.72)
ax.set_title("ICE arrest records with explicit local-jail evidence by month")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.set_xticks(x)
ax.set_xticklabels([month.strftime("%b\n%Y") for month in _macomb_q4_plot["month"]], rotation=0)
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(MACOMB_Q5_FIGURE_PATH, dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"Wrote {MACOMB_Q5_FIGURE_PATH}")

# %% [markdown] tags=["markdown-template:macomb-question-4", "report_internal"]
# ## 4. How many ICE arrests are recorded in Macomb County?
#
# From {MACOMB_START_DATE:%B %-d, %Y} through {MACOMB_END_DATE:%B %-d, %Y}, the established Macomb County city-based cohort contains **{macomb_q4_records:,} arrest records involving {macomb_q4_people:,} identified people**. These are ICE arrest records whose normalized apprehension city was assigned to Macomb County by the reviewed place-to-county method. The data sheet `macomb_arrests` gives one row per retained arrest, including the arrest date and month, normalized city, county classification, and person identifier.
#
# The cohort contains **{macomb_q4_local_records:,} records involving {macomb_q4_local_people:,} identified people with explicit local-jail evidence** in the recorded landmark or apprehension method. A named jail, detention, or correctional landmark is the strongest available indicator; missing or generic landmarks do not establish a jail setting. The same `macomb_arrests` data sheet retains the recorded landmark, apprehension method, and local-jail classification.
#
# For the same arrest cohort, {macomb_q4_no_match:,} arrest records have no matching retained Macomb County Jail detainer by person identifier. The matched and ambiguous records are classified in the detail data sheet by detainer date relative to the arrest: before, same date, after, or ambiguous when multiple detainer candidates exist. **{macomb_q4_booked_match:,} arrest records have at least one matched detainer whose ICE-recorded lift reason includes `Booked into Detention`.** These are observed overlaps in administrative records, not evidence that the detainer caused the arrest or that a county action enabled it.
#
# The monthly figure shows the full Macomb County arrest-record count.
#
# ![Macomb County ICE arrest records by month](macomb_county_arrests_by_month.png)
#
# The `macomb_arrests` data sheet preserves the arrest date, normalized city, original landmark, method, person identifier, source coordinates, duplicate flag, detainer candidate count, detainer dates, and recorded lift reasons.
#
# **Check this answer in the data sheets.** In `macomb_arrests`, count `arrest_id` by `apprehension_month` to reproduce the monthly chart. Filter `apprehension_date` to 2026 and count distinct nonblank `unique_identifier` values for the people comparison. Filter `any_detainer_booked_into_detention` to true for the booked-detainer overlap. To inspect candidate matches, use `macomb_arrest_detainer_matches`, which contains both events' dates and source fields; count distinct `arrest_id` because one arrest can have several candidate requests.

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
print(macomb_report_sections["question_4"])


# %% [markdown]
# #### 4. How many ICE arrests are recorded in Macomb County?
#
# Review note: this section uses the city-based Macomb County cohort and its source limitations; it does not compare it with a separate approximate county count.

# %% [markdown]
# #### 5. What ICE arrests are recorded in local jails?
#
# This question focuses on the Macomb County Jail signal within the county-wide Macomb arrest cohort. It separates records with a named Macomb County Jail landmark, other named local jail or detention facility landmarks, other `Custodial Arrest` records, and records with no explicit local-facility reference. The last category does not mean a street arrest; it means the recorded fields do not identify a facility under these rules.

# %%
# Question 5: classify the Macomb County arrest cohort around Macomb County Jail.
macomb_q5_source = macomb_q4_arrests.copy()
_landmark = macomb_q5_source["arrest_landmark"].fillna("").astype(str).str.upper()
_method = macomb_q5_source["arrest_method"].fillna("").astype(str).str.upper()

macomb_q5_source["q5_jail_group"] = np.select(
    [
        _landmark.str.contains("MACOMB COUNTY JAIL", na=False),
        _landmark.str.contains(r"JAIL|DETENTION|CORRECTIONAL", regex=True, na=False),
        _method.eq("CUSTODIAL ARREST"),
    ],
    [
        "Macomb County Jail",
        "Other named local facility",
        "Other Custodial Arrest",
    ],
    default="No explicit local-facility reference",
)

macomb_q5_group_order = [
    "Macomb County Jail",
    "Other named local facility",
    "Other Custodial Arrest",
    "No explicit local-facility reference",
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
    raise RuntimeError("Question 5 jail categories do not reconcile to the monthly arrest cohort.")
fmt_table(macomb_q5_monthly, title="Macomb County ICE Arrest Records by Jail Evidence Category")


# %%
# Question 5 visualization: monthly arrest records by jail evidence category.
_macomb_q5_plot = macomb_q5_monthly.copy()
_macomb_q5_plot["month"] = pd.to_datetime(_macomb_q5_plot["month"])
x = np.arange(len(_macomb_q5_plot))
fig, ax = plt.subplots(figsize=(12, 5.5))
bottom = np.zeros(len(_macomb_q5_plot))
_q5_colors = {
    "Macomb County Jail": "#D89B4A",
    "Other named local facility": "#8B5E83",
    "Other Custodial Arrest": "#5A8F9E",
    "No explicit local-facility reference": "#B8C4CE",
}
for group in macomb_q5_group_order:
    column = f"arrest_records_{group.lower().replace(' ', '_').replace('-', '_')}"
    values = _macomb_q5_plot[column].to_numpy()
    ax.bar(x, values, bottom=bottom, color=_q5_colors[group], width=0.72, label=group)
    bottom += values
ax.set_title("Macomb County ICE arrest records by jail evidence category")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.set_xticks(x)
ax.set_xticklabels([month.strftime("%b\n%Y") for month in _macomb_q5_plot["month"]])
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.grid(True, axis="y", alpha=0.3)
ax.legend(loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig(MACOMB_Q5_FIGURE_PATH, dpi=180, bbox_inches="tight")
plt.show()
print(f"Wrote {MACOMB_Q5_FIGURE_PATH}")

# %% [markdown] tags=["markdown-template:macomb-question-5", "report_internal"]
# ## 5. What ICE arrests are recorded in local jails?
#
# From {MACOMB_START_DATE:%B %-d, %Y} through {MACOMB_END_DATE:%B %-d, %Y}, the Macomb County arrest cohort contains **{macomb_q5_records:,} arrest records involving {macomb_q5_people:,} identified people**. **{macomb_q5_macomb_records:,} records ({macomb_q5_macomb_share:.1f}%) involving {macomb_q5_macomb_people:,} identified people explicitly name Macomb County Jail** in the recorded arrest landmark.
#
# The remaining records are separated into **{macomb_q5_other_named_records:,} other named local jail or detention facility records**, **{macomb_q5_custodial_records:,} other `Custodial Arrest` records**, and **{macomb_q5_no_reference_records:,} records with no explicit local-facility reference**. The last category does not mean the arrest occurred on the street; it means the recorded landmark and method do not identify a facility under this conservative classification.
#
# ![Macomb County ICE arrest records by jail evidence category](macomb_local_jail_arrests_by_month.png)
#
# The data sheet `macomb_arrests` contains the monthly arrest fields, the local-facility evidence categories, underlying landmark, method, city, person identifier, and source fields for manual review.
#
# This is a documented classification of ICE-recorded arrest fields. It does not establish who requested, authorized, or caused an arrest, and `Custodial Arrest` does not identify a specific facility.
#
# **Check this answer in the data sheets.** In `macomb_arrests`, group by `apprehension_month` and `arrest_setting` and count `arrest_id` to reproduce the stacked chart. Filter `arrest_setting` to `Macomb County Jail` to examine that jail; keep `Other named local facility` separate. Review `event_landmark` and `apprehension_method` to check the classification.

# %%
# Record the completed Question 5 narrative.
macomb_q5_records = int(macomb_q5_monthly["total_arrest_records"].sum())
macomb_q5_people = macomb_q5_source["unique_identifier"].nunique()
macomb_q5_macomb_records = int(macomb_q5_source["q5_jail_group"].eq("Macomb County Jail").sum())
macomb_q5_macomb_people = macomb_q5_source.loc[macomb_q5_source["q5_jail_group"].eq("Macomb County Jail"), "unique_identifier"].nunique()
macomb_q5_other_named_records = int(macomb_q5_source["q5_jail_group"].eq("Other named local facility").sum())
macomb_q5_custodial_records = int(macomb_q5_source["q5_jail_group"].eq("Other Custodial Arrest").sum())
macomb_q5_no_reference_records = int(macomb_q5_source["q5_jail_group"].eq("No explicit local-facility reference").sum())
macomb_q5_macomb_share = 100 * macomb_q5_macomb_records / macomb_q5_records if macomb_q5_records else float("nan")
macomb_report_sections['question_5'] = render_markdown_template('macomb-question-5', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
print(macomb_report_sections["question_5"])

# %% [markdown]
# #### 6. What recorded journeys follow Macomb County arrests and detainers?
#
# This journey view follows each accepted Macomb County arrest from its most-specific recorded starting location through up to three later ICE detention stays and a final recorded outcome. Macomb County Jail detainer-linked arrests and Macomb County Jail arrests without a matched detainer are separate starting categories; other journeys begin at the normalized arrest city. The diagram shows recorded sequences and associations, not causation.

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
fig.text(.06, .015, "Width = arrest journeys. Macomb County Jail entry categories take priority; less-common locations are grouped as Other. Gray nodes are recorded outcomes. A recorded sequence is not proof of causation.", fontsize=11)
fig.subplots_adjust(left=.05, right=.99, top=.89, bottom=.09)
fig.savefig(MACOMB_Q6_JOURNEY_FIGURE_PATH, dpi=180, bbox_inches="tight")
plt.show()
print(f"Question 6 linked-stint journeys: {total:,}")
print(f"Wrote {MACOMB_Q6_JOURNEY_FIGURE_PATH}")


# %% [markdown] tags=["markdown-template:macomb-question-6", "report_internal"]
# ## 6. What recorded journeys follow Macomb County arrests and detainers?
#
# The journey table contains **{macomb_q6_journey_records:,} arrest journeys involving {macomb_q6_people:,} identified people**. Each arrest remains a separate journey, even when the same person appears more than once. **{macomb_q6_detainer:,} journeys** begin with a matched Macomb County Jail detainer; other journeys begin with the most-specific available arrest location, usually a normalized city. The figure keeps both Macomb County Jail entry categories visible, labels locations with their states, shows the leading Michigan cities separately, and groups remaining locations as `Other (MI)` or `Other (Out-of-State)`.
#
# The Sankey follows up to three later linked ICE detention stints and then a final recorded disposition. Exits appear in the first stage where a journey ends, so shorter journeys do not create empty later-stage space. **{macomb_q6_stay1:,} journeys** have at least one qualifying ICE stay after the arrest. The leading facilities remain visible and less-common facilities are grouped by state; journeys with fewer stays move directly to their final outcome.
#
# ![Macomb County arrest-to-ICE-detention journeys](macomb_arrest_detention_journeys_sankey.png)
#
# The data sheet `macomb_arrests` contains one row per accepted arrest journey, including the starting location, detainer relationship, canonical journey location labels, and terminal outcome. The data sheet `macomb_detention_stints` contains the linked facility stints and transfers. Outcomes use a combined hierarchy: a recorded departure, an open detention record, a recorded release or transfer, and `Unknown` when the available fields do not support a clearer label. These are observed administrative sequences, not proof that a detainer or local agency caused a later arrest, detention, transfer, or departure.
#
# **Check this answer in the data sheets.** Filter `macomb_arrests` to `journey_status = Included`. Count `journey_id` by `entry_location` to check the first column. For any band, group adjacent pairs among `entry_location`, `stint_1_location`, `stint_2_location`, `stint_3_location`, and `remaining_location`, then count `journey_id`, excluding blank labels. Use `macomb_detention_stints` for an ungrouped facility view: filter to one `stint_order` and count `journey_id` by `detention_facility` and `state`, or follow one journey across orders. Counting stint rows counts facility visits, not arrests or unique people.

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
print(macomb_q6_report)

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
# Table-specific metadata lives here, beside the Macomb County handoff calculations.

# The reusable Table/Column implementation remains in deportation.table_metadata; these

# definitions are the analyst-facing contract for each exported data sheet.

from deportation.table_metadata import Column, Table

macomb_handoff_table_specs = OrderedDict()

macomb_handoff_table_specs['macomb_detainer_requests'] = Table(
    'macomb_detainer_requests',
    'One row per retained Macomb County Jail detainer request.',
)

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'include_in_analysis',
    'Whether the request passed the analysis selection and duplicate rules.',
    'Set to True after retaining the source row and excluding source-marked duplicates.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'request_id',
    'Stable identifier for one detainer request row.',
    'Derived from the source coordinates in file_original, sheet_original, and row_original.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'unique_identifier',
    'DeportationData person identifier, when the source provides one.',
    'Copied from DeportationData field unique_identifier; blank values remain blank and are not counted as identified people.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'detainer_prepare_date',
    'Date ICE recorded preparing the detainer request.',
    'Copied from DeportationData field detainer_prepare_date.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'detainer_prepare_month',
    'Calendar month in which ICE recorded preparing the request.',
    'Derived from DeportationData field detainer_prepare_date by extracting year and month.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'detainer_lift_reason',
    'Exact disposition or lift reason recorded by ICE for the request.',
    'Copied from DeportationData field detainer_lift_reason; retain this field when using disposition_group.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'detainer_prepared_criminality',
    'Criminality classification recorded when ICE prepared the detainer.',
    'Copied from DeportationData field detainer_prepared_criminality; the numeric prefixes are source labels, not scores.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'detainer_type',
    'Type of detainer request recorded by ICE.',
    'Copied from DeportationData field detainer_type.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'detention_facility',
    'Facility name associated with the detainer record.',
    'Copied from DeportationData field detention_facility.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'detention_facility_code',
    'Source code identifying the detention facility or agency.',
    'Copied from DeportationData field detention_facility_code; Macomb County Jail is selected using its source code.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'facility_city',
    'City associated with the facility in the source record.',
    'Copied from DeportationData field facility_city.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'facility_state',
    'State associated with the facility in the source record.',
    'Copied from DeportationData field facility_state.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'conviction',
    'Source conviction information associated with the detainer record.',
    'Copied from DeportationData field conviction; it is separate from detainer_prepared_criminality.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'most_serious_conviction_charge',
    'Most serious conviction charge recorded in the source data.',
    'Copied from DeportationData field most_serious_conviction_charge.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'msc_charge_code',
    'Code for the most serious conviction charge.',
    'Copied from DeportationData field msc_charge_code; interpret with the applicable offense codebook.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'disposition_group',
    'Report grouping of the exact ICE-recorded disposition.',
    'Derived from detainer_lift_reason: Booked into Detention and Detainer Declined by LEA remain distinct; blank values become Missing / Unspecified and other categories become Other.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'criminality_group',
    'Report grouping of the source criminality classification.',
    'Derived from detainer_prepared_criminality; the three recognized source labels remain distinct and other or blank values become Missing / Unknown.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'duplicate_drop_row',
    'Source flag indicating that the row was marked for duplicate removal.',
    'Copied from DeportationData field duplicate_drop_row; rows marked true are excluded before export.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'file_original',
    'Original source file name or identifier.',
    'Copied from DeportationData provenance field file_original.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'sheet_original',
    'Original source sheet name or identifier.',
    'Copied from DeportationData provenance field sheet_original.',
))

macomb_handoff_table_specs['macomb_detainer_requests'].add_column(Column(
    'row_original',
    'Original source row number or identifier.',
    'Copied from DeportationData provenance field row_original.',
))

macomb_handoff_table_specs['macomb_arrests'] = Table(
    'macomb_arrests',
    'One row per accepted Macomb County arrest record, with canonical journey labels when available.',
)

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'include_in_analysis',
    'Whether the arrest record passed the analysis selection and duplicate rules.',
    'Set to True after the Macomb County cohort and duplicate filters.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'arrest_id',
    'Stable identifier for one source arrest record.',
    'Derived from file_original, sheet_original, and row_original source coordinates.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'journey_id',
    'Identifier for the canonical arrest journey when source coordinates permit a journey.',
    'Copied from the linked-stint journey builder; blank for excluded journey rows.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'unique_identifier',
    'DeportationData person identifier.',
    'Copied from DeportationData field unique_identifier.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'apprehension_date',
    'Date ICE recorded the administrative arrest.',
    'Copied from DeportationData field apprehension_date.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'apprehension_month',
    'Calendar month of the recorded arrest.',
    'Derived from apprehension_date.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'apprehension_date_time',
    'Timestamp of the recorded arrest when available.',
    'Copied from DeportationData field apprehension_date_time.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'apprehension_city_common_case',
    'Normalized city recorded for the arrest.',
    'Copied from the normalized arrest-city field used for county matching.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'apprehension_city_original',
    'Original arrest city value.',
    'Copied from DeportationData field apprehension_city_original.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'apprehension_state_filled_in',
    'State used with the arrest city for geographic matching.',
    'Copied or filled from the source arrest geography.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'event_landmark',
    'Original landmark or place description recorded for the arrest.',
    'Copied from DeportationData field event_landmark.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'apprehension_method',
    'Original ICE method recorded for the arrest.',
    'Copied from DeportationData field apprehension_method.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'apprehension_method_simple',
    'Simplified presentation grouping of the arrest method.',
    'Derived from apprehension_method for readable summaries.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'apprehension_criminality',
    'Criminality classification recorded for the arrest.',
    'Copied from DeportationData field apprehension_criminality.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'arrest_setting',
    'Analysis classification of the recorded arrest setting.',
    'Derived from local-jail evidence and source arrest fields.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'county_status',
    'County-assignment status for the normalized arrest city.',
    'Derived from the city-to-county geographic matching.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'candidate_counties',
    'Candidate counties associated with the normalized arrest city.',
    'Derived from the geographic crosswalk and retained for ambiguity review.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'match_type',
    'Type of city-to-county match used for inclusion.',
    'Derived from the Macomb County place and alias lookup.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'detainer_timing_category',
    'Relative timing category for candidate detainer requests.',
    'Derived by comparing detainer preparation dates with apprehension_date; it does not establish causation.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'detainer_candidate_count',
    'Number of candidate detainer requests matched to this arrest person.',
    'Count of same-person candidate requests under the documented matching rule.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'any_detainer_booked_into_detention',
    'Whether any candidate request has the recorded Booked into Detention disposition.',
    'Derived from matched detainer_lift_reason values.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'detainer_lift_reasons',
    'Combined exact disposition values from candidate detainer requests.',
    'Aggregated from matched detainer_lift_reason values.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'detainer_first_date',
    'Earliest preparation date among candidate detainer requests.',
    'Derived from matched detainer_prepare_date values.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'detainer_last_date',
    'Latest preparation date among candidate detainer requests.',
    'Derived from matched detainer_prepare_date values.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'start_location',
    'Most specific recorded starting location used for the journey.',
    'Derived from Macomb County Jail evidence, normalized city, and Unknown fallback.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'journey_status',
    'Whether this arrest has a canonical journey record.',
    'Included requires person ID and source coordinates sufficient for the stable journey identifier.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'entry_location',
    'Entry node label used in the canonical Sankey.',
    'Derived from start_location and the journey entry grouping.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'stint_1_location',
    'First detention-stage label used in the canonical Sankey.',
    'Derived from the first linked detention stint or recorded endpoint.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'stint_2_location',
    'Second detention-stage label used in the canonical Sankey.',
    'Derived from the second linked detention stint or recorded endpoint.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'stint_3_location',
    'Third detention-stage label used in the canonical Sankey.',
    'Derived from the third linked detention stint or recorded endpoint.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'remaining_location',
    'Remaining-records or terminal label used in the canonical Sankey.',
    'Derived from the first available recorded endpoint after the displayed stages.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'journey_outcome',
    'Recorded terminal outcome or end-of-available-records state.',
    'Derived from the canonical linked-stint journey sequence.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'has_detention_stay',
    'Whether a linked detention stay was found for the journey.',
    'Derived from the canonical journey records.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'recorded_stints',
    'Number of detention stints recorded for the journey.',
    'Counted from canonical linked detention events.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'expected_stints',
    'Expected number of stints under the source journey structure.',
    'Derived from the canonical journey builder.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'order_uncertain',
    'Whether the source order of journey events is uncertain.',
    'Derived from source date/order checks.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'booking_before_apprehension',
    'Whether a linked booking timestamp precedes the arrest timestamp.',
    'Derived by comparing source booking and apprehension timestamps.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'stint_count_mismatch',
    'Whether recorded and expected stint counts differ.',
    'Derived by comparing recorded_stints and expected_stints.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'duplicate_drop_row',
    'Source flag indicating that the arrest was marked for duplicate removal.',
    'Copied from DeportationData field duplicate_drop_row; excluded rows are not exported.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'file_original',
    'Original source file name or identifier.',
    'Copied from DeportationData provenance field file_original.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'sheet_original',
    'Original source sheet name or identifier.',
    'Copied from DeportationData provenance field sheet_original.',
))

macomb_handoff_table_specs['macomb_arrests'].add_column(Column(
    'row_original',
    'Original source row number or identifier.',
    'Copied from DeportationData provenance field row_original.',
))

macomb_handoff_table_specs['macomb_detention_stints'] = Table(
    'macomb_detention_stints',
    'One row per linked ICE detention stint associated with an accepted Macomb arrest journey.',
)

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'include_in_analysis',
    'Whether the stint row passed the analysis selection rules.',
    'Set to True after selecting canonical linked detention events.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'journey_id',
    'Identifier for the arrest journey containing this stint.',
    'Copied from the canonical linked-stint journey.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'arrest_id',
    'Identifier for the associated source arrest record.',
    'Joined from the documented arrest table using journey_id.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'unique_identifier',
    'DeportationData person identifier.',
    'Copied from the canonical journey person_id field.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'stay_ID',
    'Identifier for the detention stay containing this stint.',
    'Copied from the source stay_ID field.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'stint_ID',
    'Identifier for this detention stint.',
    'Copied from the source stint_ID field.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'stint_order',
    'Order of this stint within the journey.',
    'Derived from the canonical journey stop_order.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'apprehension_date',
    'Date of the associated ICE arrest.',
    'Joined from the arrest table.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'apprehension_month',
    'Calendar month of the associated arrest.',
    'Joined from the arrest table.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'book_in_date_time',
    'Timestamp when the person was booked into this facility.',
    'Copied from the source book_in_date_time field as entered_at.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'book_in_month',
    'Calendar month of the facility booking.',
    'Derived from book_in_date_time.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'book_out_date_time',
    'Timestamp when the person was booked out of this facility.',
    'Copied from the source book_out_date_time field as left_at.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'detention_facility',
    'Name of the facility for this stint.',
    'Copied from the canonical journey location field.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'detention_facility_code',
    'Source code identifying the facility.',
    'Copied from the canonical journey facility_code field.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'city',
    'City associated with the detention facility.',
    'Copied from the source facility geography.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'state',
    'State associated with the detention facility.',
    'Copied from the source facility geography.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'county',
    'County associated with the detention facility.',
    'Copied from the source facility geography when available.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'stay_book_out_date_time',
    'Timestamp when the containing stay ended.',
    'Copied from the source stay-level book-out timestamp.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'stay_release_reason',
    'Reason recorded for ending the containing stay.',
    'Copied from the source stay_release_reason field.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'detention_release_reason',
    'Reason recorded for ending this detention stint.',
    'Copied from the source stint_release_reason field.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'apprehension_city_common_case',
    'Normalized city of the associated arrest.',
    'Joined from the arrest table.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'event_landmark',
    'Original landmark of the associated arrest.',
    'Joined from the arrest table.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'arrest_setting',
    'Analysis classification of the associated arrest setting.',
    'Joined from the arrest table.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'start_location',
    'Most specific starting location for the associated journey.',
    'Joined from the arrest table.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'journey_outcome',
    'Recorded terminal outcome for the associated journey.',
    'Joined from the canonical journey summary.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'order_uncertain',
    'Whether event order is uncertain for the journey.',
    'Copied from the canonical journey quality flag.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'booking_before_apprehension',
    'Whether booking preceded the associated arrest timestamp.',
    'Copied from the canonical journey quality flag.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'stint_count_mismatch',
    'Whether recorded and expected stint counts differ.',
    'Copied from the canonical journey quality flag.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'duplicate_drop_row',
    'Source duplicate flag for the stint.',
    'Set False because canonical flagged stints are excluded before this table is built.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'file_original',
    'Original detention-stint source file.',
    'Renamed from file_original_stint provenance field.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'sheet_original',
    'Original detention-stint source sheet.',
    'Renamed from sheet_original_stint provenance field.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'row_original',
    'Original detention-stint source row.',
    'Renamed from row_original_stint provenance field.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'file_original_arrest',
    'Original arrest source file for context.',
    'Joined from the arrest source provenance.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'sheet_original_arrest',
    'Original arrest source sheet for context.',
    'Joined from the arrest source provenance.',
))

macomb_handoff_table_specs['macomb_detention_stints'].add_column(Column(
    'row_original_arrest',
    'Original arrest source row for context.',
    'Joined from the arrest source provenance.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'] = Table(
    'macomb_arrest_detainer_matches',
    'One row per candidate arrest-detainer pair under the documented matching rule; this is not a causal link.',
)

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'include_in_analysis',
    'Whether the candidate pair passed the analysis rules.',
    'Set to True after the candidate match is formed.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'arrest_id',
    'Stable identifier for the arrest record.',
    'Joined from the arrest table.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'request_id',
    'Stable identifier for the detainer request.',
    'Derived from the detainer source coordinates.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'journey_id',
    'Canonical journey identifier for the arrest, when available.',
    'Joined from the arrest table.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'unique_identifier',
    'DeportationData person identifier shared by the candidate events.',
    'Join key; blank identifiers are excluded from matching.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'apprehension_date',
    'Date of the ICE arrest.',
    'Copied from the arrest event.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'apprehension_month',
    'Calendar month of the arrest.',
    'Derived from apprehension_date.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'detainer_prepare_date',
    'Date ICE prepared the detainer request.',
    'Copied from the detainer event.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'detainer_prepare_month',
    'Calendar month of detainer preparation.',
    'Derived from detainer_prepare_date.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'apprehension_city_common_case',
    'Normalized city of the arrest.',
    'Copied from the arrest event.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'event_landmark',
    'Original arrest landmark.',
    'Copied from the arrest event.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'apprehension_method',
    'Original ICE arrest method.',
    'Copied from the arrest event.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'arrest_setting',
    'Analysis classification of the arrest setting.',
    'Copied from the arrest table.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'detainer_lift_reason',
    'Exact disposition recorded for the detainer.',
    'Copied from the detainer event.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'detainer_prepared_criminality',
    'Criminality classification recorded at detainer preparation.',
    'Copied from the detainer event.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'detainer_type',
    'Type of detainer request.',
    'Copied from the detainer event.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'detention_facility',
    'Facility associated with the detainer.',
    'Copied from the detainer event.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'detention_facility_code',
    'Source facility code associated with the detainer.',
    'Copied from the detainer event.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'detainer_timing_category',
    'Whether the request was before, on, or after the arrest date.',
    'Derived by comparing detainer_prepare_date and apprehension_date; not a causal classification.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'detainer_days_from_arrest',
    'Signed number of days from arrest to detainer preparation.',
    'Derived as detainer_prepare_date minus apprehension_date.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'match_rule',
    'Plain-language description of the candidate matching rule.',
    'Set to the documented same-person, Macomb facility, known-date rule.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'arrest_duplicate_drop_row',
    'Duplicate flag from the arrest source.',
    'Renamed from the arrest event duplicate_drop_row field.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'detainer_duplicate_drop_row',
    'Duplicate flag from the detainer source.',
    'Renamed from the detainer event duplicate_drop_row field.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'file_original_arrest',
    'Original source provenance field for the arrest event.',
    'Copied from the file_original provenance field.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'sheet_original_arrest',
    'Original source provenance field for the arrest event.',
    'Copied from the sheet_original provenance field.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'row_original_arrest',
    'Original source provenance field for the arrest event.',
    'Copied from the row_original provenance field.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'file_original_detainer',
    'Original source provenance field for the detainer event.',
    'Copied from the file_original provenance field.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'sheet_original_detainer',
    'Original source provenance field for the detainer event.',
    'Copied from the sheet_original provenance field.',
))

macomb_handoff_table_specs['macomb_arrest_detainer_matches'].add_column(Column(
    'row_original_detainer',
    'Original source provenance field for the detainer event.',
    'Copied from the row_original provenance field.',
))

macomb_handoff_tables = OrderedDict()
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
# Export the validated, previewed sheets. Dates use ISO notation and source
# timestamp timezone offsets remain available in date-time columns.
for _sheet_name, _sheet in macomb_handoff_tables.items():
    if _sheet_name in macomb_handoff_table_specs:
        macomb_handoff_table_specs[_sheet_name].to_csv(_sheet, MACOMB_HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    else:
        _sheet.to_csv(MACOMB_HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    print(f'Wrote {MACOMB_HANDOFF_PATHS[_sheet_name]}')


# The first production table owns separate definition and derivation documents.
import shutil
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


# %% [markdown] tags=["report_internal"]
# #### Generate Macomb County handoff artifacts
#
# Assemble the Macomb County report and convert it to DOCX after all nine question sections have run.

# %% [markdown] tags=["markdown-template:macomb-intro", "report_internal"]
# # Macomb County Jail detainer analysis
#
# This report examines ICE detainer requests recorded for Macomb County Jail from {MACOMB_START_DATE:%B %-d, %Y} through {MACOMB_END_DATE:%B %-d, %Y}, the latest complete month in the available detainer source. Request counts are the primary measure. The accompanying data sheets retain month, distinct-person, and identifier-audit fields so the trends and denominators can be checked. The field definitions and data structure are documented in the [ICE core data codebook](https://deportationdata.org/docs/ice/codebook). The four companion data sheets are `macomb_detainer_requests`, `macomb_arrests`, `macomb_detention_stints`, and `macomb_arrest_detainer_matches`; each is self-contained at its stated row grain.
#
# Questions 1 through 6 report the completed detainer-volume, recorded-disposition, criminality-composition, Macomb County arrest, local-jail arrest, and arrest-to-detention journey analyses. The arrest analysis compares detainers with arrests using observed person identifiers and dates. A recorded sequence or shared person identifier can establish association and timing, but not causation.

# %% [markdown] tags=["markdown-template:macomb-caveats", "report_internal"]
# ## Caveats and limitations
#
# `detainer_lift_reason` is ICE's recorded reason that a detainer ended and is described by the Deportation Data Project as information about the outcome of a detainer request. `Booked into Detention` is the analysis's operational measure of a request followed by ICE taking custody, but it does not independently document every action taken by Macomb County or whether a jail held someone beyond a scheduled release. Other lift reasons do not form a single category of requests that were not honored. Request totals count records; person totals count distinct non-missing person identifiers. People with missing identifiers cannot be included in person totals, and a person may appear in more than one month or disposition.
#
# The source duplicate rule is applied with `duplicate_drop_row`. The source-flagged duplicate count, retained request count, identified-person count, and requests without a person identifier are calculated from the Macomb County Jail records and reported in Question 1 and the companion data sheet. A disposition literally labeled `Duplicate` is an ICE-recorded outcome and is separate from the source duplicate flag.
#
# The analysis describes recorded events and does not establish legal validity, intent, residence, or causation.

# %%
# All six Macomb County questions have completed report entries by this point.
macomb_report_pending_sections = OrderedDict()
for key, section in macomb_report_pending_sections.items():
    macomb_report_sections.setdefault(key, section)

expected_macomb_report_keys = [f'question_{number}' for number in range(1, 7)]
missing_macomb_report_keys = [key for key in expected_macomb_report_keys if key not in macomb_report_sections]
if missing_macomb_report_keys:
    raise RuntimeError(f'Missing Macomb County report sections: {missing_macomb_report_keys}')
for required_path in [*MACOMB_HANDOFF_PATHS.values(), MACOMB_Q1_FIGURE_PATH, MACOMB_Q2_FIGURE_PATH, MACOMB_Q3_FIGURE_PATH, MACOMB_Q4_FIGURE_PATH, MACOMB_Q5_FIGURE_PATH, MACOMB_Q6_JOURNEY_FIGURE_PATH]:
    if not required_path.exists():
        raise FileNotFoundError(f'Missing Macomb County handoff artifact: {required_path}')

macomb_report_intro = render_markdown_template('macomb-intro', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
macomb_report_caveats = render_markdown_template('macomb-caveats', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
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
        f'Data sheet: `{_table_name}`',
        f'Column definitions: `{_table_name}_definitions`',
        f'Column derivations: `{_table_name}_derivations`',
        '',
    ])
macomb_report_data_tables = '\n'.join(macomb_report_data_tables).rstrip()

macomb_report_text = (
    macomb_report_intro.rstrip() + '\n\n'
    + '\n\n'.join(macomb_report_sections[key].strip() for key in expected_macomb_report_keys)
    + '\n\n' + macomb_report_caveats.strip()
    + '\n\n' + macomb_report_data_tables + '\n'
)
MACOMB_REPORT_PATH.write_text(macomb_report_text, encoding='utf-8')
print(f'Wrote {MACOMB_REPORT_PATH}')

# %%
# Convert the current Macomb County report to DOCX for handoff review.
import shutil
import subprocess

MACOMB_REPORT_DOCX_PATH = MACOMB_ANALYSIS_DIR / 'ANALYSIS-MACOMB.docx'
pandoc_path = shutil.which('pandoc')
if pandoc_path is None:
    raise RuntimeError('Pandoc is required to create ANALYSIS-MACOMB.docx; install it and rerun this cell.')
conversion = subprocess.run(
    [pandoc_path, str(MACOMB_REPORT_PATH.name), '-o', str(MACOMB_REPORT_DOCX_PATH.name), '-f', 'markdown-implicit_figures'],
    capture_output=True, text=True, cwd=str(MACOMB_ANALYSIS_DIR)
)
if conversion.returncode:
    raise RuntimeError(f'Pandoc conversion failed: {conversion.stderr}')
print(f'Wrote {MACOMB_REPORT_DOCX_PATH}')
