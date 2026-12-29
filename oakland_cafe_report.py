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
# # Oakland County Jail — CAFE Report
#
# This standalone notebook prepares the shared Oakland arrest/journey data, performs the Oakland CAFE analyses, and generates the CAFE report and companion artifacts.
#
#
# The detainer questions concern Oakland County Jail. Arrest questions cover cities matched to Oakland County, including reviewed township aliases and cities spanning multiple counties; missing or unmatched cities are outside that cohort.

# %% [markdown] tags=["report_internal"]
# ## Internal: Setup

# %% tags=["parameters"]
# A snapshot or automated run injects every value here. Interactively the defaults apply:
# inputs come from the registry's input_root, the report goes to ../exports/analysis-cafe.
PROJECT_ROOT = ".."
INPUT_ROOT = None
OUTPUT_ROOT = None  # the report's own folder, used when AUTOMATED_RUN is True
TEMPLATE_NOTEBOOK_PATH = None  # the .ipynb being executed
REPORT_CONFIG = "config/reports.toml"
REPORT_ID = "analysis-cafe"
AUTOMATED_RUN = False  # True when executed by a snapshot, False in an interactive session
REPRODUCE_PUBLICATION = ""  # the published run the guide tells readers to reproduce; the runner sets it from [storage] guide_location


# %%
# %load_ext autoreload
# %autoreload 2

import os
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
    else Path(NOTEBOOK_DIR) / "oakland_cafe_report.ipynb"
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
from deportation.shared_text import DETAINER_SENTENCE, WHAT_IS_A_DETAINER, BOOKED_IS_NOT_DEPORTED_FAQ, OAKLAND_COUNTS_DIFFER_FAQ  # noqa: F401 (the report templates use these)
from deportation.report_display import emit, markdown
from deportation.report_templates import render_tagged_markdown_cells, render_markdown_template
from deportation.report_figures import create_journey_sankey
from deportation.analysis import (
    get_dataset_inventory,
    fmt_table,
)

REPORT_NAME = 'CAFE'
LOCALITY_NAME = "Oakland"
COUNTY_FIPS = "26125"
COUNTY_NAME = f"{LOCALITY_NAME} County"
JAIL_NAME = f"{COUNTY_NAME} Jail"
JAIL_LANDMARK = "OAKLAND COUNTY JAIL"
DATA_GUIDE_TITLE = f"{COUNTY_NAME} Data and Methods Guide"
DATA_GUIDE_STEM = DATA_GUIDE_TITLE.replace(" ", "_")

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

# Plotting & Display Configuration
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.figsize'] = (11, 5)
plt.rcParams['font.size'] = 11


# %%
# Initialize DuckDB connection with views registered over all source Parquet files
con = get_default_con(dataset_paths)
print("DuckDB virtual views registered successfully:")
print(f"Source data directory: {PARQUET_DIR}")
for row in con.execute("SHOW TABLES").fetchall():
    print(f"  • {row[0]}")


# %% [markdown] tags=["report_internal"]
# ## Internal: Dataset Inventory & Verification
#
# High-level summary of the five core tables: row counts, unique individuals (`unique_identifier`), date ranges, and on-disk file sizes.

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
# ## Internal: Geographic reference files
#
# These reference files support place-to-county classification for arrest cities. The MCDC crosswalk is the primary joinable table; the Census Gazetteer files provide a national place and county reference for validation. The local alias table records spelling, abbreviation, and township variants that need explicit handling.
#
# - `../data/geography/us_place_to_county_2020_mcdc.csv` — Missouri Census Data Center 2020 place-to-county crosswalk; fields include state abbreviation, place name, place FIPS, county FIPS, population, and percent of place in county.
# - `../data/geography/census_gazetteer_2025/2025_gaz_place_26.txt` — 2025 Census Gazetteer places for Michigan.
# - `../data/geography/census_gazetteer_2025/2025_gaz_counties_26.txt` — 2025 Census Gazetteer counties for Michigan.
# - `../data/geography/mi_place_aliases.csv` — project-maintained Michigan aliases and township labels; `match_type` distinguishes Census-place aliases from township or unincorporated labels.
#
# The crosswalk covers incorporated Census places and some CDPs, but township, facility, and landmark labels require aliases or separate treatment.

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
# ## Internal: Most serious conviction codebook
#
# The local TSV is a tab-separated crosswalk for `most_serious_conviction_code` values. It supplies the crime category, NCIC charge category, charge label, parameters, and default ICE criminal offense level. The source file is `../data/ice_criminal_offense_levels_business_rules.tsv`.

# %%
# Load and preview the locally converted ICE offense-code crosswalk.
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

# %% [markdown] tags=["report_internal"]
# ## Internal: Shared Oakland County cohort and journeys
#
# The opening cells select Michigan arrest records by `apprehension_city_common_case` using the Missouri Census Data Center crosswalk and the project alias table. County candidates are counted **before** selecting Oakland (`county_fips=COUNTY_FIPS`). Records whose normalized city matches multiple counties are included in every matching county cohort; county totals can overlap.
#
# - **Arrest cohort:** `county_arrests` is a pandas DataFrame of source arrests assigned to Oakland by the place-to-county lookup, including ambiguous city matches, and excluding source-flagged duplicate rows. A record with an ambiguous city may also appear in another county report. No landmark fallback is applied; a shared label such as `ERO STREET ARREST` cannot expand the cohort.
# - **Transfer pipeline:** the exact source arrests in this DataFrame are followed through linked stays and stints. Downstream detention facilities may be outside Oakland County.
# - **Detainers:** requests are a separate dataset, selected using Oakland facility identifiers and names in the Detainers subsection. They do not use the arrest cohort.
#
# Township aliases retain `match_type = 'township_or_unincorporated'`. They support county assignment but are not incorporated Census places. These are name-based assignments using 2020 reference geography, not exact arrest-address geocoding. Missing or unmatched cities are outside this cohort.

# %%
from deportation.locality_reports import Locality, get_locality_arrest_cohort

# Shared arrest-date controls apply to the cohort, exclusions table, and journeys.
county_locality = Locality(
    county_fips=COUNTY_FIPS,
    state_abbreviation="MI",
    state_name="MICHIGAN",
    alias_view="mi_place_aliases",
)
county_start_date = None
county_end_date = None
county_cohort = get_locality_arrest_cohort(
    county_locality,
    start_date=county_start_date, end_date=county_end_date, con=con,
)
county_candidates = county_cohort.candidates
county_arrests = county_cohort.accepted
county_ambiguous_arrests = county_cohort.ambiguous
county_duplicate_arrests = county_cohort.duplicates

print(f"Candidate arrest records: {len(county_candidates):,}")
print(f"Included with multiple candidate counties: {len(county_ambiguous_arrests):,}")
print(f"Excluded source-flagged duplicate records: {len(county_duplicate_arrests):,}")
print(f"Accepted {LOCALITY_NAME} arrest records (county_arrests): {len(county_arrests):,}")


# %% [markdown] tags=["report_internal"]
# ## Internal: Oakland County arrest-linked journeys
#
# The cells below use the exact source rows in `county_arrests`, then fetch their linked detention stays and stints. DuckDB reads the large Parquet files; the selected journeys are returned as a pandas DataFrame. A **journey** is one source arrest and its linked detention stay; one person may have multiple journeys.
#
# `county_journeys` retains every recorded stint, source ID, facility code, and timestamp.
#
# Links come from the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays): arrests are matched within a window around stay entry. Apprehension is displayed as stage 0, but booking can precede the recorded arrest. Stints are ordered by entry time; ties or missing times are flagged, with deterministic ordering for inspection. The chart excludes those uncertain sequences by default. Source duplicate flags are applied; repeated visits to the same facility are retained.
#
# **Scope:** only stays linked to the accepted Oakland arrest cohort above, including records with ambiguous city-to-county matches. Those records are included in every matching county cohort even if they share a landmark with an otherwise unambiguous arrest.
#
# A **stay** is a continuous detention episode. It may contain one or more facility-level **stints**. A **journey** is the analysis record anchored to one arrest: it starts with the apprehension and follows that arrest into its linked stay and stints. A journey can end at apprehension when no stay is linked, and a person can have multiple journeys. Some stays may exist without a successfully matched arrest.
#
# Journey IDs require the person identifier and source-row coordinates. The analysis reports and excludes source arrest rows missing those fields rather than fabricating an identifier; the underlying source records remain available in the joined data.

# %%
from deportation import summarize_journey_flows
from deportation.journeys import JourneyFacilityKey
from deportation.locality_reports import get_locality_arrest_journeys

county_journeys, county_invalid_source_rows = get_locality_arrest_journeys(
    county_arrests, county_locality, con=con,
)
print(f"Accepted source arrests excluded from journeys for missing person/source identifiers: {county_invalid_source_rows:,}")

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
# ## Internal: CAFE Analysis
#
# This section begins a detainer-centered analysis of Oakland County Jail records. It starts on January 1, 2025 and ends at the latest complete month in the detainer source. Request counts and identified-person counts are reported separately because one person can have more than one request.
#
# The source records what ICE entered as the disposition of a request. `Booked into Detention` is used as an operational measure of a request recorded as honored; it is not an independent observation of every action taken by Oakland County. This first pass covers request volume and dispositions. Later questions will compare these records with arrests and detention events without treating a time sequence as proof of causation.

# %% [markdown] tags=["report_internal"]
# ## Internal: Setup and reporting window
#
# All CAFE results begin on January 1, 2025. Because the latest Oakland County Jail detainer record falls in a partial month, the analysis ends on the final day of the preceding month.

# %%
from collections import OrderedDict
from pathlib import Path

START_DATE = pd.Timestamp('2025-01-01')
source_max_date_row = con.execute("""
    SELECT MAX(CAST(detainer_prepare_date AS DATE))
    FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
""").fetchone()
if source_max_date_row is None:
    raise RuntimeError(f'The {JAIL_NAME} detainer date query returned no row.')
source_max_date = pd.to_datetime(source_max_date_row[0])
if pd.isna(source_max_date):
    raise RuntimeError(f'No {JAIL_NAME} detainer preparation dates are available.')
END_DATE = source_max_date.to_period('M').start_time - pd.Timedelta(days=1)
if END_DATE < START_DATE:
    raise RuntimeError(f'The {JAIL_NAME} detainer source has no complete month on or after January 1, 2025.')

TABLE_PREFIX = 'oakland'
DETAINER_REQUESTS_TABLE = f"{TABLE_PREFIX}_detainer_requests"
ARRESTS_TABLE = f"{TABLE_PREFIX}_arrests"
DETENTION_STINTS_TABLE = f"{TABLE_PREFIX}_detention_stints"
ARREST_DETAINER_MATCHES_TABLE = f"{TABLE_PREFIX}_arrest_detainer_matches"

ANALYSIS_DIR = OUTPUT_DIRECTORY
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DOCS_DIR = ANALYSIS_DIR
TABLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = ANALYSIS_DIR / 'ANALYSIS-CAFE.md'
Q1_FIGURE_PATH = ANALYSIS_DIR / 'oakland_detainer_requests_by_month.png'
Q2_FIGURE_PATH = ANALYSIS_DIR / 'oakland_detainer_disposition_groups.png'
Q3_FIGURE_PATH = ANALYSIS_DIR / 'oakland_honored_detainers_criminality_by_month.png'
Q4_FIGURE_PATH = ANALYSIS_DIR / 'oakland_county_arrests_by_month.png'
Q5_FIGURE_PATH = ANALYSIS_DIR / 'oakland_local_jail_arrests_by_month.png'
months = pd.date_range(START_DATE, END_DATE, freq='MS')

print(f'{REPORT_NAME} reporting window: {START_DATE:%Y-%m-%d} through {END_DATE:%Y-%m-%d}')
print(f'Latest {JAIL_NAME} detainer preparation date: {source_max_date:%Y-%m-%d}')
print(f'{REPORT_NAME} output directory: {ANALYSIS_DIR}')
Q6_JOURNEY_FIGURE_PATH = ANALYSIS_DIR / 'oakland_arrest_detention_journeys_sankey.png'

DETAINER_REQUESTS_PATH = ANALYSIS_DIR / f"{DETAINER_REQUESTS_TABLE}.tsv"
ARRESTS_PATH = ANALYSIS_DIR / f"{ARRESTS_TABLE}.tsv"
DETENTION_STINTS_PATH = ANALYSIS_DIR / f"{DETENTION_STINTS_TABLE}.tsv"
ARREST_DETAINER_MATCHES_PATH = ANALYSIS_DIR / f"{ARREST_DETAINER_MATCHES_TABLE}.tsv"
HANDOFF_PATHS = OrderedDict([
    (DETAINER_REQUESTS_TABLE, DETAINER_REQUESTS_PATH),
    (ARRESTS_TABLE, ARRESTS_PATH),
    (DETENTION_STINTS_TABLE, DETENTION_STINTS_PATH),
    (ARREST_DETAINER_MATCHES_TABLE, ARREST_DETAINER_MATCHES_PATH),
])

figman = FigureManager(number_figures=False)
# Record what each cell displays, so the last cell can write the report.
session = ProjectInteractiveReport(REPORT_TEMPLATE_NOTEBOOK_PATH)


# %% [markdown] tags=["markdown-template:cafe-intro"]
# # ICE detainers, arrests, and detention outcomes in {COUNTY_NAME}
#
# This report examines ICE detainer requests sent to {JAIL_NAME}, arrests recorded in {COUNTY_NAME}, and subsequent detention paths and outcomes. Detainer requests and arrests cover the period from {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, the latest complete month in the available detainer source.
#
# {DETAINER_SENTENCE}
#
# This analysis is based on data from the [Deportation Data Project](https://deportationdata.org/); for a detailed description of the data and its definitions see [ICE core data codebook](https://deportationdata.org/docs/ice/codebook). For details on how we identified locations in {COUNTY_NAME}, along with caveats and limitations, see the frequently asked questions at the end of this document. Supporting data references, detailed methods, field definitions, and derivations are in the companion **{DATA_GUIDE_TITLE}**.
#

# %%
report_intro = render_markdown_template('cafe-intro', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# The template cell ends in blank lines; the report has always dropped them.
markdown(report_intro.rstrip(), 'cafe-intro')

# %%
markdown(WHAT_IS_A_DETAINER, "what-is-a-detainer")

# %% [markdown] tags=["markdown-template:cafe-question-1-heading"]
# ## 1. How many {JAIL_NAME} detainer requests are recorded?

# %%
question_1_heading = render_markdown_template('cafe-question-1-heading', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(question_1_heading, 'cafe-question-1-heading')


# %%
q1_monthly = query(f"""
    SELECT
        DATE_TRUNC('month', CAST(detainer_prepare_date AS DATE))::DATE AS month,
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id,
        COUNT(unique_identifier) - COUNT(DISTINCT unique_identifier) AS additional_identified_requests
    FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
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
    WHERE detention_facility_code = 'OAKLAMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{START_DATE:%Y-%m-%d}'
                                                     AND DATE '{END_DATE:%Y-%m-%d}'
""", con=con).iloc[0]
q1_source_audit = query(f"""
    SELECT
        COUNT(*) AS source_rows,
        COUNT(*) FILTER (WHERE COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)) AS duplicate_rows_excluded
    FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{START_DATE:%Y-%m-%d}'
                                                     AND DATE '{END_DATE:%Y-%m-%d}'
""", con=con).iloc[0]

q1_monthly['counting_grain'] = 'one row per complete calendar month'

fmt_table(q1_monthly.drop(columns='counting_grain'), title=f'Monthly {JAIL_NAME} Detainer Requests')


# %% [markdown] tags=["markdown-template:cafe-question-1-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE data records **{q1_requests:,} detainer requests** sent to {COUNTY_NAME} Jail. Repeated requests for the same person remain separate requests.

# %%
q1_requests = int(q1_period['request_count'])
q1_duplicates = int(q1_source_audit['duplicate_rows_excluded'])
q1_people = int(q1_period['identified_people'])
q1_requests_missing_person_id = int(q1_period['requests_missing_person_id'])

# %%
q1_summary = render_markdown_template('cafe-question-1-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q1_summary, 'cafe-question-1-summary')

# %%
import matplotlib.dates as mdates

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(q1_monthly['month'], q1_monthly['request_count'], marker='o', linewidth=2.2, color='#3569a8')
ax.set_title(f'{JAIL_NAME} detainer requests by month')
ax.set_xlabel('Detainer preparation month')
ax.set_ylabel('Deduplicated detainer requests')
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
figman.render(fig, Q1_FIGURE_PATH.stem,
               alt_text=f'Monthly {COUNTY_NAME} Jail detainer requests')

# %% [markdown] tags=["data-guide:introduction", "report_internal"]
# # {DATA_GUIDE_TITLE}
#
# This guide accompanies the {REPORT_NAME} {COUNTY_NAME} report. It documents supporting data, selection rules, field definitions, and derivations for the six numbered questions. The main report presents findings and reader-facing limitations.

# %% [markdown] tags=["data-guide:supporting-data", "report_internal"]
# ## Supporting data by report question

# %% [markdown] tags=["markdown-template:cafe-question-1-data-sheet-note", "data-guide:question-1", "report_internal"]
# {question_1_heading}
#
# The data sheet `{DETAINER_REQUESTS_TABLE}` contains one row per retained request, including the preparation date and month, person identifier, exact source fields, and duplicate flag.
#
# **Check this answer in the data sheets.** In `{DETAINER_REQUESTS_TABLE}`, count `request_id` to count requests, then group by `detainer_prepare_month` to reproduce the monthly line. Every row is one retained request, including requests with a blank person identifier. Count distinct nonblank `unique_identifier` values only when asking about people. Include all calendar months in the stated reporting period.


# %% [markdown] tags=["markdown-template:cafe-question-2-heading"]
# ## 2. What dispositions were recorded for the requests?

# %%
question_2_heading = render_markdown_template('cafe-question-2-heading', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(question_2_heading, 'cafe-question-2-heading')


# %%
q2_observed = query(f"""
    WITH filtered AS (
        SELECT
            DATE_TRUNC('month', CAST(detainer_prepare_date AS DATE))::DATE AS month,
            COALESCE(NULLIF(TRIM(detainer_lift_reason), ''), 'Missing / Unspecified') AS disposition,
            unique_identifier
        FROM detainers
        WHERE detention_facility_code = 'OAKLAMI'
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
    WHERE detention_facility_code = 'OAKLAMI'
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
        WHERE detention_facility_code = 'OAKLAMI'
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


# %% [markdown] tags=["markdown-template:cafe-question-2-summary"]
# ICE recorded **{q2_booked_request_count:,} of {q1_requests:,} requests ({q2_booked_request_share_pct:.1f}%) as booked into detention**, involving {q2_booked_identified_people:,} individuals. The remaining {q2_non_booked_requests:,} requests have another or missing recorded disposition.
#
# {q2_table_markdown}
#
#

# %%
q2_booked = q2_report_groups.loc[q2_report_groups['report_group'].eq('Booked into Detention')]
if len(q2_booked) != 1:
    raise RuntimeError('Expected exactly one Booked into Detention disposition row.')
q2_booked = q2_booked.iloc[0]
q2_declined = q2_report_groups.loc[q2_report_groups['report_group'].eq('Detainer Declined by LEA')]
q2_declined_requests = int(q2_declined['request_count'].iloc[0]) if len(q2_declined) else 0
q2_non_booked_requests = q1_requests - int(q2_booked['request_count'])
q2_other_source_labels = q2_period.loc[
    ~q2_period['disposition'].isin({'Booked into Detention', 'Detainer Declined by LEA', 'Missing / Unspecified'}),
    'disposition',
].tolist()
q2_other_labels_text = ', '.join(f'`{label}`' for label in q2_other_source_labels)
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
q2_booked_request_count = int(q2_booked['request_count'])
q2_booked_identified_people = int(q2_booked['identified_people'])
q2_booked_request_share_pct = float(q2_booked['request_share_pct'])

# %%
q2_summary = render_markdown_template('cafe-question-2-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q2_summary, 'cafe-question-2-summary')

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
figman.render(fig, Q2_FIGURE_PATH.stem,
               alt_text=f'{COUNTY_NAME} Jail detainer disposition groups')

# %% [markdown] tags=["markdown-template:cafe-question-2-data-sheet-note", "data-guide:question-2", "report_internal"]
# {question_2_heading}
#
# The data sheet `{DETAINER_REQUESTS_TABLE}` retains each request's exact `detainer_lift_reason` alongside the presentation `disposition_group`, preparation month, person identifier, and duplicate flag. It does not replace smaller source categories with `Other`.
#
# **Check this answer in the data sheets.** In `{DETAINER_REQUESTS_TABLE}`, group by `disposition_group` and count `request_id` to reproduce the period table and chart. Use `detainer_lift_reason` to inspect exact recorded reasons, and add `detainer_prepare_month` to examine change over time. For people, count distinct nonblank `unique_identifier` values within the selected group; do not add monthly person counts to obtain a period total.
#
#
# #### Selection and interpretation rules
#
# This analysis treats `Booked into Detention` as the operational measure of a request that ICE recorded as honored.
#
# The Deportation Data Project documents the detainer lift-reason field and cautions that it should not be read as direct evidence of a local agency's broader policy or actions; see its [detainer data release documentation](https://deportationdata.org/news/2026-09-08-detainers-release.html).
#
# The report's `Other` group combines {q2_other_labels_text} for presentation.
#
# The pie chart uses the same four period-level groups as the table. The exact denominator is {q1_requests:,} deduplicated requests.


# %% [markdown] tags=["markdown-template:cafe-question-3-heading"]
# ## 3. What criminality classifications were recorded for requests that resulted in ICE custody?

# %%
question_3_heading = render_markdown_template('cafe-question-3-heading', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(question_3_heading, 'cafe-question-3-heading')

# %% [markdown] tags=["report_internal"]
# This question describes the criminality classification ICE recorded when it prepared a detainer that was later recorded as `Booked into Detention`. The unit is a retained detainer request, summarized by the month of detainer preparation. Missing or unrecognized values remain visible as `Missing / Unknown`.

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
        WHERE detention_facility_code = 'OAKLAMI'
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
    WHERE detention_facility_code = 'OAKLAMI'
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


# %% [markdown] tags=["markdown-template:cafe-question-3-summary"]
# **{q3_no_conviction_requests:,} of the {q3_booked_requests:,} requests that resulted in ICE custody ({q3_no_conviction_pct:.1f}%) concerned people ICE classified as having no criminal conviction when the detainer was prepared.** Of those requests, {q3_pending_requests:,} involved pending criminal charges and {q3_other_requests:,} involved neither criminal charges nor convictions. Another {q3_convicted_requests:,} requests ({q3_convicted_pct:.1f}%) involved people classified as having a criminal conviction.
#
# {q3_table_markdown}
#
# The stacked bar chart shows how the recorded composition changes by detainer preparation month.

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
q3_summary = render_markdown_template('cafe-question-3-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q3_summary, 'cafe-question-3-summary')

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
ax.set_title('Criminality classifications for requests that resulted in ICE custody')
ax.set_xlabel('Detainer preparation month')
ax.set_ylabel('Detainer requests')
ax.set_xticklabels([q3_plot.index[position].strftime('%b\n%Y') for position in q3_tick_positions], rotation=0, fontsize=8)
ax.legend(title='ICE-recorded criminality', bbox_to_anchor=(1.02, 1), loc='upper left')
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
figman.render(fig, Q3_FIGURE_PATH.stem,
               alt_text='Monthly criminality classifications for requests that resulted in ICE custody')

# %% [markdown] tags=["markdown-template:cafe-question-3-data-sheet-note", "data-guide:question-3", "report_internal"]
# {question_3_heading}
#
# The chart and counts describe recorded classifications among requests with a recorded booked outcome. They do not establish why ICE took custody, whether the underlying charge led to detention, or a causal relationship between criminality and the outcome.
#
# **Check this answer in the data sheets.** Filter `{DETAINER_REQUESTS_TABLE}` to `detainer_lift_reason = Booked into Detention`. Group by `detainer_prepare_month` and `criminality_group` and count `request_id` to reproduce the stacked bars. For the period table, group by `criminality_group` and divide each request count by all requests remaining after the booked-outcome filter. Use the unmodified `detainer_prepared_criminality` to inspect what was grouped as missing or unknown.
#
#
# #### Selection and interpretation rules
#
# `Missing / Unknown` combines blank values and values outside the three documented source labels so that unclassified records remain in the denominator.


# %% [markdown] tags=["markdown-template:cafe-question-4-heading"]
# ## 4. How many ICE arrests are recorded in {COUNTY_NAME}, and how does this compare with CAFE's count?

# %%
question_4_heading = render_markdown_template('cafe-question-4-heading', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(question_4_heading, 'cafe-question-4-heading')

# %%
# Question 4: build the Oakland County arrest cohort and explicit local-jail evidence fields.
# The city-based cohort is the established Oakland methodology. Local-jail evidence
# is a separate, conservative label based on recorded landmark/method fields.
q4_arrests = county_arrests.loc[
    pd.to_datetime(county_arrests["apprehension_date"], errors="coerce").between(
        START_DATE, END_DATE, inclusive="both"
    )
].copy()
if q4_arrests.empty:
    raise RuntimeError(f"No accepted {COUNTY_NAME} arrest records are available in the {REPORT_NAME} reporting window.")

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

print(f"{REPORT_NAME} Q4 accepted {COUNTY_NAME} arrest records: {len(q4_arrests):,}")
print(f"{REPORT_NAME} Q4 identified people: {q4_arrests.unique_identifier.nunique():,}")
print(f"Records with explicit local-jail evidence: {int(q4_arrests.local_jail_record.sum()):,}")


# %%
# Link Oakland County Jail detainer requests by person identifier and classify
# the recorded preparation date relative to each arrest date.
q4_detainers = query("""
    SELECT unique_identifier, detainer_prepare_date, detainer_type,
           detainer_lift_reason, detention_facility, detention_facility_code,
           file_original AS detainer_file_original,
           sheet_original AS detainer_sheet_original,
           row_original AS detainer_row_original
    FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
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

# %% [markdown] tags=["markdown-template:cafe-question-4-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE data contains **{q4_records:,} arrest records involving {q4_people:,} identified people**.
#

# %%
q4_summary = render_markdown_template('cafe-question-4-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q4_summary, 'cafe-question-4-summary')

# %% [markdown] tags=["markdown-template:cafe-question-4-comparison"]
#
# ### Comparison to CAFE numbers
#
# From January 1, 2026 through {END_DATE:%B %-d, %Y}, ICE data shows  **{q4_2026_records:,} arrest records involving {q4_2026_people:,} identified people**. These figures are in the same general range as CAFE's approximate **609** {COUNTY_NAME} count.

# %%
q4_comparison = render_markdown_template('cafe-question-4-comparison', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q4_comparison, 'cafe-question-4-comparison')

# %%

# %%
# Question 4 visualization: monthly Oakland County arrest-record count.
# The local-jail subset is reserved for Question 5.
_q4_plot = q4_monthly.copy()
_q4_plot["month"] = pd.to_datetime(_q4_plot["month"])
fig, ax = plt.subplots(figsize=(12, 5.5))
x = np.arange(len(_q4_plot))
ax.bar(x, _q4_plot["arrest_records"], color="#315A7D", width=0.72)
ax.set_title(f"{COUNTY_NAME} ICE arrest records by month")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.set_xticks(x)
ax.set_xticklabels([month.strftime("%b\n%Y") for month in _q4_plot["month"]], rotation=0)
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
figman.render(fig, Q4_FIGURE_PATH.stem,
               alt_text=f'{COUNTY_NAME} ICE arrest records by month')

# %% [markdown] tags=["markdown-template:cafe-question-4-data-sheet-note", "data-guide:question-4", "report_internal"]
# {question_4_heading}
#
# The `{ARRESTS_TABLE}` data sheet preserves the arrest date, normalized city, original landmark, method, person identifier, source coordinates, duplicate flag, detainer candidate count, detainer dates, and recorded lift reasons.
#
# **Check this answer in the data sheets.** In `{ARRESTS_TABLE}`, count `arrest_id` by `apprehension_month` to reproduce the monthly chart. Filter `apprehension_date` to 2026 and count distinct nonblank `unique_identifier` values for the people comparison. Filter `any_detainer_booked_into_detention` to true for the booked-detainer overlap. To inspect candidate matches, use `{ARREST_DETAINER_MATCHES_TABLE}`, which contains both events' dates and source fields; count distinct `arrest_id` because one arrest can have several candidate requests.
#
#
# #### Selection and interpretation rules
#
# These are ICE arrest records whose normalized apprehension city maps to {COUNTY_NAME} in the reviewed place-to-county method.
#
# The matched and ambiguous records are classified in the detail data sheet by detainer date relative to the arrest: before, same date, after, or ambiguous when multiple detainer candidates exist.
#
# The comparison is meaningful only after checking the date range, {LOCALITY_NAME} place-to-county assignment, overlapping city matches, duplicate exclusions, and unresolved or missing geography.
#
#
#
# A city matching multiple counties is included in each matching county cohort, so county totals can overlap and should not be summed as unique arrests; the city name alone does not identify the county of an individual arrest.


# %% [markdown] tags=["markdown-template:cafe-question-5-heading"]
# ## 5. What ICE arrests are recorded in local jails?

# %%
question_5_heading = render_markdown_template('cafe-question-5-heading', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(question_5_heading, 'cafe-question-5-heading')

# %%
# Question 5: classify the Oakland County arrest cohort around Oakland County Jail.
q5_source = q4_arrests.copy()
Q5_JAIL_COLUMN_SUFFIX = JAIL_NAME.lower().replace(" ", "_").replace("-", "_")
Q5_JAIL_SHARE_COLUMN = f"{Q5_JAIL_COLUMN_SUFFIX}_share_pct"
Q5_JAIL_RECORDS_COLUMN = f"arrest_records_{Q5_JAIL_COLUMN_SUFFIX}"
_landmark = q5_source["arrest_landmark"].fillna("").astype(str).str.upper()
_method = q5_source["arrest_method"].fillna("").astype(str).str.upper()

q5_source["q5_jail_group"] = np.select(
    [
        _landmark.str.contains(JAIL_LANDMARK, na=False),
        _landmark.str.contains("WAYNE COUNTY JAIL", na=False),
        _method.eq("CUSTODIAL ARREST"),
    ],
    [
        JAIL_NAME,
        "Other named jail",
        "Other Custodial Arrest",
    ],
    default="No explicit local-jail reference",
)

q5_group_order = [
    JAIL_NAME,
    "Other named jail",
    "Other Custodial Arrest",
    "No explicit local-jail reference",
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
q5_monthly[Q5_JAIL_SHARE_COLUMN] = (
    100 * q5_monthly[Q5_JAIL_RECORDS_COLUMN]
    / q5_monthly["total_arrest_records"].replace(0, np.nan)
).round(1)

# Each monthly category must reconcile to the full Oakland County cohort.
_category_cols = [f"arrest_records_{g.lower().replace(' ', '_').replace('-', '_')}" for g in q5_group_order]
if not (q5_monthly["total_arrest_records"] == q5_monthly[_category_cols].sum(axis=1)).all():
    raise RuntimeError("Question 5 jail categories do not reconcile to the monthly arrest cohort.")
fmt_table(q5_monthly, title=f"{COUNTY_NAME} ICE Arrest Records by Jail Evidence Category")


# %% [markdown] tags=["markdown-template:cafe-question-5-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE reported **{q5_records:,} arrest records identifying {q5_people:,} individuals**. **{q5_jail_records:,} records ({q5_jail_share:.1f}%) involving {q5_jail_people:,} individuals name {COUNTY_NAME} Jail** as the location of arrest.

# %%
# Record the completed Question 5 narrative.
q5_records = int(q5_monthly["total_arrest_records"].sum())
q5_people = q5_source["unique_identifier"].nunique()
q5_missing_person_ids = int(q5_source["unique_identifier"].isna().sum())
q5_jail_records = int(q5_source["q5_jail_group"].eq(JAIL_NAME).sum())
q5_jail_people = q5_source.loc[q5_source["q5_jail_group"].eq(JAIL_NAME), "unique_identifier"].nunique()
q5_other_named_records = int(q5_source["q5_jail_group"].eq("Other named jail").sum())
q5_custodial_records = int(q5_source["q5_jail_group"].eq("Other Custodial Arrest").sum())
q5_no_reference_records = int(q5_source["q5_jail_group"].eq("No explicit local-jail reference").sum())
q5_jail_share = 100 * q5_jail_records / q5_records if q5_records else float("nan")

# %%
q5_summary = render_markdown_template('cafe-question-5-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q5_summary, 'cafe-question-5-summary')

# %%
# Question 5 visualization: monthly arrest records by jail evidence category.
_q5_plot = q5_monthly.copy()
_q5_plot["month"] = pd.to_datetime(_q5_plot["month"])
x = np.arange(len(_q5_plot))
fig, ax = plt.subplots(figsize=(12, 5.5))
bottom = np.zeros(len(_q5_plot))
_q5_colors = {
    JAIL_NAME: "#D89B4A",
    "Other named jail": "#8B5E83",
    "Other Custodial Arrest": "#5A8F9E",
    "No explicit local-jail reference": "#B8C4CE",
}
for group in q5_group_order:
    column = f"arrest_records_{group.lower().replace(' ', '_').replace('-', '_')}"
    values = _q5_plot[column].to_numpy()
    ax.bar(x, values, bottom=bottom, color=_q5_colors[group], width=0.72, label=group)
    bottom += values
ax.set_title(f"{COUNTY_NAME} ICE arrest records by jail evidence category")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.set_xticks(x)
ax.set_xticklabels([month.strftime("%b\n%Y") for month in _q5_plot["month"]])
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.grid(True, axis="y", alpha=0.3)
ax.legend(loc="upper left", frameon=False)
fig.tight_layout()
figman.render(fig, Q5_FIGURE_PATH.stem,
               alt_text=f'{COUNTY_NAME} ICE arrest records by jail evidence category')

# %% [markdown] tags=["markdown-template:cafe-question-5-data-sheet-note", "data-guide:question-5", "report_internal"]
# {question_5_heading}
#
# The data sheet `{ARRESTS_TABLE}` contains the monthly arrest fields, all four jail-evidence categories, the underlying landmark, method, city, person identifier, and source fields for manual review.
#
# This is a documented classification of ICE-recorded arrest fields. It does not establish who requested, authorized, or caused an arrest, and `Custodial Arrest` does not identify a specific facility.
#
# **Check this answer in the data sheets.** In `{ARRESTS_TABLE}`, group by `apprehension_month` and `arrest_setting` and count `arrest_id` to reproduce the stacked chart. Filter `arrest_setting` to `{JAIL_NAME}` to examine that jail; keep `Other named jail` separate. Review `event_landmark` and `apprehension_method` to check the classification.
#
#
#
# **Identifier completeness.** {q5_missing_person_ids:,} arrest records lack a person identifier.
#
# This question focuses on the {JAIL_NAME} signal within the county-wide {LOCALITY_NAME} arrest cohort. It separates records with a named {JAIL_NAME} landmark, the one other named jail in the cohort, other `Custodial Arrest` records, and records with no explicit local-jail reference. The last category does not mean a street arrest; it means the recorded fields do not identify a jail under these rules.


# %% [markdown] tags=["markdown-template:cafe-question-6-heading"]
# ## 6. What happens to people detained by ICE in {COUNTY_NAME}?

# %%
question_6_heading = render_markdown_template('cafe-question-6-heading', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(question_6_heading, 'cafe-question-6-heading')

# %%
# Question 6: build one journey per accepted Oakland County arrest.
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
_landmark = q6_arrests["arrest_landmark"].fillna("").astype(str).str.upper()
_city = q6_arrests["arrest_city"].fillna("").astype(str).str.strip()
q6_arrests["start_location"] = np.select(
    [_landmark.str.contains(JAIL_LANDMARK, na=False), _city.ne("")],
    [JAIL_NAME, _city],
    default="Unknown",
)
# Keep the raw mutually exclusive location in the data sheet, but group the
# long tail of city labels in the figure so the entry column remains readable.
_special_start_locations = {JAIL_NAME, "Unknown"}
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
# Question 6 Sankey: use the same linked-stint journey structure as the Oakland Sankey.

# Restrict the established long-form journey table to the CAFE arrest cohort.
# This retains every linked detention stint and the shared endpoint logic.
_q6_ids = set(q6_arrests["journey_id"].dropna())
q6_chart_journeys = q6_canonical_journeys.copy()
if q6_chart_journeys.empty:
    raise RuntimeError(f"No established {LOCALITY_NAME} journeys matched the {REPORT_NAME} Question 6 arrest cohort.")

# Replace the apprehension labels and explicitly group the long tail before
# summarizing. Keep Oakland County Jail visible independently of the city cutoff.
_q6_start_by_journey = q6_arrests.set_index("journey_id")["start_location_display"].to_dict()
_q6_apprehensions = q6_chart_journeys["event_type"].eq("apprehension")
q6_chart_journeys.loc[_q6_apprehensions, "location"] = q6_chart_journeys.loc[_q6_apprehensions, "journey_id"].map(_q6_start_by_journey)
q6_chart_journeys.loc[_q6_apprehensions, "facility_code"] = None

_q6_special_entries = {JAIL_NAME, "Unknown"}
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


total = q6_chart_journeys.loc[q6_chart_journeys.stop_order.eq(0), "journey_id"].nunique()


# %% [markdown] tags=["markdown-template:cafe-question-6-summary"]
# **{q6_people:,} individuals** enter the ICE deportation pipeline in this analysis, with {q6_jail_starts:,} of their journeys beginning in {COUNTY_NAME} Jail, and {q6_journeys_with_first_detention_stint:,} resulting in ICE detention.
#
# For most people in this group, the detention journey ended in removal: **ICE recorded removals in {q6_removed:,} of the {q6_journey_records:,} journeys ({q6_removed_pct:.1f}%)**. Another {q6_bonded:,} ended with release on bond. Other endings included voluntary departure, court orders, and transfers to another agency. For {q6_exit_unknown:,} journeys, the available records do not show how detention ended.
#
# {q6_outcome_table_markdown}
#
# The analysis period ends on {END_DATE:%B %-d, %Y}. The linked detention records contain events through **{q6_latest_detention_event:%B %-d, %Y}**, the latest event date observed in these records.
#
# The diagram shows the facilities people passed through. **{q6_north_lake_first:,} journeys have North Lake Correctional Facility as their first linked detention stint.** It displays up to three detention stints; {q6_truncated_paths:,} journeys continue into “Later stints (not shown).” Their paths are truncated in the diagram, but their final recorded outcomes are included in the totals above.
#
# {q6_outcome_table_markdown}
#

# %%
# Add the completed Question 6 journey narrative.
q6_people = q6_journeys["unique_identifier"].dropna().nunique()
q6_journeys_with_first_detention_stint = q6_chart_journeys.loc[
    q6_chart_journeys["event_type"].eq("detention") & q6_chart_journeys["stop_order"].eq(1), "journey_id"
].nunique()
q6_jail_starts = int(q6_journeys["start_location"].eq(JAIL_NAME).sum())
q6_journey_records = len(q6_journeys)
q6_excluded_arrests = len(q4_arrests) - q6_journey_records
q6_missing_person_ids = int(q4_arrests['unique_identifier'].isna().sum())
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
q6_latest_event_text = (
    f'{q6_latest_detention_event:%B %-d, %Y}'
    if pd.notna(q6_latest_detention_event) else 'an unavailable latest event date'
)

# %%
q6_summary = render_markdown_template('cafe-question-6-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q6_summary, 'cafe-question-6-summary')

# %%
q6_fig = create_journey_sankey(
    q6_flows, total,
    title=f"{COUNTY_NAME} arrest-to-ICE-detention journeys",
    footnote="Width = arrest journeys. Starts use the recorded arrest landmark or city; less-common locations are grouped as Other.\nGray nodes are recorded outcomes. Up to three detention stints are shown. A recorded sequence is not proof of causation.",
    first_stage_label="Entry location",
)
if q6_fig is None:
    raise RuntimeError(f"No flows were available to draw the {LOCALITY_NAME} {REPORT_NAME} journey Sankey.")
figman.render(q6_fig, Q6_JOURNEY_FIGURE_PATH.stem,
               alt_text=f"{COUNTY_NAME} arrest-to-ICE-detention journeys")
print(f"Question 6 linked-stint journeys: {total:,}")

# %% [markdown] tags=["markdown-template:cafe-question-6-data-sheet-note", "data-guide:question-6", "report_internal"]
# {question_6_heading}
#
# The data sheet `{ARRESTS_TABLE}` contains one row per arrest record, with journey information where a journey could be constructed: starting location, detainer relationship, canonical journey location labels, and terminal outcome. The data sheet `{DETENTION_STINTS_TABLE}` contains the linked facility stints and transfers. Outcomes use a combined hierarchy: a recorded departure, an open detention record, a recorded release or transfer, and `Unknown` when the available fields do not support a clearer label. These are observed administrative sequences, not proof that a detainer or local agency caused a later arrest, detention, transfer, or departure.
#
# **Check this answer in the data sheets.** Filter `{ARRESTS_TABLE}` to `journey_status = Included`. Count `journey_id` by `entry_location` to check the first column. For any band, group adjacent pairs among `entry_location`, `stint_1_location`, `stint_2_location`, `stint_3_location`, and `remaining_location`, then count `journey_id`, excluding blank labels. Use `{DETENTION_STINTS_TABLE}` for an ungrouped facility view: filter to one `stint_order` and count `journey_id` by `detention_facility` and `state`, or follow one journey across orders. Counting stint rows counts facility visits, not arrests or unique people.
#
#
# #### Selection and interpretation rules
#
# Each arrest remains a separate journey, even when the same person appears more than once.
#
# Starts use the recorded jail landmark, otherwise the recorded city or Unknown.
#
# Leading facilities and cities remain visible; less-common locations are grouped by state.


# %%
# Four self-contained event tables support the complete CAFE report.
from deportation.cafe_tables import (
    build_detainer_requests, build_arrests, build_stints, build_matches,
)
# Keep all available dates for candidate matching; restrict requests only when
# building the reporting-window request sheet. Missing person IDs remain there.
handoff_detainers = query("""
    SELECT * FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
""", con=con)
# Shared field contracts document the common source data and export structure.
from deportation.locality_tables import build_locality_table_specs

handoff_tables = {}
handoff_table_specs = build_locality_table_specs(
    table_prefix=TABLE_PREFIX,
    locality_name=LOCALITY_NAME,
    county_name=COUNTY_NAME,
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
    handoff_tables[ARRESTS_TABLE], handoff_detainers, table=handoff_table_specs[ARREST_DETAINER_MATCHES_TABLE], return_table=True,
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


# %% tags=["table_example"]
# Small example of the metadata-aware Table interface.
# The production builders will register each field beside its calculation.
from deportation.table_metadata import Column, Table

_example_table = Table(
    "table_example",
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
# Export the validated, previewed sheets. Dates use ISO notation and source
# timestamp timezone offsets remain available in date-time columns.
for _sheet_name, _sheet in handoff_tables.items():
    if _sheet_name in handoff_table_specs:
        handoff_table_specs[_sheet_name].to_csv(_sheet, HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    else:
        _sheet.to_csv(HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    print(f'Wrote {HANDOFF_PATHS[_sheet_name]}')


# The first production table owns separate definition and derivation documents.
import shutil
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


# %% [markdown] tags=["report_internal"]
# #### Generate CAFE handoff artifacts
#
# Assemble the CAFE report and convert it to DOCX after all six question sections have run.

# %% [markdown]
# ## Frequently asked questions

# %%
# Prepare the report-specific values used by the copied FAQ.
faq_dispositions = q2_report_groups.set_index('report_group')['request_count']
faq_missing_count = int(faq_dispositions.get('Missing / Unspecified', 0))
faq_other_count = int(faq_dispositions.get('Other', 0))
faq_other_reason_bullets = '\n'.join(
    f'  - `{label}`' for label in q2_other_source_labels
)

# %% [markdown] tags=["markdown-template:cafe-faq"]
# **What period does the report cover?** Detainer requests and arrests cover {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}. Linked detention records contain events through {q6_latest_event_text}. Follow-up varies; that date does not establish complete follow-up for every person.
#
# **Do the county totals identify exact arrest locations?** No. County assignment is based on recorded city names. Cities can span county boundaries, so county totals may overlap. The county cohort differs from records explicitly naming {JAIL_NAME}.
#
# **Do these findings establish what the county caused?** No. These are ICE-recorded classifications and administrative sequences, not independent findings about local policy, legal validity, or causation. Other or missing detainer outcomes should not all be interpreted as honored or refused.
#
# **What do detainer dispositions establish?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes the recorded reason a detainer was lifted. The field records ICE's disposition; it does not by itself establish local agency policy or every action taken by a jail.
#
# - **`Booked into Detention`** — {q2_booked_request_count:,} requests. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say this indicates ICE took custody of the person subject to the detainer.
# - **`Detainer Declined by LEA`** — {q2_declined_requests:,} requests. The release notes say this indicates the local agency did not comply with the detainer.
# - **`Missing / Unspecified`** — {faq_missing_count:,} requests have a blank reason. The [DDP FAQ](https://deportationdata.org/docs/ice.html) notes that a blank may mean the person remains in criminal custody, the detainer was not honored, or ICE has not yet updated the record.
# - **`Other`** — {faq_other_count:,} requests with these exact source labels:
# {faq_other_reason_bullets}
#  - These source labels are retained separately in the data sheets. The presentation group does not mean all of these requests were honored or refused.
#
# **How are requests, people, and duplicates counted?** The reporting window contains {q1_requests:,} retained requests identifying {q1_people:,} distinct people, including {q1_requests_missing_person_id:,} requests without a person identifier. Request totals count retained records; person totals count distinct nonblank `unique_identifier` values. One person may have multiple requests or appear in multiple months or dispositions, so monthly or category-level person counts should not be added to obtain a period total. The source duplicate flag excludes {q1_duplicates:,} rows. A disposition literally labeled `Duplicate` is an ICE-recorded outcome and is separate from the source duplicate flag.
#
# {BOOKED_IS_NOT_DEPORTED_FAQ}
#
# {OAKLAND_COUNTS_DIFFER_FAQ}
#
# **Where are the detailed definitions and calculation rules?** See the companion **{DATA_GUIDE_TITLE}**, organized under the same questions as this report.

# %%
report_faq = render_markdown_template('cafe-faq', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(report_faq, 'cafe-faq')

# %%
# Every figure and table the report names is written below; check the data sheets exist.
for required_path in HANDOFF_PATHS.values():
    if not required_path.exists():
        raise FileNotFoundError(f'Missing {REPORT_NAME} handoff artifact: {required_path}')

report_data_table_lines = [
    '## Data Tables',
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
        f'Data sheet: `{_table_name}`',
        f'Column definitions: `{_table_name}_definitions`',
        f'Column derivations: `{_table_name}_derivations`',
        '', '#### Column definitions', '',
        _table_spec.docs_to_output(template='* **{{column_name}}**: {{column_description}}'),
        '', '#### Column derivations', '',
        _table_spec.docs_to_output(template='* **{{column_name}}**: {{column_derivation}}'),
        '',
    ])
report_data_tables = '\n'.join(report_data_table_lines).rstrip()

# %%
INPUT_SOURCES = inputs.sources_markdown()  # where each input this report read came from, for the guide below
GUIDE_REPRODUCE_REF = "reproduce-v2"  # the tag of this repository that holds the hosted script
GUIDE_REPRODUCE_SECTION = reproduce_section(REPRODUCE_PUBLICATION, GUIDE_REPRODUCE_REF)  # "" unless the run was given a publication

# %% [markdown] tags=["data-guide:methods", "report_internal"]
# ## Methods and source records
#
# ### Where the input data came from
#
# The report read only the files listed below. The run's `manifest.json` records each file's SHA-256 and where it came from.
#
# {INPUT_SOURCES}
#
# **What period does the report cover?** Detainer requests and arrests cover {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}. The end date is the last day of the latest complete month with {JAIL_NAME} detainer data. Requests are selected by detainer preparation date and arrests by arrest date within the same period. Linked detention records are followed beyond the arrest cutoff and contain events through {q6_latest_event_text}. Follow-up varies by arrest date; the latest observed event does not establish complete follow-up for every person.
#
# **How did we identify {JAIL_NAME} detainer requests?** The analysis selects detainer records with facility code `OAKLAMI` and excludes source rows marked by `duplicate_drop_row`. The request cohort is facility-based; the county arrest cohort is selected separately using apprehension cities. Review `detention_facility_code`, `detainer_prepare_date`, and source coordinates in `{DETAINER_REQUESTS_TABLE}`.
#
# **How were {COUNTY_NAME} arrest incidents assigned to the county?** Arrests are assigned using the apprehension city, the Missouri Census Data Center's 2020 U.S. place-to-county crosswalk (available through its [geographic reference page](https://mcdc.missouri.edu/geography/reference/)), and project-maintained Michigan aliases. {COUNTY_NAME}'s FIPS code in this analysis is `{COUNTY_FIPS}`. A record whose normalized city maps to multiple counties is included in every matching county cohort. County totals can overlap and should not be summed as unique arrests; the city name alone does not establish which county an individual arrest occurred in. Missing or unmatched cities are outside this cohort. The reference files are `data/geography/mi_place_aliases.csv` and `data/geography/us_place_to_county_2020_mcdc.csv` in the project. These are name-based assignments, not exact arrest-address geocoding or residence measures. Review `apprehension_city_common_case`, `county_status`, `candidate_counties`, `match_type`, and source coordinates in `{ARRESTS_TABLE}`.
#
# **Why are the county arrest and named-jail counts different?** The county arrest cohort is assigned using the recorded apprehension city and geographic references. The named-jail count is separate and requires the recorded arrest landmark to name the jail. A record naming neither jail can still belong to the city-based {COUNTY_NAME} cohort. A conflicting landmark does not replace the recorded city for county assignment.
#
# **What do detainer dispositions establish?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes the recorded reason a detainer was lifted. The field records ICE's disposition; it does not by itself establish local agency policy or every action taken by a jail.
#
# - **`Booked into Detention`** — {q2_booked_request_count:,} requests. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say this indicates ICE took custody of the person subject to the detainer.
# - **`Detainer Declined by LEA`** — {q2_declined_requests:,} requests. The release notes say this indicates the local agency did not comply with the detainer.
# - **`Missing / Unspecified`** — {faq_missing_count:,} requests have a blank reason. The [DDP FAQ](https://deportationdata.org/docs/ice.html) notes that a blank may mean the person remains in criminal custody, the detainer was not honored, or ICE has not yet updated the record.
# - **`Other`** — {faq_other_count:,} requests with these exact source labels:
# {faq_other_reason_bullets}
#  - These source labels are retained separately in the data sheets. The presentation group does not mean all of these requests were honored or refused.
#
# Candidate arrest-detainer overlaps use recorded person identifiers and dates; they show association and timing, not that a detainer caused an arrest or that a county action enabled it. The exact disposition remains in `detainer_lift_reason` in `{DETAINER_REQUESTS_TABLE}` and `{ARREST_DETAINER_MATCHES_TABLE}`.
#
# **How are requests, people, and duplicates counted?** The reporting window contains {q1_requests:,} retained requests identifying {q1_people:,} distinct people, including {q1_requests_missing_person_id:,} requests without a person identifier. Request totals count retained records; person totals count distinct nonblank `unique_identifier` values. One person may have multiple requests or appear in multiple months or dispositions, so monthly or category-level person counts should not be added to obtain a period total. The source duplicate flag excludes {q1_duplicates:,} rows. A disposition literally labeled `Duplicate` is an ICE-recorded outcome and is separate from the source duplicate flag.
#
# **What does the criminality classification show?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes the three source categories recorded in `detainer_prepared_criminality`:
#
# - **`1 Convicted Criminal`** — at least one criminal conviction.
# - **`2 Pending Criminal Charges`** — no conviction and at least one criminal charge.
# - **`3 Other Immigration Violator`** — no charges or convictions.
# - **`Missing / Unknown`** — this report's group for blank values or values outside the three recognized source labels.
#
# These are ICE-recorded classifications at detainer preparation, not independent findings by this report. Counts describe requests with a recorded `Booked into Detention` outcome; they do not establish why ICE took custody or whether a charge led to detention. Review `detainer_prepared_criminality` and `criminality_group` in `{DETAINER_REQUESTS_TABLE}`.
#
# **How were jail locations identified in the arrest chart?** The analysis labels a record {JAIL_NAME} when the arrest landmark contains `{JAIL_LANDMARK}`, and Other named jail when it contains `WAYNE COUNTY JAIL`. Remaining records whose apprehension method is `Custodial Arrest` form a separate category. Records meeting none of these conditions have `No explicit local-jail reference`; that label does not establish that an arrest occurred on the street. Review the original `event_landmark` and apprehension method fields in `{ARRESTS_TABLE}`.
#
# **How were arrest-to-detention journeys identified, and what do they show?** Starting locations use {JAIL_NAME} when the arrest landmark names the jail, otherwise the recorded city, or Unknown when neither is available. A matched detainer does not determine the starting location. City-only starts do not identify a specific facility. Arrests are linked to stays within the source matching window described in the [DDP codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays). A stay is a continuous detention episode that may contain multiple facility stints; a journey follows one accepted county arrest into its linked stay and stints. Journey IDs require a person identifier and source-row coordinates. Of {q4_records:,} arrest records, {q6_excluded_arrests:,} could not be included in journey construction; {q6_missing_person_ids:,} arrest records lack a person identifier. Excluded records remain included in arrest totals.
#
# A journey may end at apprehension when no stay is linked, and some stays have no successfully matched arrest. Booking can precede the recorded apprehension. Ties or missing event times make event order uncertain; the journey records retain quality flags and the chart uses the constructed event order. Source-flagged duplicates are excluded, but repeated facility visits remain. Later facilities may be outside {COUNTY_NAME}. The diagram shows at most three detention stints, while the outcome table follows complete recorded journeys, including outcomes beyond that limit. Outcomes use the recorded departure, open-record, and release/transfer fields, with an unknown ending when the fields do not support a clearer label. These are administrative sequences, not proof that a detainer or local agency caused an arrest, detention, transfer, release, or departure.
#
# **How can I check the source records behind a classification?** The companion data sheets retain relevant original fields and source file, sheet, and row coordinates. Use `{DETAINER_REQUESTS_TABLE}` for facility selection, criminality, and dispositions; `{ARRESTS_TABLE}` for county and jail classification and journey summaries; `{DETENTION_STINTS_TABLE}` for linked facility visits; and `{ARREST_DETAINER_MATCHES_TABLE}` for candidate comparisons. The paired definitions and derivations documents explain each field. Counts describe recorded events and do not establish legal validity, intent, residence, or causation.{GUIDE_REPRODUCE_SECTION}

# %% [markdown] tags=["data-guide:source-sheet-references", "report_internal"]
# ## Additional source-sheet references
#
# The four companion data sheets are `{DETAINER_REQUESTS_TABLE}`, `{ARRESTS_TABLE}`, `{DETENTION_STINTS_TABLE}`, and `{ARREST_DETAINER_MATCHES_TABLE}`; each is self-contained at its stated row grain.
#
# The accompanying data sheets retain month, distinct-person, and identifier-audit fields so the trends and denominators can be checked.
#
# The data sheet `{DETAINER_REQUESTS_TABLE}` contains the preparation date and month, exact source criminality label, `criminality_group`, and lift reason for every request.
#
# The data sheet `{ARRESTS_TABLE}` gives one row per retained arrest, including the arrest date and month, normalized city, county classification, and person identifier.
#
# The same `{ARRESTS_TABLE}` data sheet retains the recorded landmark, apprehension method, and local-jail classification.
#
# The exact disposition remains in `detainer_lift_reason` in `{DETAINER_REQUESTS_TABLE}` and `{ARREST_DETAINER_MATCHES_TABLE}`.

# %% [markdown] tags=["data-guide:data-tables", "report_internal"]
# {report_data_tables}

# %%
# Render after all calculations; the exporter writes the companion guide from these sections.
for section_name, section_text in render_tagged_markdown_cells(
    'data-guide', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH,
):
    emit({"kind": "guide", "name": section_name, "text": section_text}, **{"text/markdown": section_text})

# %% [markdown] tags=["report_internal"]
# # Internal: Report final output

# %% tags=["report_internal"]
session.write(report, ANALYSIS_DIR, guide_stem=DATA_GUIDE_STEM)
for required_path in [Q1_FIGURE_PATH, Q2_FIGURE_PATH, Q3_FIGURE_PATH, Q4_FIGURE_PATH, Q5_FIGURE_PATH, Q6_JOURNEY_FIGURE_PATH]:
    if not required_path.is_file():
        raise FileNotFoundError(f'Missing {REPORT_NAME} handoff artifact: {required_path}')
print(f'Wrote {REPORT_PATH}')
