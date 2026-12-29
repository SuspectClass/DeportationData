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
# # Oakland County and Detention Network — Pax Report
#
# This standalone notebook prepares the shared Oakland arrest/journey data, performs the Pax network analyses, and generates the Pax report and companion artifacts.
#
#
# Scope varies by question: Oakland County Jail starts, arrest origins for four selected Michigan county jails (including arrests outside Michigan), the Willow Run source assessment, same-stay timing to North Lake, and selected-facility population comparisons. This is not a comprehensive statewide arrest count. The shared Oakland cohort below supports separate companion exports and does not restrict the network questions.

# %% [markdown] tags=["report_internal"]
# ## Internal: Setup

# %% tags=["parameters"]
# A snapshot or automated run injects every value here. Interactively the defaults apply:
# inputs come from the registry's input_root, the report goes to ../exports/analysis-1.
PROJECT_ROOT = ".."
INPUT_ROOT = None
OUTPUT_ROOT = None  # the report's own folder, used when AUTOMATED_RUN is True
TEMPLATE_NOTEBOOK_PATH = None  # the .ipynb being executed
REPORT_CONFIG = "config/reports.toml"
REPORT_ID = "analysis-1"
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
    else Path(NOTEBOOK_DIR) / "pax_report.ipynb"
)

# Import project utilities
from deportation.config import (
    CODE_DIR,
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
    get_oakland_county_summary,
    fmt_table,
)

REPORT_NAME = 'Pax'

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
    county_jail_utilization_path = inputs.file(REFERENCE_INPUTS['county_jail_utilization'])
except FileNotFoundError as error:
    raise FileNotFoundError(
        f"{error}\nDownload the Deportation Data Project ICE files from {SOURCE_DATA_URL} "
        "and place the five core Parquet files in parquet/ beside this repository; the reference "
        "files go under data/ and County Jails/ (see the README), then rerun the notebook."
    ) from error

# Plotting & Display Configuration
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['figure.figsize'] = (11, 5)
plt.rcParams['font.size'] = 11

# Reproducible tab-separated exports for spreadsheet review. The export cell
# creates this directory when it runs; no files are written during setup.
EXPORT_DIR = str(OUTPUT_DIRECTORY)
EXPORT_FILES = {
    "oakland_arrest_journeys": "oakland_arrest_journeys.tsv",
    "four_county_jail_admissions": "four_county_jail_admissions.tsv",
    "facility_daily_population": "facility_daily_population.tsv",
    "oakland_detainers": "oakland_detainers.tsv",
}
SANKEY_PNG_PATH = os.path.join(EXPORT_DIR, "oakland_arrest_journeys_sankey.png")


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
# The opening cells select Michigan arrest records by `apprehension_city_common_case` using the Missouri Census Data Center crosswalk and the project alias table. County candidates are counted **before** selecting Oakland (`county_fips = '26125'`). Records whose normalized city matches multiple counties are included in every matching county cohort and shown below for audit; county totals can overlap.
#
# - **Arrest cohort:** `oakland_arrests` is a pandas DataFrame of source arrests assigned to Oakland by the place-to-county lookup, including ambiguous city matches, and excluding source-flagged duplicate rows. A record with an ambiguous city may also appear in another county report. No landmark fallback is applied; a shared label such as `ERO STREET ARREST` cannot expand the cohort.
# - **Transfer pipeline:** the exact source arrests in this DataFrame are followed through linked stays and stints. Downstream detention facilities may be outside Oakland County.
# - **Detainers:** requests are a separate dataset, selected using Oakland facility identifiers and names in the Detainers subsection. They do not use the arrest cohort.
#
# Township aliases retain `match_type = 'township_or_unincorporated'`. They support county assignment but are not incorporated Census places. These are name-based assignments using 2020 reference geography, not exact arrest-address geocoding. Missing or unmatched cities are outside this cohort.

# %%
from deportation.locality_reports import Locality, get_locality_arrest_cohort

# Shared arrest-date controls apply to the cohort, exclusions table, and journeys.
oakland_locality = Locality(
    county_fips="26125",
    state_abbreviation="MI",
    state_name="MICHIGAN",
    alias_view="mi_place_aliases",
)
oakland_start_date = None
oakland_end_date = None
oakland_cohort = get_locality_arrest_cohort(
    oakland_locality,
    start_date=oakland_start_date, end_date=oakland_end_date, con=con,
)
oakland_candidates = oakland_cohort.candidates
oakland_arrests = oakland_cohort.accepted
oakland_ambiguous_arrests = oakland_cohort.ambiguous
oakland_duplicate_arrests = oakland_cohort.duplicates

print(f"Candidate arrest records: {len(oakland_candidates):,}")
print(f"Included with multiple candidate counties: {len(oakland_ambiguous_arrests):,}")
print(f"Excluded source-flagged duplicate records: {len(oakland_duplicate_arrests):,}")
print(f"Accepted Oakland arrest records (oakland_arrests): {len(oakland_arrests):,}")


# %% [markdown] tags=["report_internal"]
# ## Internal: Arrests included in multiple candidate counties
#
# The table shows **every nonduplicate source arrest record** in the selected date range whose city matches Oakland and at least one other county. These records are included in `oakland_arrests` and its journey/Sankey analysis, and may also appear in other matching county cohorts.
#
# Fenton and Northville are current examples; the list is derived from the full crosswalk rather than hard-coded. The recorded landmarks are shown as context and do not override the city match. Census population shares cannot locate an individual arrest. Rows count arrest records, not distinct people; the DataFrame retains all original fields, including person identifiers, duplicate flags, and source coordinates.

# %%
print(f"Arrest records included in multiple candidate counties: {len(oakland_ambiguous_arrests):,}")
if oakland_ambiguous_arrests.empty:
    print("No ambiguous-county arrest records in the selected date range.")
else:
    ambiguous_table = oakland_ambiguous_arrests[[
        "apprehension_date", "apprehension_city_original", "event_landmark",
        "candidate_counties", "county_assignment_note",
    ]].rename(columns={
        "apprehension_date": "Arrest date",
        "apprehension_city_original": "Recorded city",
        "event_landmark": "Recorded landmark",
        "candidate_counties": "Candidate counties",
        "county_assignment_note": "County assignment note",
    }).reset_index(drop=True)
    # Show every row and the full assignment note; do not truncate this audit table.
    with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
        display(ambiguous_table)

# %% [markdown] tags=["report_internal"]
# ## Internal: Oakland County arrest-linked journeys
#
# The cells below use the exact source rows in `oakland_arrests`, then fetch their linked detention stays and stints. DuckDB reads the large Parquet files; the selected journeys are returned as a pandas DataFrame. A **journey** is one source arrest and its linked detention stay; one person may have multiple journeys.
#
# `oakland_journeys` retains every recorded stint, source ID, facility code, and timestamp.
#
# Links come from the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays): arrests are matched within a window around stay entry. Apprehension is displayed as stage 0, but booking can precede the recorded arrest. Stints are ordered by entry time; ties or missing times are flagged, with deterministic ordering for inspection. The chart excludes those uncertain sequences by default. Source duplicate flags are applied; repeated visits to the same facility are retained.
#
# **Scope:** stays linked to the accepted Oakland arrest cohort above, including records with ambiguous city-to-county matches. Those records are included in every matching county cohort even if they share a landmark with an otherwise unambiguous arrest.
#
# A **stay** is a continuous detention episode. It may contain one or more facility-level **stints**. A **journey** is the analysis record anchored to one arrest: it starts with the apprehension and follows that arrest into its linked stay and stints. A journey can end at apprehension when no stay is linked, and a person can have multiple journeys. Some stays may exist without a successfully matched arrest.
#
# Journey IDs require the person identifier and source-row coordinates. The analysis reports and excludes source arrest rows missing those fields rather than fabricating an identifier; the underlying source records remain available in the joined data.

# %%
from deportation import summarize_journey_flows, summarize_journey_routes
from deportation.locality_reports import get_locality_arrest_journeys

oakland_journeys, oakland_invalid_source_rows = get_locality_arrest_journeys(
    oakland_arrests, oakland_locality, con=con,
)
print(f"Accepted source arrests excluded from journeys for missing person/source identifiers: {oakland_invalid_source_rows:,}")

arrest_stops = oakland_journeys.loc[oakland_journeys.stop_order.eq(0)]
journey_quality = pd.Series({
    "Arrest-linked journeys": len(arrest_stops),
    "Distinct people": arrest_stops.person_id.nunique(),
    "Recorded detention stints": oakland_journeys.event_type.eq("detention").sum(),
    "Arrests without a linked detention stay": arrest_stops.has_detention_stay.eq(False).sum(),
    "Linked stays without matched stints": (arrest_stops.has_detention_stay & arrest_stops.recorded_stints.eq(0)).sum(),
    "Journeys with missing/tied stint entry times": arrest_stops.order_uncertain.sum(),
    "Journeys with booking before apprehension": arrest_stops.booking_before_apprehension.sum(),
    "Journeys with a stint count mismatch": arrest_stops.stint_count_mismatch.sum(),
}, name="Count")
display(journey_quality.to_frame())
preview_ids = arrest_stops.journey_id.head(3)
display(oakland_journeys.loc[oakland_journeys.journey_id.isin(preview_ids), [
    "person_id", "journey_id", "stay_id", "stop_order", "event_type", "location",
    "facility_code", "entered_at", "left_at",
]])

# %% [markdown] tags=["report_internal"]
# ## Internal: Journey flows
# Adjust the stage and location limits below to explore the cohort.

# %%
# Display controls only: the full journey dataset is unchanged.
max_detention_stops = 3
top_locations_per_stage = 4
include_uncertain_order = False

chart_journeys = oakland_journeys if include_uncertain_order else oakland_journeys.loc[
    ~oakland_journeys.order_uncertain
]

# Start the Sankey at the normalized arrest-city key, then retain facility-level
# detention locations for every downstream stint. The full journey table remains unchanged.
sankey_journeys = chart_journeys.copy()
apprehensions = sankey_journeys.event_type.eq("apprehension")
sankey_journeys.loc[apprehensions, "location"] = sankey_journeys.loc[apprehensions, "city_key"]
sankey_journeys.loc[apprehensions, "facility_code"] = None

oakland_flows = summarize_journey_flows(
    sankey_journeys, max_stops=max_detention_stops, top_n=top_locations_per_stage,
)
print(f"Chart: {chart_journeys.journey_id.nunique():,} journeys; "
      f"{oakland_journeys.journey_id.nunique() - chart_journeys.journey_id.nunique():,} excluded for uncertain order.")
print("Widths count journeys, not distinct people. Other groups are stage-specific.")
other_arrest_city_journeys = oakland_flows.loc[oakland_flows.source_key.eq("other:apprehension"), "journeys"].sum()
print(f"Other normalized arrest-city journeys: {other_arrest_city_journeys:,}")


# %%
# Static Sankey: proportional ribbons and stage-specific nodes, using Matplotlib.
# Terminal nodes end at the next column; they are outcomes, not physical facilities.

if oakland_flows.empty:
    print("No journeys match the selected locations and dates.")
else:
    total = chart_journeys.journey_id.nunique()
    dates = arrest_stops.apprehension_date.dropna()
    period = f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}" if len(dates) else "Dates unavailable"
    sankey_fig = create_journey_sankey(
        oakland_flows, total,
        title="Oakland County arrest-city-to-detention journeys",
        footnote=(
            "Source: local joined arrests/stays and detention-stints Parquet files. Width = journeys.\n"
            "First columns show recorded stints; exits are labeled outcomes. Later stints are retained in the full dataset.\n"
            "The first stage is the recorded apprehension city; downstream stages are detention facilities. Linked booking may precede the arrest timestamp."
        ),
        first_stage_label="Apprehension",
        max_detention_stops=max_detention_stops,
        date_period=period,
    )
    if sankey_fig is not None:
        os.makedirs(os.path.dirname(SANKEY_PNG_PATH), exist_ok=True)
        sankey_fig.savefig(SANKEY_PNG_PATH, dpi=180, bbox_inches="tight")
        print(f"Saved Sankey PNG: {SANKEY_PNG_PATH}")
        plt.show()


# %% [markdown] tags=["report_internal"]
# ## Internal: Full Sankey-leg location tables
#
# The Sankey groups less-common locations into `Other` for readability. These tables retain every recorded location at each displayed stage, so the 386 normalized “Other” apprehension journeys can be inspected by city. Counts are journeys reaching that stage; a person can contribute more than one journey.

# %%
from deportation import summarize_stage_locations

# These tables use all locations, independent of the Sankey top-N display limit.
oakland_apprehension_table = summarize_stage_locations(sankey_journeys, 0)
oakland_stint_1_table = summarize_stage_locations(sankey_journeys, 1)
oakland_stint_2_table = summarize_stage_locations(sankey_journeys, 2)
oakland_stint_3_table = summarize_stage_locations(sankey_journeys, 3)

with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 140):
    display(oakland_apprehension_table)
    display(oakland_stint_1_table)
    display(oakland_stint_2_table)
    display(oakland_stint_3_table)


# %% [markdown] tags=["report_internal"]
# ## Internal: Most common recorded routes
# Routes use all recorded stints, without the chart’s stage limits or Other grouping.

# %%
# Full routes, including journeys excluded from the chart for uncertain ordering.
# Median duration uses only stays with a recorded exit and available duration.
oakland_routes = summarize_journey_routes(oakland_journeys)
print(f"{len(oakland_routes):,} distinct recorded routes/outcomes across "
      f"{oakland_journeys.journey_id.nunique():,} journeys.")
with pd.option_context("display.max_colwidth", 140):
    display(oakland_routes.head(15).style.format({
        "pct_journeys": "{:.1f}%", "median_completed_stay_days": "{:.1f}",
    }, na_rep="—"))


# %%
# Oakland County Jail Overview & Detention Pipeline
oakland_data = get_oakland_county_summary(con=con)

print("=== Oakland County Jail Arrests Overview ===")
for k, v in oakland_data['jail_arrests'].items():
    print(f"  • {k.replace('_', ' ').title()}: {v}")

print("\n--- Where are Oakland County Jail Arrestees Detained? ---")
fmt_table(oakland_data['destinations'], title="Primary Detention Facilities for Oakland County Arrestees")

print("\n--- Transfer Dynamics: Number of Stints per Stay ---")
fmt_table(oakland_data['stints_breakdown'], title="Stints Distribution (1 stint = no transfer; 2+ = transferred)")


# %%
# All Oakland County Facilities Receiving ICE Detainers
fmt_table(oakland_data['oakland_detainers'], title="ICE Detainers Issued to Oakland County Jails & Municipal Police Depts")


# %%
# Visualize Primary Detention Destinations for Oakland County Arrestees
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

# Chart 1: Top Detention Facilities
dest_df = oakland_data['destinations'].head(6)
ax1.barh(dest_df['primary_facility'], dest_df['stays'], color='#2b5c8f')
ax1.set_xlabel('Number of Stays')
ax1.set_title('Top Detention Sites for Oakland County Jail Arrestees', fontsize=12, fontweight='bold')
ax1.invert_yaxis()
ax1.grid(True, alpha=0.3)

# Chart 2: Stints Breakdown Pie Chart
stints_df = oakland_data['stints_breakdown'].copy()
stints_df['label'] = stints_df['n_stints'].apply(lambda n: f"{n} stint" if n == 1 else f"{n} stints")
ax2.pie(
    stints_df['count'],
    labels=stints_df['label'],
    autopct='%1.1f%%',
    colors=['#56b4e9', '#009e73', '#e69f00', '#d55e00', '#cc79a7', '#999999', '#bc80bd', '#ccebc5', '#ffed6f'],
    startangle=140
)
ax2.set_title('Transfer Frequency (% of Stays with 1, 2, 3+ Stints)', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.show()


# %% [markdown] tags=["report_internal"]
# ## Internal: Detainers
#
# This subsection focuses on detainer requests sent to Oakland County Jail (`detention_facility_code = 'OAKLAMI'`). Duplicate rows are excluded. We use `Booked into Detention` as an operational proxy for an honored detainer; the detainer data does not contain `stay_ID` or `stint_ID`, so this table does not claim a one-to-one link to a detention episode.

# %%
# Monthly Oakland County Jail detainer volume and booked-into-detention outcome
oakland_detainers_monthly = query("""
    SELECT
        DATE_TRUNC('month', CAST(detainer_prepare_date AS DATE))::DATE AS month,
        COUNT(*) AS total_detainers,
        COUNT(*) FILTER (WHERE detainer_lift_reason = 'Booked into Detention') AS booked_into_detention,
        ROUND(
            100.0 * COUNT(*) FILTER (WHERE detainer_lift_reason = 'Booked into Detention') / NULLIF(COUNT(*), 0),
            1
        ) AS booked_share_pct
    FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
      AND COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE) = FALSE
      AND detainer_prepare_date IS NOT NULL
    GROUP BY 1
    ORDER BY 1
""", con=con)
fmt_table(oakland_detainers_monthly, title="Monthly Oakland County Jail Detainers")

# %%
import matplotlib.pyplot as plt

# 1. SQL Query: Filter out pre-2023 dates directly
oakland_detainers_outcomes = query("""
    SELECT
        DATE_TRUNC('month', CAST(detainer_prepare_date AS DATE))::DATE AS month,
        COALESCE(NULLIF(TRIM(detainer_lift_reason), ''), 'Missing / Unspecified') AS outcome,
        COUNT(*) AS detainers
    FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
      AND COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE) = FALSE
      AND detainer_prepare_date IS NOT NULL
      AND detainer_prepare_date >= '2023-01-01'  -- Exclude pre-2023 data
    GROUP BY 1, 2
    ORDER BY 1, 2
""", con=con)

# 2. Re-order categories dynamically
outcome_order = [
    'Booked into Detention',
    'Detainer Declined by LEA',
    'Superseded',
    'Prosecutorial Discretion',
    'Missing / Unspecified',
]
present_outcomes = oakland_detainers_outcomes['outcome'].unique().tolist()
outcome_order = [name for name in outcome_order if name in present_outcomes] + sorted(
    name for name in present_outcomes if name not in outcome_order
)

# 3. Pivot table
outcome_plot = (
    oakland_detainers_outcomes
    .pivot(index='month', columns='outcome', values='detainers')
    .fillna(0)
    .reindex(columns=outcome_order, fill_value=0)
)

# 4. Format date labels on the index to remove '00:00:00'
outcome_plot.index = outcome_plot.index.astype(str).str[:7]  # Keeps 'YYYY-MM'

# 5. Plot with a high-contrast palette supporting up to 20 distinct categories
fig, ax = plt.subplots(figsize=(14, 6))

# Generate distinct palette based on actual number of columns
num_categories = len(outcome_plot.columns)
distinct_colors = plt.color_sequences["tab20"][:num_categories]

outcome_plot.plot(kind='bar', stacked=True, ax=ax, color=distinct_colors, width=0.85)

# Styling & Layout
ax.set_title('Oakland County Jail Detainers by Month and Outcome', fontsize=13, fontweight='bold')
ax.set_xlabel('Detainer preparation month')
ax.set_ylabel('Deduplicated detainer requests')
ax.legend(title='Lift reason / outcome', bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True)
ax.tick_params(axis='x', rotation=45)
ax.grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.show()


# %% [markdown] tags=["report_internal"]
# ## Internal: Pax Questions
#
# The questions follow the numbering shown below. Run the shared setup once, then read each question together with its methods, tables, and charts.
#
# | Question | Current contents |
# | --- | --- |
# | 1. Oakland County Jail starts | Arrest counts at Oakland County Jail |
# | 2. Arrest origins before the four county ICE jails | Linked origin tables for the first selected jail per stay |
# | 3. Willow Run departures | Source assessment; no supported airport-specific removal count |
# | 4. County jail to North Lake lag | Same-stay intervals, summary tables, and charts |
# | 5. Detention capacity | Planned analysis and unresolved source definitions |
#
# Questions 1–5 contain first-pass results; remaining methodological work and source questions are called out below. Question 3 records a source gap.
#
# **Scope and assumptions (September 19, 2026):**
#
# - Assume the four county ICE jails are **Calhoun, Monroe, St. Clair, and Chippewa**. Verify facility codes and variants, including Monroe's main jail and detention dorm.
# - Interpret Oakland Jail “interactions/stints start” as **both** ICE arrests recorded at the jail and detention stays whose first recorded facility is that jail. Count them separately; they may overlap.
# - Assume “where people come from” means **where ICE arrested them**. Report their previous detention facility separately. Neither measure establishes residence.
# - Main analysis period: **January 1, 2025 through the latest complete, usable month**, with earlier context. Verify complete coverage separately for each source and use a common period for cross-source comparisons. Separate entry-cohort dates from follow-up cutoffs.
# - **North Lake's 1,800 figure remains an open question:** no source, date, or meaning has been established. Do not use it as a capacity limit or verified peak.
#
# The jail-specific arrest analysis is separate from section 7's existing city-based Oakland cohort. The four-jail network analyses start with detention stints across all arrest geographies, including stays without linked ICE arrests; their placement under Oakland County does not imply an Oakland-only filter. DuckDB should do the initial national Parquet filtering; once the Oakland or four-jail cohort is materialized, it is small enough for pandas sequence logic, joins, lag calculations, audit flags, and chart tables.
#
# Use the [README](README.md) and [ICE codebook](https://deportationdata.org/docs/ice/codebook.html) as references. Preserve missing/ambiguous origins, uncertain sequences, incomplete follow-up, and source exclusions in the reported coverage. Movement records can document detention and transfers; county authorization, specific harms, and effects of removing jail capacity require additional evidence.

# %% [markdown] tags=["report_internal"]
# ## Internal: Pax handoff artifact setup
#
# These constants are shared by the five question subsections. Each question emits its report text with `markdown()` as its cells run, in Pax's original order; the final cell writes the report, its DOCX and the guide under `exports/analysis-1/`. To preview a partial run in JupyterLab, run that cell with `allow_partial=True`.

# %%
# Initialize Pax handoff artifact paths.
from collections import OrderedDict
from pathlib import Path

ANALYSIS_DIR = OUTPUT_DIRECTORY
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = ANALYSIS_DIR / 'ANALYSIS-1.md'
Q2_FIGURE_PATH = ANALYSIS_DIR / 'origin_categories_by_jail.png'
Q4_FIGURE_PATH = ANALYSIS_DIR / 'county_jail_north_lake_lags.png'
Q5_FIGURE_PATH = ANALYSIS_DIR / 'county_jail_population_comparison.png'
print(f'{REPORT_NAME} handoff output directory: {ANALYSIS_DIR}')

figman = FigureManager(number_figures=False)
# Record what each cell displays, so the last cell can write the report.
session = ProjectInteractiveReport(REPORT_TEMPLATE_NOTEBOOK_PATH)

# %% [markdown] tags=["report_internal"]
# ## Internal: Shared setup
#
# These cells define the analysis dates and provisional facility mapping, then load the small detention cohort used by Questions 2 and 4. They do not apply the Oakland arrest-city filter.
#
# **Date handling:** `pax_start_date` is January 1, 2025. `pax_end_date` is computed conservatively as the last day of the month before the earliest maximum dated record across arrests, detention stints, and detainers; this is the latest common usable month for the cross-source event analyses. Complete paths may retain earlier or later stints from qualifying stays, while each question labels its entry cohort explicitly.
#
# **Row definitions:** `pax_four_jail_paths` contains every recorded, non-duplicate stint in stays with a qualifying four-jail admission. `pax_four_jail_entries` selects the first county-jail group per person/stay for Question 4 lag calculations. Question 2 uses `pax_four_jail_admissions`, which preserves one first target stint per person/stay/**facility group**, so a stay visiting multiple selected county jails contributes to each relevant group. `detention_facility_group` means an ICE detention-facility group; Oakland County Jail is not one because it has no rows in the detention-stints source.

# %%
from deportation.pax import (
    PAX_FACILITY_GROUPS,
    first_target_stints,
    get_facility_stay_paths,
    get_oakland_jail_arrests,
)

# Use one conservative event window across the arrest, detention-stint, and
# detainer sources. The latest common usable month ends one month before the
# earliest source maximum, so a partially observed current month is excluded.
START_DATE = "2025-01-01"


def _query_scalar(sql: str):
    row = con.execute(sql).fetchone()
    if row is None:
        raise RuntimeError("Expected the scalar query to return one row.")
    return row[0]


source_max_dates = [
    _query_scalar("SELECT MAX(apprehension_date) FROM arrests"),
    _query_scalar("SELECT MAX(CAST(book_in_date_time AS DATE)) FROM detention_stints"),
    _query_scalar("SELECT MAX(CAST(departed_date AS DATE)) FROM detainers"),
]
if any(value is None for value in source_max_dates):
    raise RuntimeError(f"Cannot determine a common {REPORT_NAME} end date from source maxima: {source_max_dates}")
earliest_source_max = min(pd.Timestamp(value) for value in source_max_dates)
END_DATE = (
    earliest_source_max.to_period("M").start_time - pd.Timedelta(days=1)
).date().isoformat()
window_label = f"{pd.Timestamp(START_DATE):%B %Y} through {pd.Timestamp(END_DATE):%B %Y}"
print(f"Common {REPORT_NAME} event window: {window_label}")
print(f"Source maximum dates used: {source_max_dates}")


# %%
county_jail_codes = [
    code
    for group in [
        "Calhoun County Jail", "Monroe County Jail",
        "St. Clair County Jail", "Chippewa County Jail",
    ]
    for code in PAX_FACILITY_GROUPS[group]
]
facility_code_to_group = {
    code: group
    for group in [
        "Calhoun County Jail", "Monroe County Jail",
        "St. Clair County Jail", "Chippewa County Jail",
    ]
    for code in PAX_FACILITY_GROUPS[group]
}

four_jail_paths = get_facility_stay_paths(
    county_jail_codes, start_date=START_DATE,
    end_date=END_DATE, con=con
)
four_jail_entries = first_target_stints(four_jail_paths).copy()
four_jail_entries["detention_facility_group"] = four_jail_entries["detention_facility_code"].map(facility_code_to_group)

# For Question 2, select target-jail admissions whose own entry date falls in
# the main period. The complete path may include earlier/later context, but an
# out-of-window target visit must not become a Question 2 admission.
q2_entry_dates = pd.to_datetime(four_jail_paths["book_in_date_time"], errors="coerce").dt.date
q2_in_window = q2_entry_dates.between(
    pd.Timestamp(START_DATE).date(), pd.Timestamp(END_DATE).date(), inclusive="both"
)
four_jail_admissions = four_jail_paths.loc[
    four_jail_paths["is_target_facility"].fillna(False) & q2_in_window
].copy()
# The lag analysis continues to use pax_four_jail_entries, which intentionally
# selects the first county-jail group in each complete path and then applies its
# own main-period entry flag.
four_jail_admissions["detention_facility_group"] = four_jail_admissions["detention_facility_code"].map(facility_code_to_group)
four_jail_admissions = (
    four_jail_admissions
    .sort_values(["unique_identifier", "stay_ID", "detention_facility_group", "stint_order"])
    .drop_duplicates(["unique_identifier", "stay_ID", "detention_facility_group"], keep="first")
    .reset_index(drop=True)
)


# %% [markdown] tags=["markdown-template:pax-intro"]
# # Oakland County and the detention network analysis
#
# This report examines Oakland County Jail arrests and selected facilities in Michigan’s detention network. The main arrest and admission window is **{window_label}**. The Willow Run source assessment and population comparison state their own usable date ranges; linked detention paths can extend beyond the admission cutoff.
#
# {DETAINER_SENTENCE}
#
# Question 1 is an arrest-based measure. Question 2 describes recorded arrest origins before selected county-jail admissions. Question 3 documents a source gap for airport-specific deportation counts. Question 4 describes observed same-stay timing to North Lake. Question 5 compares recorded population measures for selected county jails and North Lake. None of these measures establishes residence or causation.
#
#
# Question 1 concerns Oakland County Jail. Questions 2, 4, and 5 cover selected facilities in Michigan’s detention network, with arrest origins potentially outside Michigan. These are facility-based analyses, not a comprehensive statewide arrest report; they do not inherit the shared Oakland city filter.

# Supporting data references, detailed methods, field definitions, and derivations are in the companion **Pax Data and Methods Guide**.

# %%
report_intro = render_markdown_template('pax-intro', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# The template cell ends in blank lines; the report has always dropped them.
markdown(report_intro.rstrip(), 'pax-intro')

# %%
markdown(WHAT_IS_A_DETAINER, "what-is-a-detainer")

# %% [markdown] tags=["markdown-template:pax-question-1-heading"]
# ## 1. How many interactions begin at Oakland County Jail?

# %%
question_1_heading = render_markdown_template('pax-question-1-heading', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(question_1_heading, 'pax-question-1-heading')

# %% [markdown] tags=["report_internal"]
# For this notebook, Oakland County Jail starts are defined from ICE arrest records whose exact `event_landmark` is Oakland County Jail. The current detention-stints data does not represent Oakland County Jail as an ICE detention facility, so it is not used to create a second stay-start measure.
#
# The calculation below queries the existing DuckDB view for the exact landmark `OAKLAND COUNTY JAIL, PONTIAC, MI`, excludes source-marked duplicates, and counts records and identified people by month. This jail-specific cohort is separate from the earlier city-based Oakland cohort; missing or conflicting cities do not remove a jail-landmark arrest.
#
# ##### Arrests recorded at the jail

# %%
# Definition 1: an ICE arrest record whose event landmark is Oakland County Jail.
oakland_jail_arrests = get_oakland_jail_arrests(
    start_date=START_DATE, end_date=END_DATE, con=con
).copy()
if not oakland_jail_arrests.empty:
    oakland_jail_arrests["month"] = pd.to_datetime(
        oakland_jail_arrests["apprehension_date"]
    ).dt.to_period("M").astype(str)
    oakland_jail_arrests_monthly = (
        oakland_jail_arrests.groupby("month", as_index=False)
        .agg(arrest_records=("unique_identifier", "size"),
             identified_people=("unique_identifier", "nunique"))
    )
else:
    oakland_jail_arrests_monthly = pd.DataFrame(
        columns=["month", "arrest_records", "identified_people"]
    )

print("Oakland County Jail arrest records by month")
display(oakland_jail_arrests_monthly)
print(
    f"Arrest records: {len(oakland_jail_arrests):,}; "
    f"identified people: {oakland_jail_arrests.unique_identifier.nunique():,}"
)


# %% [markdown] tags=["report_internal"]
# ##### Question 1 handoff data and narrative
#
# The following cell writes the monthly companion data sheet and records the plain-language answer in the ordered report map. The measure is explicitly arrest-based: the current detention-stints source does not support a comparable Oakland County Jail stint-start measure.

# %% [markdown] tags=["markdown-template:pax-question-1-summary"]
# **Finding.** The current extract contains **{q1_records:,} deduplicated ICE arrest records** at the recorded Oakland County Jail landmark, identifying **{q1_people:,} distinct people**; {q1_arrests_missing_person_id:,} records lack a person identifier.
#

#
# **Definition and limitation.**  The detention-stints source represents ICE detention facilities and does not provide a supported Oakland County Jail stint-start measure. Therefore these counts answer how many ICE arrest records begin at the jail; they should not be interpreted as a count of detention stays or stints beginning there, or as evidence that no such interactions occurred.

# %% [markdown] tags=["data-guide:introduction", "report_internal"]
# # Pax Data and Methods Guide
#
# This guide accompanies the Pax selected-facility network report. It documents supporting data, selection rules, field definitions, and derivations for the five numbered questions only; supplemental Oakland exports are outside this guide. The main report presents findings and reader-facing limitations.

# %% [markdown] tags=["data-guide:supporting-data", "report_internal"]
# ## Supporting data by report question
#

# %% [markdown] tags=["data-guide:question-1", "report_internal"]
# {question_1_heading}
#
# **Spreadsheet check.** To verify the all-month arrest-record total, sum the monthly `arrest_records` rows while excluding the `ALL MONTHS` total row. The all-month `identified_people` value is a distinct-person count and should not be reconstructed by summing monthly distinct counts.

#
# #### Selection and interpretation rules
#
# This is an arrest-based measure: it counts records whose `event_landmark` is `OAKLAND COUNTY JAIL, PONTIAC, MI`, after excluding source-marked duplicates.

# %%
# Write Question 1's companion data sheet and narrative report entry.
q1_monthly = oakland_jail_arrests_monthly.copy()
q1_total = pd.DataFrame([{
    'month': 'ALL MONTHS',
    'arrest_records': len(oakland_jail_arrests),
    'identified_people': oakland_jail_arrests['unique_identifier'].nunique(),
}])
q1_data = pd.concat([q1_monthly, q1_total], ignore_index=True)
q1_data_path = ANALYSIS_DIR / 'oakland_jail_starts.tsv'
q1_data.to_csv(q1_data_path, sep='\t', index=False)
q1_records = len(oakland_jail_arrests)
q1_people = oakland_jail_arrests['unique_identifier'].nunique()
q1_arrests_missing_person_id = int(oakland_jail_arrests['unique_identifier'].isna().sum())

display(q1_data)
print(f'Wrote {q1_data_path}')
print(f'Question 1 report entry recorded: {q1_records:,} arrest records; {q1_people:,} identified people.')

# %%
q1_summary = render_markdown_template('pax-question-1-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q1_summary, 'pax-question-1-summary')

# %% [markdown] tags=["markdown-template:pax-question-2-heading"]
# ## 2. Where were people arrested before entering the four county ICE jails?

# %%
question_2_heading = render_markdown_template('pax-question-2-heading', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(question_2_heading, 'pax-question-2-heading')

# %% [markdown] tags=["report_internal"]
# This analysis starts with every recorded admission to the four provisional county-jail groups during the main period, including stays without a linked arrest and arrests outside Michigan. The primary origin table has one row per person/stay/destination-jail combination. A stay that visits two selected jails contributes one row to each jail; network totals are calculated separately and are not obtained by adding jail columns.
#
# The primary origin is the linked ICE arrest city and state. Separate statuses preserve no linked arrest, ambiguous linkage, missing geography, unmatched city, and multi-county city. A matched place is a name-based county assignment, not address geocoding or a residence measure. The previous detention facility is reported separately as the recorded movement immediately before the selected jail admission.
#
# ##### Build the person/stay/jail origin table

# %%
# Question 2: person/stay/destination-jail origin table.
origin_lookup_stay_ids = (
    four_jail_admissions["stay_ID"].dropna().astype(str).unique().tolist()
)
if origin_lookup_stay_ids:
    origin_rows = con.execute(
        "SELECT unique_identifier, stay_ID, apprehension_date, apprehension_city_original, apprehension_city_common_case, apprehension_state_filled_in, event_landmark, file_original_arrest, sheet_original_arrest, row_original_arrest FROM joined_arrests_stays WHERE stay_ID IN (SELECT unnest(?::VARCHAR[])) AND NOT COALESCE(duplicate_drop_row,FALSE) ORDER BY unique_identifier, stay_ID, apprehension_date, file_original_arrest, sheet_original_arrest, row_original_arrest",
        [origin_lookup_stay_ids],
    ).df()
else:
    origin_rows = pd.DataFrame(
        columns=[
            "unique_identifier",
            "stay_ID",
            "apprehension_date",
            "apprehension_city_original",
            "apprehension_city_common_case",
            "apprehension_state_filled_in",
            "event_landmark",
            "file_original_arrest",
            "sheet_original_arrest",
            "row_original_arrest",
        ]
    )
origin_rows["link_count"] = origin_rows.groupby(
    ["unique_identifier", "stay_ID"]
)["row_original_arrest"].transform("size")
origin_rows["multiple_linked_arrests"] = origin_rows["link_count"].gt(1)
origin_first = origin_rows.drop_duplicates(
    ["unique_identifier", "stay_ID"], keep="first"
)
four_jail_origins = four_jail_admissions.merge(
    origin_first,
    on=["unique_identifier", "stay_ID"],
    how="left",
    suffixes=("", "_arrest"),
)
four_jail_origins["link_status"] = np.select(
    [four_jail_origins.link_count.isna(), four_jail_origins.link_count.gt(1)],
    ["no_linked_arrest", "ambiguous_linkage"],
    default="linked_arrest",
)
from deportation.origins import (
    STATE_ABBREVIATIONS,
    audit_landmark,
    build_origin_lookup,
    geocode_origin,
    normalize_census_place_key,
    normalize_place_key,
    origin_category,
)

assert normalize_place_key("Traverse City") == normalize_census_place_key(
    "Traverse City city, MI"
)
assert normalize_place_key("Bay City") == normalize_census_place_key(
    "Bay City city, MI"
)
state_abbr = STATE_ABBREVIATIONS
m = con.execute(
    'SELECT "State abbreviation" AS st, "Place name" AS place, "County name" AS county, "County FIPS code" AS fips FROM mcdc_place_counties WHERE "Place name" <> \'[not in a place]\''
).df()
a = con.execute(
    "SELECT raw_name, state_abbreviation, canonical_name, county_fips, match_type FROM mi_place_aliases"
).df()
lookup, county_names = build_origin_lookup(m, a)
assert {x[0] for x in lookup[("MI", "TRAVERSE CITY")]} == {"26055", "26089"}
assert lookup[("MI", "SAULT SAINTE MARIE")] == lookup[("MI", "SAULT STE MARIE")]
assert {x[0] for x in lookup[("MI", "WATERFORD")]} == {"26125"}

four_jail_origins = pd.concat(
    [
        four_jail_origins,
        four_jail_origins.apply(
            lambda row: pd.Series(geocode_origin(row, lookup)), axis=1
        ),
    ],
    axis=1,
)
dest = {
    "Calhoun County Jail": "26025",
    "Monroe County Jail": "26115",
    "St. Clair County Jail": "26147",
    "Chippewa County Jail": "26033",
}
four_jail_origins["destination_county_fips"] = (
    four_jail_origins.detention_facility_group.map(dest)
)
four_jail_origins["origin_category"] = four_jail_origins.apply(
    lambda row: origin_category(row, row.destination_county_fips), axis=1
)
paths = four_jail_paths.set_index(["unique_identifier", "stay_ID", "stint_order"])


def prev(r):
    try:
        n = int(r.stint_order)
    except (TypeError, ValueError):
        return "Unknown prior path"
    if n <= 1:
        return "No earlier recorded stint"
    try:
        x = paths.loc[(r.unique_identifier, r.stay_ID, n - 1)]
        return (
            str(x.detention_facility)
            if pd.notna(x.detention_facility)
            else "Unknown facility"
        )
    except KeyError:
        return "Unknown prior path"


four_jail_origins["previous_facility"] = four_jail_origins.apply(prev, axis=1)
print(f"Person/stay/destination-jail rows: {len(four_jail_origins):,}")
display(
    four_jail_origins.link_status.value_counts(dropna=False)
    .rename_axis("link_status")
    .to_frame("admissions")
)
display(
    four_jail_origins.geography_status.value_counts(dropna=False)
    .rename_axis("geography_status")
    .to_frame("admissions")
)


# %% [markdown] tags=["report_internal"]
# ##### Check recorded city against reviewed jail landmarks
#
# The city remains the primary geographic source. This audit compares it with a small, explicit list of Michigan jail landmarks whose county is clear from the recorded name. It flags conflicts for review; it neither overrides the city nor fills missing city geography. Other landmarks, including generic ERO street arrests, are not assessed. A place spanning multiple counties is compatible when the landmark county is among its candidates, but remains geographically ambiguous.

# %%
# Exact landmark identities only; never infer a county from a generic arrest label.
q2_reviewed_landmark_counties = {
    "CALHOUN COUNTY JAIL, BATTLE CREEK, MI": "26025",
    "CHIPPEWA COUNTY JAIL, SAULT STE. MARIE, MI": "26033",
    "MONROE COUNTY JAIL, MONROE, MI": "26115",
    "ST. CLAIR COUNTY JAIL, PORT HURON, MI": "26147",
    "OAKLAND COUNTY JAIL, PONTIAC, MI": "26125",
    "ROSCOMMON COUNTY JAIL, ROSCOMMON, MI": "26143",
}
four_jail_origins = pd.concat([
    four_jail_origins,
    four_jail_origins.apply(lambda row: pd.Series(audit_landmark(row, q2_reviewed_landmark_counties, county_names)), axis=1),
], axis=1)
q2_landmark_audit = four_jail_origins.loc[
    four_jail_origins.city_landmark_audit_status.isin([
        "city_landmark_conflict", "city_county_unresolved", "compatible_but_city_ambiguous"
    ]),
    ["detention_facility_group", "apprehension_date", "origin_city", "origin_state",
     "origin_county", "event_landmark", "reviewed_landmark_county",
     "city_landmark_audit_status", "origin_category", "unique_identifier", "stay_ID"],
].sort_values(["city_landmark_audit_status", "detention_facility_group", "apprehension_date"])
display(four_jail_origins.city_landmark_audit_status.value_counts().rename_axis(
    "city_landmark_audit_status").to_frame("admissions"))
with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
    display(q2_landmark_audit)


# %% [markdown] tags=["report_internal"]
# ##### Origin summaries and figures
#
# The tables use admission rows as their denominator. The county table includes uniquely matched counties; unresolved geography remains explicit in the state and destination-category summaries. The previous-facility table counts the recorded stint immediately before each selected admission, when one exists.

# %%
q2_origin_counties = (
    four_jail_origins.query("geography_status == 'matched_county'")
    .groupby(["origin_county", "detention_facility_group"], as_index=False)
    .agg(admissions=("stay_ID", "size"), people=("unique_identifier", "nunique"))
)
q2_state_summary = (
    four_jail_origins.groupby(
        ["origin_state", "origin_category"], dropna=False, as_index=False
    )
    .agg(admissions=("stay_ID", "size"), people=("unique_identifier", "nunique"))
    .sort_values("admissions", ascending=False)
)
q2_jail_categories = four_jail_origins.groupby(
    ["detention_facility_group", "origin_category"], as_index=False
).agg(admissions=("stay_ID", "size"), people=("unique_identifier", "nunique"))
q2_previous_facilities = (
    four_jail_origins.groupby(
        ["previous_facility", "detention_facility_group"], as_index=False
    )
    .agg(admissions=("stay_ID", "size"), people=("unique_identifier", "nunique"))
    .sort_values("admissions", ascending=False)
)
q2_top_origin_counties = (
    q2_origin_counties.sort_values(
        ["detention_facility_group", "admissions"], ascending=[True, False]
    )
    .groupby("detention_facility_group", as_index=False, group_keys=False)
    .head(3)
)
display(q2_top_origin_counties)
display(q2_state_summary)
display(q2_jail_categories)
display(q2_previous_facilities.head(30))


# %% [markdown] tags=["report_internal"]
# ##### Question 2 handoff data and narrative
#
# The derived data sheet records the person/stay/destination-jail rows used for the classifications and previous-facility table. It is included because the crosswalk, alias, linkage, and sequence transformations should not be reconstructed manually from the four primary data sheets.

# %% [markdown] tags=["markdown-template:pax-question-2-summary"]
# **Finding.** In the **{window_label}** event window, the analysis identifies **{n:,} person/stay/destination-jail admissions** involving **{people:,} identified people**. A county was assigned to **{matched:,} admissions** through a state-and-place match. **{unresolved:,} admissions** remain unresolved because the arrest was not linked, geography was missing, the city was not in the crosswalk, or the city matched multiple counties.
#
# **What the origins mean.** The origin is the recorded ICE arrest city and state, not residence or an address-level measure.   A stay entering two selected jails appears once for each destination jail, so jail columns cannot be added for a network total.

# %%
q2cols = [
    "unique_identifier",
    "stay_ID",
    "stint_ID",
    "detention_facility_group",
    "detention_facility_code",
    "stint_order",
    "book_in_date_time",
    "origin_city",
    "origin_state",
    "origin_state_abbreviation",
    "origin_county",
    "origin_county_fips",
    "link_status",
    "geography_status",
    "origin_category",
    "previous_facility",
    "apprehension_date",
    "event_landmark",
    "multiple_linked_arrests",
    "reviewed_landmark_county",
    "reviewed_landmark_county_fips",
    "city_landmark_audit_status",
    "city_landmark_conflict",
]
q2_export = four_jail_origins.copy()
for col in q2cols:
    if col not in q2_export:
        q2_export[col] = pd.NA
q2_export = q2_export[q2cols].sort_values(
    ["detention_facility_group", "stay_ID", "stint_order"]
)
q2_data_path = ANALYSIS_DIR / "four_jail_arrest_origins.tsv"
q2_export.to_csv(q2_data_path, sep="\t", index=False)
n = len(q2_export)
people = q2_export.unique_identifier.nunique()
matched = int(q2_export.geography_status.eq("matched_county").sum())
unresolved = int(q2_export.origin_category.eq("unresolved").sum())
q2_conflicts = int(q2_export.city_landmark_conflict.sum())
q2_same_county = int(q2_export.origin_category.eq("same_county_as_destination").sum())
q2_top_lines = [
    "| Destination jail | Three leading assigned origin counties |",
    "| --- | --- |",
]
for jail, group in q2_top_origin_counties.groupby(
    "detention_facility_group", sort=False
):
    q2_top_lines.append(
        f"| {jail} | "
        + "; ".join(
            f"{row.origin_county} ({int(row.admissions):,})"
            for row in group.itertuples()
        )
        + " |"
    )
q2_top_table = "\n".join(q2_top_lines)

display(q2_export.head(20))
print(f"Wrote {q2_data_path}")


# %%
q2_summary = render_markdown_template('pax-question-2-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q2_summary, 'pax-question-2-summary')

# %%
# Compact visual: all admissions remain in the denominator, and unresolved
# geography stays visible rather than disappearing from the chart.
category_order = [
    "out_of_state",
    "other_michigan_county",
    "same_county_as_destination",
    "unresolved",
]
category_labels = {
    "out_of_state": "Out of state",
    "other_michigan_county": "Other Michigan county",
    "same_county_as_destination": "Same county",
    "unresolved": "Unresolved",
}
category_colors = {
    "out_of_state": "#315A7D",
    "other_michigan_county": "#428C99",
    "same_county_as_destination": "#D89B4A",
    "unresolved": "#C8C9C7",
}
plot = (
    q2_jail_categories.pivot(
        index="detention_facility_group", columns="origin_category", values="admissions"
    )
    .reindex(columns=category_order, fill_value=0)
    .fillna(0)
)
totals = plot.sum(axis=1)
shares = plot.div(totals, axis=0)
fig, ax = plt.subplots(figsize=(11, 4.8))
left = np.zeros(len(shares))
y = np.arange(len(shares))
for category in category_order:
    values = shares[category].to_numpy()
    bars = ax.barh(
        y,
        values,
        left=left,
        color=category_colors[category],
        label=category_labels[category],
        edgecolor="white",
        linewidth=0.6,
    )
    for i, (share, count) in enumerate(zip(values, plot[category].to_numpy())):
        if count <= 0:
            continue
        if share >= 0.08:
            ax.text(
                left[i] + share / 2,
                i,
                f"{int(count):,}",
                ha="center",
                va="center",
                fontsize=9,
                color="white"
                if category != "same_county_as_destination"
                else "#253443",
            )
        elif category == "same_county_as_destination":
            ax.text(
                left[i] + share + 0.01,
                i,
                f"{int(count):,}",
                ha="left",
                va="center",
                fontsize=8,
                color="#253443",
            )
    left += values
ax.set_yticks(y)
ax.set_yticklabels([f"{name} (n={int(totals.loc[name]):,})" for name in shares.index])
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
ax.set_xlabel("Share of person/stay/destination-jail admissions")
ax.set_title("Recorded arrest origins by destination county jail")
ax.legend(title="Origin category", bbox_to_anchor=(1.02, 1), loc="upper left")
ax.invert_yaxis()
plt.tight_layout()
figman.render(fig, Q2_FIGURE_PATH.stem,
               alt_text='Recorded arrest origin category by destination county jail')

# %% [markdown] tags=["markdown-template:pax-question-2-data-sheet-note"]
# **City and landmark checks.** **{q2_same_county:,} admissions** have a recorded arrest city assigned to the destination jail’s county. This is not an estimate of all local admissions: many admissions lack linked arrest geography. The source records show **{q2_conflicts:,} city–landmark conflicts** against the reviewed jail landmarks.
#
# **Leading assigned origin counties.** These are the three most frequent successfully assigned counties for each destination jail; they exclude rows without an assigned county, but can include assigned counties outside Michigan.
#
# {q2_top_table}
#
# **Previous facility.** Previous facility means the immediately preceding recorded detention facility. “No earlier recorded stint” means no earlier facility was present in the source path; it does not prove that no earlier detention occurred.
#
#
# **Limitations.** The four-jail mapping is provisional.  These classifications describe recorded events and do not establish residence, county authorization, or causation.
# %% [markdown] tags=["data-guide:question-2", "report_internal"]
# {question_2_heading}
#
# **Spreadsheet check.** To verify admission totals, sum the `admissions` rows in the displayed summaries, excluding any total row if one is added. The `people` columns are distinct-person counts and should be checked separately rather than added across jails.

#
# #### Selection and interpretation rules
#
# A known non-Michigan state is classified as `out_of_state` even when the county lookup fails; `origin_county` remains unresolved in those rows.
#
# The compact chart keeps all admissions in the denominator and makes unresolved geography visible.

#
# #### Selection and interpretation rules
#
# These flags identify disagreement between source fields; they do not change the city-based classification. Landmarks outside the reviewed list have not been assessed.
#
# Multiple linked arrests are retained as `ambiguous_linkage`; unmatched and multi-county places are not assigned arbitrarily.

# %%
q2_data_sheet_note = render_markdown_template('pax-question-2-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q2_data_sheet_note, 'pax-question-2-data-sheet-note')

# %% [markdown] tags=["markdown-template:pax-question-3-heading"]
# ## 3. How many people are deported through Willow Run Airport?

# %%
question_3_heading = render_markdown_template('pax-question-3-heading', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(question_3_heading, 'pax-question-3-heading')

# %% [markdown] tags=["report_internal"]
# See the detailed search notes in [Willow Run investigation](WILLOW_RUN_INVESTIGATION.md). The source assessment below tests the available event files and records the exact airport and port labels found in the detainer data.
#
# A removal or flight source with a verified Willow Run identifier is required to answer this question. The available files contain no such source. The detainer table has `port_of_departure`, but detainer rows represent requests and outcomes, not deportation events.
#
# ##### Source assessment and airport-label check

# %%
q3_source_specs = [
    ('arrests', 'ICE arrest records', 'arrest events'),
    ('detainers', 'ICE detainer records', 'detainer requests and outcomes'),
    ('detention_stays', 'ICE detention stays', 'detention stays'),
    ('detention_stints', 'ICE detention stints', 'detention facility movements'),
    ('joined_arrests_stays', 'linked arrest and stay records', 'published arrest/stay links'),
]
q3_source_rows = []
for view_name, dataset_label, event_type in q3_source_specs:
    columns = {row[0] for row in con.execute(f'DESCRIBE {view_name}').fetchall()}
    port_fields = sorted(
        column for column in columns
        if any(token in column.lower() for token in ('port', 'airport', 'iata'))
    )
    willow_matches = 0
    if 'port_of_departure' in columns:
        willow_matches = int(_query_scalar(f"""
            SELECT COUNT(*)
            FROM {view_name}
            WHERE regexp_matches(upper(COALESCE(CAST(port_of_departure AS VARCHAR), '')), 'WILLOW|YIP|KYIP|3882|WAYNE|ROMULUS')
        """))
    q3_source_rows.append({
        'source': dataset_label,
        'event_type': event_type,
        'airport_or_port_fields': ', '.join(port_fields) if port_fields else 'none found',
        'willow_run_value_matches': willow_matches,
        'supports_people_deported_count': False,
        'assessment': 'No removals or flight source with a verified Willow Run identifier',
    })
q3_source_assessment = pd.DataFrame(q3_source_rows)

# The detainer table is the only local source with port_of_departure. Summarize
# its relevant labels for the available complete-month window, while retaining
# the distinction between detainer records and removals.
q3_detainer_max_date = pd.to_datetime(
    _query_scalar("SELECT MAX(CAST(departed_date AS DATE)) FROM detainers")
)
q3_detainer_latest_complete_month = q3_detainer_max_date.to_period('M').start_time - pd.Timedelta(days=1)
q3_detainer_start = pd.Timestamp(START_DATE)
q3_label_summary = con.execute(f"""
    SELECT
        TRIM(CAST(port_of_departure AS VARCHAR)) AS port_of_departure,
        COUNT(*) AS records,
        COUNT(DISTINCT NULLIF(TRIM(CAST(unique_identifier AS VARCHAR)), '')) AS identified_people,
        COUNT(*) FILTER (WHERE COALESCE(duplicate_drop_row, FALSE)) AS source_marked_duplicates
    FROM detainers
    WHERE CAST(departed_date AS DATE) BETWEEN DATE '{q3_detainer_start:%Y-%m-%d}'
      AND DATE '{q3_detainer_latest_complete_month:%Y-%m-%d}'
      AND (
          UPPER(TRIM(CAST(port_of_departure AS VARCHAR))) LIKE 'DETROIT%'
          OR UPPER(TRIM(CAST(port_of_departure AS VARCHAR))) = 'OAKLAND COUNTY INTERNATIONAL AIRPORT - USER FEE'
      )
    GROUP BY 1
    ORDER BY records DESC
""").df()
q3_label_summary['duplicate_filtered_records'] = q3_label_summary['records'] - q3_label_summary['source_marked_duplicates']
display(q3_source_assessment)
display(q3_label_summary)
print(f'Complete detainer departure window: {q3_detainer_start:%Y-%m-%d} through {q3_detainer_latest_complete_month:%Y-%m-%d}')
print('Willow Run value matches in local sources:', int(q3_source_assessment['willow_run_value_matches'].sum()))


# %% [markdown] tags=["report_internal"]
# ##### Question 3 handoff data and narrative
#
# The source assessment data sheet records which local event files contain port or airport fields and whether a Willow Run value was found. It preserves the source gap instead of creating an unsupported zero-valued deportation count.

# %% [markdown] tags=["markdown-template:pax-question-3-summary"]
# **Finding.** The available sources cannot produce a defensible count of people deported through Willow Run Airport. The source assessment found no removals or flight dataset and no local value matching Willow Run, `YIP`, `KYIP`, or port code `3882`.
#
# **What was found.** The detainer data is the only local source with `port_of_departure`. In the complete departure-date window from {q3_detainer_start:%B %Y} through {q3_detainer_latest_complete_month:%B %Y}, it contains {q3_detroit_records:,} Detroit-labeled records involving {q3_detroit_people:,} identified people after combining the Detroit labels, and {q3_oakland_records:,} records involving {q3_oakland_people:,} identified people labeled `OAKLAND COUNTY INTERNATIONAL AIRPORT - USER FEE`. The latter is Oakland County International Airport (PTK), not Willow Run (YIP/KYIP). The Detroit labels are not specific enough to recode as Willow Run.
#
# **Interpretation and limitation.** A detainer is a request to hold a person and may record a subsequent outcome; it is not a removal event. The Detroit and Oakland County airport values therefore must not be presented as deportation counts. The available data support a documented source gap, not a measured zero.
#
# %% [markdown] tags=["data-guide:question-3", "report_internal"]
# {question_3_heading}
#
# **Spreadsheet check.** There is no deportation total to verify from the current sources. To inspect the source assessment, filter `willow_run_value_matches` and confirm that every value is zero; the Detroit and Oakland airport rows are contextual detainer labels and should not be summed as deportations.

#
# #### Selection and interpretation rules
#
# Detailed source-search notes are in `WILLOW_RUN_INVESTIGATION.md`.
#
# A future removals or flight source would need a verified departure-airport field or code, a departure date, a person identifier or passenger count, and duplicate and missing-identifier rules.

# %%
q3_data_path = ANALYSIS_DIR / 'willow_run_source_assessment.tsv'
q3_source_assessment.to_csv(q3_data_path, sep='\t', index=False)
q3_detroit = q3_label_summary.loc[q3_label_summary['port_of_departure'].str.upper().str.startswith('DETROIT')].sum(numeric_only=True)
q3_oakland = q3_label_summary.loc[q3_label_summary['port_of_departure'].str.upper().eq('OAKLAND COUNTY INTERNATIONAL AIRPORT - USER FEE')].sum(numeric_only=True)
q3_detroit_records = int(q3_detroit.get('records', 0))
q3_detroit_people = int(q3_detroit.get('identified_people', 0))
q3_detroit_filtered_records = int(q3_detroit.get('duplicate_filtered_records', 0))
q3_oakland_records = int(q3_oakland.get('records', 0))
q3_oakland_people = int(q3_oakland.get('identified_people', 0))
q3_oakland_filtered_records = int(q3_oakland.get('duplicate_filtered_records', 0))

display(q3_source_assessment)
display(q3_label_summary)
print(f'Wrote {q3_data_path}')


# %%
q3_summary = render_markdown_template('pax-question-3-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# The template cell ends in blank lines; the report has always dropped them.
markdown(q3_summary.rstrip(), 'pax-question-3-summary')

# %% [markdown] tags=["markdown-template:pax-question-4-heading"]
# ## 4. What is the lag from county jail to North Lake?

# %%
question_4_heading = render_markdown_template('pax-question-4-heading', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(question_4_heading, 'pax-question-4-heading')

# %% [markdown] tags=["report_internal"]
# This first-pass analysis uses `pax_four_jail_entries` and the complete paths loaded in Shared setup. For each selected person/stay, it finds the first later North Lake stint in that same stay. It computes elapsed days from county-jail admission to North Lake admission and, when timestamps exist, from county-jail departure to North Lake admission. These intervals are not driving times.
#
# A route is `direct` when North Lake is the next recorded stint, `indirect` when stints intervene, and `not observed` when no later North Lake stint is found. The primary summary and charts select county-jail entries from the main period; the detailed table also retains earlier context. Duration summaries are conditional on an observed arrival, not estimates for everyone entering jail.
#
# **How to read the entry-to-entry chart.** Each box summarizes the elapsed days from admission to the selected county jail to the first later North Lake admission in the same stay. The horizontal position identifies the county jail; the vertical position is days. The line inside each box is the median, the box spans the middle half of observed lags, the whiskers show the usual range under the standard boxplot rule, and circles are unusually long observations. Because the chart includes indirect paths and only observed later arrivals, a long point is a long recorded gap in the same stay, not proof of a long transport time.
#
# **Validation status:** the primary lag grain is the first qualifying county-jail visit per person/stay. The audit table now reports the eligible 30-day denominator using the latest observed date, separates open/right-censored and incomplete follow-up from closed non-arrivals, and flags negative, tied/missing, and uncertain sequences. Duration summaries are conditional on valid observed arrivals; the source still does not establish that an open stay has ended.
#
# ##### Build the same-stay interval table

# %%
import seaborn as sns

# Build one primary observation for each first qualifying county-jail visit per
# person/stay/jail group, following the complete recorded path within that stay.
from deportation.lag import build_north_lake_lag_observations

north_lake_code = PAX_FACILITY_GROUPS["North Lake Correctional Facility"][0]
county_north_lake_lag = build_north_lake_lag_observations(
    four_jail_entries, four_jail_paths, north_lake_code
)
if not county_north_lake_lag.empty:
    county_north_lake_lag["county_jail_entry_at"] = pd.to_datetime(county_north_lake_lag["county_jail_entry_at"], errors="coerce")
    county_north_lake_lag["north_lake_entry_at"] = pd.to_datetime(county_north_lake_lag["north_lake_entry_at"], errors="coerce")
    lag_cutoff = pd.to_datetime(four_jail_paths["book_in_date_time"], errors="coerce").max()
    county_north_lake_lag["eligible_for_30_day_followup"] = (
        county_north_lake_lag["county_jail_entry_at"] <= lag_cutoff - pd.Timedelta(days=30)
    )
    county_north_lake_lag["north_lake_within_30_days"] = pd.NA
    eligible = county_north_lake_lag["eligible_for_30_day_followup"]
    county_north_lake_lag.loc[eligible, "north_lake_within_30_days"] = (
        county_north_lake_lag.loc[eligible, "days_jail_entry_to_north_lake"].le(30)
    )
    county_north_lake_lag["entry_month"] = county_north_lake_lag["county_jail_entry_at"].dt.to_period("M").astype(str)
    county_north_lake_lag["in_main_period"] = county_north_lake_lag["county_jail_entry_at"].dt.date >= pd.Timestamp(START_DATE).date()


# %% [markdown] tags=["report_internal"]
# ##### Validate lag denominators and sequence quality
#
# This audit makes the denominator explicit. Follow-up is available through the latest
# observed date in the selected stint records, not merely the latest North Lake entry.
# A 30-day arrival share uses only entries with at least 30 days of observable follow-up;
# open stays and incomplete follow-up remain separate from closed stays with no later
# North Lake stint. Invalid intervals and uncertain ordering are retained for audit but
# excluded from duration summaries. A prior North Lake visit is not treated as a later
# arrival from the selected county-jail stint.

# %%
# Methodological validation for the North Lake lag table.
# The observation end is the latest dated event in the selected complete paths.
if not county_north_lake_lag.empty:
    _lag = county_north_lake_lag.copy()
    _paths = four_jail_paths.copy()
    _paths["_order"] = pd.to_numeric(_paths["stint_order"], errors="coerce")
    _paths["_in"] = pd.to_datetime(_paths["book_in_date_time"], errors="coerce")
    _paths["_out"] = pd.to_datetime(_paths["book_out_date_time"], errors="coerce")
    observation_end = pd.concat([_paths["_in"], _paths["_out"]], ignore_index=True).max()
    _lag["observation_end_at"] = observation_end
    _lag["followup_days_available"] = (
        _lag["observation_end_at"] - _lag["county_jail_entry_at"]
    ).dt.total_seconds() / 86400
    _lag["eligible_for_30_day_followup"] = (
        _lag["county_jail_entry_at"].notna()
        & _lag["followup_days_available"].ge(30)
    )

    # Path-level quality flags and the last observed stint for censoring status.
    _path_flags = []
    for (person, stay), path in _paths.groupby(["unique_identifier", "stay_ID"], dropna=False):
        orders = pd.to_numeric(path["stint_order"], errors="coerce")
        dated = pd.concat([path["_in"], path["_out"]], ignore_index=True)
        min_order = orders.min()
        _path_flags.append({
            "person_id": person, "stay_id": stay,
            "path_sequence_uncertain": bool(path.get("sequence_uncertain", pd.Series(False, index=path.index)).fillna(False).any()),
            "path_missing_or_tied_order": bool(orders.isna().any() or orders.dropna().duplicated().any()),
            "last_observed_at": dated.max(),
            "last_stint_open": bool(pd.isna(path.sort_values(["_order", "_in", "stint_ID"], na_position="last").iloc[-1]["_out"])),
            "prior_north_lake_visit": bool(((path["detention_facility_code"] == north_lake_code) & orders.lt(min_order)).any()) if pd.notna(min_order) else False,
        })
    _pf = pd.DataFrame(_path_flags)
    _lag = _lag.merge(_pf, on=["person_id", "stay_id"], how="left")
    _lag["interval_negative"] = (
        (_lag["days_jail_entry_to_north_lake"].notna() & _lag["days_jail_entry_to_north_lake"].lt(0))
        | (_lag["days_jail_exit_to_north_lake"].notna() & _lag["days_jail_exit_to_north_lake"].lt(0))
    )
    _lag["entry_date_missing"] = _lag["county_jail_entry_at"].isna()
    _lag["arrival_date_missing"] = _lag["north_lake_stint_observed"] & _lag["north_lake_entry_at"].isna()
    _lag["prior_north_lake_visit"] = _lag["prior_north_lake_visit"].fillna(False)
    _lag["sequence_quality_issue"] = (
        _lag["interval_negative"] | _lag["sequence_uncertain"]
        | _lag["path_sequence_uncertain"] | _lag["path_missing_or_tied_order"]
        | _lag["entry_date_missing"] | _lag["arrival_date_missing"]
    )
    _lag["valid_duration_observation"] = (
        _lag["north_lake_stint_observed"] & _lag["north_lake_entry_at"].notna()
        & _lag["days_jail_entry_to_north_lake"].notna()
        & ~_lag["sequence_quality_issue"]
    )
    _lag["valid_days_jail_entry_to_north_lake"] = _lag["days_jail_entry_to_north_lake"].where(_lag["valid_duration_observation"])
    _lag["valid_days_jail_exit_to_north_lake"] = _lag["days_jail_exit_to_north_lake"].where(_lag["valid_duration_observation"])
    _lag["followup_status"] = np.select(
        [
            _lag["north_lake_stint_observed"],
            _lag["eligible_for_30_day_followup"] & _lag["last_stint_open"].fillna(False),
            _lag["eligible_for_30_day_followup"],
        ],
        ["north_lake_observed", "open_or_right_censored", "closed_no_north_lake_observed"],
        default="incomplete_followup",
    )
    _lag["north_lake_within_30_days"] = pd.NA
    _eligible = _lag["eligible_for_30_day_followup"] & _lag["valid_duration_observation"]
    _lag.loc[_eligible, "north_lake_within_30_days"] = _lag.loc[_eligible, "days_jail_entry_to_north_lake"].le(30)
    county_north_lake_lag = _lag

    lag_validation = pd.Series({
        "selected county-jail entries": len(_lag),
        "North Lake arrivals observed": int(_lag["north_lake_stint_observed"].sum()),
        "eligible for 30-day follow-up": int(_lag["eligible_for_30_day_followup"].sum()),
        "incomplete follow-up": int((_lag["followup_status"] == "incomplete_followup").sum()),
        "open/right-censored without arrival": int((_lag["followup_status"] == "open_or_right_censored").sum()),
        "closed without later North Lake": int((_lag["followup_status"] == "closed_no_north_lake_observed").sum()),
        "negative intervals": int(_lag["interval_negative"].sum()),
        "sequence or interval quality issues": int(_lag["sequence_quality_issue"].sum()),
        "valid observed duration rows": int(_lag["valid_duration_observation"].sum()),
    }, name="count")
    display(lag_validation.to_frame())
    assert not _lag.loc[_lag["valid_duration_observation"], "days_jail_entry_to_north_lake"].lt(0).any()
else:
    observation_end = pd.NaT
    lag_validation = pd.Series(dtype="int64", name="count")


# %% [markdown] tags=["report_internal"]
# ##### Summarize observed arrivals
#
# Build the per-jail and entry-month summaries from the main-period entries. The median and quartiles use only recorded arrival intervals.

# %%
lag_summary = pd.DataFrame()
lag_monthly = pd.DataFrame()
if not county_north_lake_lag.empty:
    lag_analysis = county_north_lake_lag.loc[county_north_lake_lag["in_main_period"]].copy()
    def _q25(x): return x.dropna().quantile(.25)
    def _q50(x): return x.dropna().quantile(.50)
    def _q75(x): return x.dropna().quantile(.75)
    _group = lag_analysis.groupby("detention_facility_group", dropna=False)
    lag_summary = (_group
        .agg(admissions=("stay_id", "size"), north_lake_arrivals=("north_lake_stint_observed", "sum"),
             direct_arrivals=("transfer_type", lambda s: s.eq("direct").sum()),
             indirect_arrivals=("transfer_type", lambda s: s.eq("indirect").sum()),
             eligible_30_day=("eligible_for_30_day_followup", "sum"),
             arrivals_within_30_days=("north_lake_within_30_days", lambda s: s.eq(True).sum()),
             open_or_right_censored=("followup_status", lambda s: s.eq("open_or_right_censored").sum()),
             closed_no_north_lake=("followup_status", lambda s: s.eq("closed_no_north_lake_observed").sum()),
             incomplete_followup=("followup_status", lambda s: s.eq("incomplete_followup").sum()),
             prior_north_lake_visits=("prior_north_lake_visit", "sum"),
             invalid_intervals=("interval_negative", "sum"),
             sequence_or_interval_quality_issues=("sequence_quality_issue", "sum"),
             median_entry_to_north_lake=("valid_days_jail_entry_to_north_lake", _q50),
             p25_entry_to_north_lake=("valid_days_jail_entry_to_north_lake", _q25),
             p75_entry_to_north_lake=("valid_days_jail_entry_to_north_lake", _q75),
             median_exit_to_north_lake=("valid_days_jail_exit_to_north_lake", _q50),
             p25_exit_to_north_lake=("valid_days_jail_exit_to_north_lake", _q25),
             p75_exit_to_north_lake=("valid_days_jail_exit_to_north_lake", _q75))
        .reset_index())
    lag_monthly = (lag_analysis.groupby(["entry_month", "detention_facility_group"], dropna=False)
        .agg(admissions=("stay_id", "size"), north_lake_arrivals=("north_lake_stint_observed", "sum"),
             eligible_30_day=("eligible_for_30_day_followup", "sum"),
             arrivals_within_30_days=("north_lake_within_30_days", lambda s: s.eq(True).sum()),
             direct_arrivals=("transfer_type", lambda s: s.eq("direct").sum()),
             indirect_arrivals=("transfer_type", lambda s: s.eq("indirect").sum()),
             median_entry_to_north_lake=("valid_days_jail_entry_to_north_lake", _q50),
             median_exit_to_north_lake=("valid_days_jail_exit_to_north_lake", _q50))
        .reset_index())


# %% [markdown] tags=["report_internal"]
# ##### Summary tables and record preview
#
# The first table summarizes the main period. The next two displays preview the monthly summary and individual interval records; their complete DataFrames remain available for inspection. The printed total of observed later North Lake entries includes the earlier-context rows.

# %%
print(f"County-jail admissions in main period: {len(lag_analysis) if not county_north_lake_lag.empty else 0:,}")
print(f"Earlier-context admissions retained: {len(county_north_lake_lag) - len(lag_analysis) if not county_north_lake_lag.empty else 0:,}")
print(f"Observed later North Lake entries: {int(county_north_lake_lag.north_lake_reached.sum()) if not county_north_lake_lag.empty else 0:,}")
display(lag_summary)
display(lag_monthly.head(20))
display(county_north_lake_lag.head(10))


# %% [markdown] tags=["report_internal"]
# ##### Lag distribution and arrivals by entry month
#
# The boxplot shows days from jail entry to an observed North Lake entry. The line chart groups arrivals by the **county-jail entry month**, not the month of arrival at North Lake.

# %% [markdown] tags=["report_internal"]
# **Interpretation and remaining questions.** These are recorded same-stay transitions, not driving times or proof of a transfer operation. The 30-day denominator includes only entries with at least 30 days of observable follow-up. Open or incomplete records are not treated as non-arrivals; closed records without a later North Lake stint are counted separately. The source does not establish that every apparently open stay has ended, and a prior North Lake visit is not counted as a later arrival from the selected jail.

# %% [markdown] tags=["report_internal"]
# ##### Question 4 handoff data and narrative
#
# The derived data sheet contains one row per first qualifying county-jail visit per person and stay. It is included because the same-stay sequence, follow-up status, and lag calculations cannot be reconstructed safely from the four primary data sheets alone.

# %% [markdown] tags=["markdown-template:pax-question-4-summary"]
# **Finding.** The analysis follows **{q4_admissions:,} first qualifying county-jail visits** involving **{q4_people:,} identified people** in the {q4_window} entry cohort. A later North Lake stint appears in the same stay for **{q4_arrivals:,} observations**. Of those records, **{q4_direct:,}** have North Lake as the next recorded stint and **{q4_indirect:,}** have one or more recorded facilities in between. Among valid observed arrivals, the median elapsed time from county-jail entry to North Lake entry is **{q4_report_entry_median}**.
#
# **Follow-up and denominator.** The latest event observed in the selected detention paths is **{q4_followup_end_text}**. Follow-up varies by admission date, and this date does not establish complete follow-up for every person. **{q4_eligible:,}** entries have at least 30 days of observable follow-up. **{q4_within30:,}** of those valid observations reached North Lake within 30 days. The analysis keeps **{q4_open:,}** open or right-censored records, **{q4_incomplete:,}** incomplete-follow-up records, and **{q4_closed:,}** closed records without a later North Lake stint separate. These categories explain why the 30-day result is conditional and should not be read as an arrival rate for every entry.
#

#

#


# %% [markdown] tags=["data-guide:question-4", "report_internal"]
# {question_4_heading}
#
# **Supporting data and spreadsheet check.** The data sheet `county_jail_north_lake_lags` contains one row per first qualifying county-jail visit per person and stay, including the dates, route type, follow-up status, and lag fields. First filter `in_main_period` to true for every cohort check. Count the remaining rows to verify admissions. To verify the observed-arrival total, count rows with `north_lake_entry_at` filled in; for the 30-day result, count rows where `eligible_for_30_day_followup` and `north_lake_within_30_days` are both true. The median entry-to-entry lag can be checked by taking the median of `entry_to_north_lake_days` after excluding blank values and rows where `valid_duration_observation` is false.

#
# #### Selection and interpretation rules
#
# **Definitions.** “Entry-to-North Lake” is the elapsed time between the selected county-jail admission and the first subsequent North Lake admission within the same stay. Direct and indirect describe the recorded stint sequence; neither measure is driving time. A North Lake visit before the selected county-jail visit is retained as a prior visit and is not counted as the later transition.
#
# **How to read the chart.** The boxplot shows the distribution of entry-to-entry lags for each county jail. The line is the median, the box covers the middle half of observed lags, whiskers show the usual range under the standard boxplot rule, and circles mark unusually long observations. The monthly line counts observed later North Lake arrivals by the month of county-jail entry.

# %%
# Write Question 4's derived data sheet and narrative report entry.
q4_export = county_north_lake_lag.copy()
q4_export = q4_export.rename(columns={
    "person_id": "person_id",
    "stay_id": "stay_id",
    "detention_facility_group": "county_jail_group",
    "county_jail_entry_at": "county_jail_entry_at",
    "county_jail_exit_at": "county_jail_exit_at",
    "north_lake_entry_at": "north_lake_entry_at",
    "days_jail_entry_to_north_lake": "entry_to_north_lake_days",
    "days_jail_exit_to_north_lake": "exit_to_north_lake_days",
})
q4_cols = [
    "person_id", "stay_id", "county_jail_group", "county_jail_code", "county_jail_name",
    "county_jail_stint_order", "county_jail_entry_at", "county_jail_exit_at",
    "north_lake_entry_at", "north_lake_stint_order", "transfer_type", "intervening_stints",
    "entry_to_north_lake_days", "exit_to_north_lake_days", "prior_north_lake_visit",
    "followup_status", "eligible_for_30_day_followup", "north_lake_within_30_days",
    "valid_duration_observation", "sequence_quality_issue", "in_main_period",
]
for col in q4_cols:
    if col not in q4_export.columns:
        q4_export[col] = pd.NA
q4_export = q4_export[q4_cols].sort_values(["county_jail_group", "county_jail_entry_at", "person_id", "stay_id"])
q4_data_path = ANALYSIS_DIR / "county_jail_north_lake_lags.tsv"
q4_export.to_csv(q4_data_path, sep="\t", index=False)

q4_main = lag_analysis if not county_north_lake_lag.empty else pd.DataFrame()
q4_followup_end_text = (
    f'{observation_end:%B %-d, %Y}' if pd.notna(observation_end) else 'unavailable'
)
q4_admissions = len(q4_main)
q4_arrivals = int(q4_main["north_lake_stint_observed"].sum()) if not q4_main.empty else 0
q4_people = q4_main["person_id"].nunique() if not q4_main.empty else 0
q4_eligible = int(q4_main["eligible_for_30_day_followup"].sum()) if not q4_main.empty else 0
q4_within30 = int(q4_main["north_lake_within_30_days"].eq(True).sum()) if not q4_main.empty else 0
q4_open = int(q4_main["followup_status"].eq("open_or_right_censored").sum()) if not q4_main.empty else 0
q4_closed = int(q4_main["followup_status"].eq("closed_no_north_lake_observed").sum()) if not q4_main.empty else 0
q4_incomplete = int(q4_main["followup_status"].eq("incomplete_followup").sum()) if not q4_main.empty else 0
q4_direct = int(q4_main["transfer_type"].eq("direct").sum()) if not q4_main.empty else 0
q4_indirect = int(q4_main["transfer_type"].eq("indirect").sum()) if not q4_main.empty else 0
q4_entry_median = q4_main["valid_days_jail_entry_to_north_lake"].dropna().median() if not q4_main.empty else pd.NA
q4_exit_median = q4_main["valid_days_jail_exit_to_north_lake"].dropna().median() if not q4_main.empty else pd.NA
q4_report_entry_median = "not available" if pd.isna(q4_entry_median) else f"{q4_entry_median:.1f} days"
q4_report_exit_median = "not available" if pd.isna(q4_exit_median) else f"{q4_exit_median:.1f} days"
q4_window = f"{pd.Timestamp(START_DATE):%B %Y} through {pd.Timestamp(END_DATE):%B %Y}" if END_DATE is not None else f"{pd.Timestamp(START_DATE):%B %Y} through the latest available record"

display(q4_export.head(20))
print(f"Wrote {q4_data_path}")
print(f"Question 4 report entry recorded: {q4_admissions:,} admissions; {q4_arrivals:,} observed North Lake arrivals.")


# %%
q4_summary = render_markdown_template('pax-question-4-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q4_summary, 'pax-question-4-summary')

# %%
if not county_north_lake_lag.empty and county_north_lake_lag["north_lake_stint_observed"].any():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    lag_plot = lag_analysis.loc[
        lag_analysis.north_lake_stint_observed
        & lag_analysis.valid_duration_observation
    ]
    sns.boxplot(data=lag_plot, x="detention_facility_group", y="valid_days_jail_entry_to_north_lake", ax=axes[0])
    axes[0].set_title("Entry-to-entry lag")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Days from county-jail entry to North Lake entry")
    if not lag_monthly.empty:
        sns.lineplot(data=lag_monthly, x="entry_month", y="north_lake_arrivals", hue="detention_facility_group", marker="o", ax=axes[1])
        axes[1].set_title("Observed arrivals by jail-entry month")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("Observed arrivals")
        axes[1].tick_params(axis="x", rotation=45)
    else:
        axes[1].set_visible(False)
    fig.suptitle("Observed same-stay transitions to North Lake; valid arrivals only", y=1.02)
    plt.tight_layout()
    figman.render(fig, Q4_FIGURE_PATH.stem,
               alt_text='Observed same-stay county-jail to North Lake lags')

# %% [markdown] tags=["markdown-template:pax-question-4-data-sheet-note"]
# **Limitations.** The source provides recorded facility stints and dates, not a complete transport log. The follow-up cutoff is the latest dated event in the selected paths; continuity through that date is not independently documented. The four-jail mapping is provisional, and visits to different jail groups can overlap across the network, so per-jail counts should not be added as a unique-person total.

# %%
q4_data_sheet_note = render_markdown_template('pax-question-4-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q4_data_sheet_note, 'pax-question-4-data-sheet-note')

# %% [markdown] tags=["markdown-template:pax-question-5-heading"]
# ## 5. How do county jails contribute to the detention network's capacity?

# %%
question_5_heading = render_markdown_template('pax-question-5-heading', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(question_5_heading, 'pax-question-5-heading')

# %% [markdown] tags=["report_internal"]
# This first-pass analysis uses the County Jails utilization file's `daily_pop` measure for the four selected county-jail groups and North Lake. It reports daily population, person-days, monthly average population, monthly maximum, and coverage. The source records population measurements; it does not establish contractual capacity or what North Lake would have held without county jails.
#
# The common comparison window starts in January 2025 and ends at the last complete calendar month shared by all six selected facility codes (currently February 2026; March 2026 is partial). The validation cell checks duplicate facility-days and missing `daily_pop`/`midnight_pop` values and leaves missing facility-days as missing rather than zero. The local file provides field names but no fuller definition of those measures, so results are recorded-population summaries, not contractual capacity or a verified simultaneous headcount. North Lake's reported 1,800 figure remains an unverified question and is not used as a capacity threshold.

# %%
# First-pass capacity and population comparison from the County Jails utilization file.
capacity_source_path = county_jail_utilization_path
capacity_codes = {
    "CALHOMI": "Calhoun County Jail",
    "MONROMI": "Monroe County Jail (dorm)",
    "MNROEMI": "Monroe County Jail (main)",
    "STCLAMI": "St. Clair County Jail",
    "CHIPPMI": "Chippewa County Jail",
    "NRLKCMI": "North Lake Correctional Facility",
}
capacity_raw = pd.read_csv(capacity_source_path, parse_dates=["date"])
capacity_daily = capacity_raw.loc[
    capacity_raw["detention_facility_code"].isin(capacity_codes)
    & (capacity_raw["date"] >= pd.Timestamp(START_DATE))
].copy()
capacity_daily["facility_group"] = capacity_daily["detention_facility_code"].map(capacity_codes)
capacity_daily["month"] = capacity_daily["date"].dt.to_period("M").astype(str)

# Use the last complete month common to every selected facility.
capacity_last_complete_month = (
    capacity_daily.groupby("detention_facility_code")["date"].max().min().to_period("M") - 1
).strftime("%Y-%m")
capacity_daily = capacity_daily.loc[capacity_daily["month"] <= capacity_last_complete_month].copy()

capacity_monthly = (
    capacity_daily.groupby(["month", "facility_group", "detention_facility_code"], as_index=False)
    .agg(
        facility_days=("date", "nunique"),
        average_daily_population=("daily_pop", "mean"),
        maximum_daily_population=("daily_pop", "max"),
        population_days=("daily_pop", "sum"),
    )
    .sort_values(["month", "facility_group"])
)
capacity_monthly["is_county_jail"] = capacity_monthly["detention_facility_code"].isin(
    ["CALHOMI", "MONROMI", "MNROEMI", "STCLAMI", "CHIPPMI"]
)
capacity_county_monthly = (
    capacity_monthly.loc[capacity_monthly["is_county_jail"]]
    .groupby("month", as_index=False)
    .agg(
        county_jail_population_days=("population_days", "sum"),
        county_jail_average_population=("average_daily_population", "sum"),
        county_jail_maximum_component_population=("maximum_daily_population", "sum"),
    )
)
capacity_north_lake_monthly = capacity_monthly.loc[
    capacity_monthly["detention_facility_code"] == "NRLKCMI",
    ["month", "average_daily_population", "maximum_daily_population", "population_days"],
].rename(columns={
    "average_daily_population": "north_lake_average_population",
    "maximum_daily_population": "north_lake_maximum_population",
    "population_days": "north_lake_population_days",
})
capacity_comparison = capacity_county_monthly.merge(
    capacity_north_lake_monthly, on="month", how="outer"
).sort_values("month")

print(f"Capacity source: {capacity_source_path}")
print(f"Common complete-month window: {capacity_comparison['month'].min()} through {capacity_comparison['month'].max()}")
display(capacity_monthly.head(20))
display(capacity_comparison)

fig, ax = plt.subplots(figsize=(12, 5))
for label, group in capacity_monthly.groupby("facility_group"):
    ax.plot(group["month"], group["average_daily_population"], marker="o", label=label)
ax.set_title("Average recorded daily population by ICE detention facility")
ax.set_xlabel("Month")
ax.set_ylabel("Average daily population")
ax.tick_params(axis="x", rotation=45)
ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.show()


# %% [markdown] tags=["report_internal"]
# ##### Validate population coverage and measure grain
#
# The utilization file contains one row per facility and date in this extract. The
# local source does not document `daily_pop` and `midnight_pop` beyond their field
# names, so these results are reported as recorded population measures rather than
# contractual capacity or a verified simultaneous headcount. We check duplicate
# facility-days, missing values, expected calendar-day coverage, and the common
# complete-month window before aggregating. Missing rows are not filled with zero.

# %%
# Population-source audit: coverage, duplicates, missing measures, and complete months.
from deportation import audit_population_coverage

_capacity_result = audit_population_coverage(capacity_raw, capacity_codes, START_DATE)
_capacity_audit = _capacity_result["audit"]
capacity_coverage = _capacity_result["coverage"]
capacity_common_complete_months = _capacity_result["common_complete_months"]
capacity_duplicate_facility_days = _capacity_result["duplicate_count"]
capacity_measure_missing = _capacity_result["missing_counts"]
capacity_population_validation = _capacity_result["summary"]
display(capacity_population_validation.to_frame())
display(capacity_coverage.loc[~capacity_coverage["complete_month"]])
assert capacity_duplicate_facility_days == 0


# %% [markdown] tags=["report_internal"]
# ##### Question 5 handoff data and narrative
#
# The data sheet `county_jail_capacity_population` combines the daily population
# measure for the five selected county-jail facility codes and North Lake with
# monthly summaries and recorded county-jail-to-North-Lake transition counts. Its
# population rows describe the source's recorded occupancy measures; they do not
# establish contractual capacity, unique people, or what North Lake would have
# held without county-jail beds.

# %% [markdown] tags=["markdown-template:pax-question-5-summary"]
# **Finding.** In the common complete-month window **{q5_window}**, the five selected county-jail facility codes recorded an average combined daily population of **{q5_avg_text}** and a monthly peak of **{q5_county_peak:,}**. North Lake recorded an average daily population of **{q5_north_avg_text}** and a monthly peak of **{q5_north_peak:,}**. These are recorded population measures, not contractual capacity, verified simultaneous occupancy, or a count of unique people.
#
# The same window contains **{q5_total_entries:,}** selected county-jail entries and **{q5_total_arrivals:,}** later North Lake arrivals in the separate same-stay lag analysis. Those event counts should not be added to population totals: people can appear in multiple events, and population-days are repeated daily measurements.
#
# **Monthly comparison.**
#
# {q5_month_table}
#


# Missing facility-days are not evidence of zero population. The comparison does not establish that county-jail beds caused North Lake occupancy.

# %%
# Build Question 5's daily and monthly handoff tables.
# The five county-jail facility codes include Monroe's main jail and dorm; they
# are combined for an occupancy comparison, while facility rows remain visible.
_q5_selected_months = set(capacity_common_complete_months)
_q5_daily = capacity_daily.loc[capacity_daily["month"].isin(_q5_selected_months)].copy()
_q5_daily["daily_pop"] = pd.to_numeric(_q5_daily["daily_pop"], errors="coerce")
_q5_daily["midnight_pop"] = pd.to_numeric(_q5_daily["midnight_pop"], errors="coerce")
_q5_county_codes = [code for code in capacity_codes if code != "NRLKCMI"]
_q5_daily_wide = (_q5_daily.pivot_table(
    index="date", columns="detention_facility_code", values="daily_pop", aggfunc="first"
).reindex(columns=list(capacity_codes)).sort_index())
_q5_daily_wide["county_jail_recorded_population"] = _q5_daily_wide[_q5_county_codes].sum(axis=1, min_count=len(_q5_county_codes))
_q5_daily_wide["north_lake_recorded_population"] = _q5_daily_wide["NRLKCMI"]
_q5_daily_wide = _q5_daily_wide.reset_index()
_q5_daily_wide["month"] = _q5_daily_wide["date"].dt.to_period("M").astype(str)

# Monthly population summaries use sums of daily recorded populations as
# population-days; they are not distinct-person counts.
_q5_monthly_population = (_q5_daily_wide.groupby("month", as_index=False)
    .agg(
        county_jail_average_recorded_population=("county_jail_recorded_population", "mean"),
        county_jail_peak_recorded_population=("county_jail_recorded_population", "max"),
        county_jail_population_days=("county_jail_recorded_population", "sum"),
        north_lake_average_recorded_population=("north_lake_recorded_population", "mean"),
        north_lake_peak_recorded_population=("north_lake_recorded_population", "max"),
        north_lake_population_days=("north_lake_recorded_population", "sum"),
        observed_days=("date", "nunique"),
    ))
_q5_monthly_jail = (lag_monthly.groupby("entry_month", as_index=False)
    .agg(
        county_jail_entries=("admissions", "sum"),
        observed_north_lake_arrivals=("north_lake_arrivals", "sum"),
        direct_north_lake_arrivals=("direct_arrivals", "sum"),
        indirect_north_lake_arrivals=("indirect_arrivals", "sum"),
    ).rename(columns={"entry_month": "month"}))
q5_monthly_summary = _q5_monthly_population.merge(_q5_monthly_jail, on="month", how="left")
for _c in ["county_jail_entries", "observed_north_lake_arrivals", "direct_north_lake_arrivals", "indirect_north_lake_arrivals"]:
    q5_monthly_summary[_c] = q5_monthly_summary[_c].fillna(0).astype(int)
q5_monthly_summary["county_jail_population_share_of_selected_facilities"] = (
    q5_monthly_summary["county_jail_average_recorded_population"]
    / (q5_monthly_summary["county_jail_average_recorded_population"] + q5_monthly_summary["north_lake_average_recorded_population"])
)
q5_monthly_summary = q5_monthly_summary.sort_values("month")

# A wide daily table is convenient for spreadsheet review and preserves missing
# facility-days as blank values. The monthly rows are appended with a row grain
# marker in the separate data sheet below.
q5_daily_export = _q5_daily_wide.copy()
q5_daily_export["row_grain"] = "one row per common-window date"
q5_daily_export["population_measure"] = "daily_pop; missing facility-days remain blank"
q5_monthly_export = q5_monthly_summary.copy()
q5_monthly_export["date"] = pd.NaT
q5_monthly_export["row_grain"] = "one row per common complete month"
q5_monthly_export["population_measure"] = "daily_pop aggregates; population-days are sums of recorded daily populations"
# Keep daily and monthly rows in one data sheet while preserving every field.
# Fields that do not apply to a row grain remain blank.
q5_data_export = pd.concat([q5_daily_export, q5_monthly_export], ignore_index=True, sort=False)
q5_export_columns = [
    "date", "month", "row_grain", "population_measure", *list(capacity_codes),
    "county_jail_recorded_population", "north_lake_recorded_population",
    "county_jail_average_recorded_population", "county_jail_peak_recorded_population",
    "county_jail_population_days", "north_lake_average_recorded_population",
    "north_lake_peak_recorded_population", "north_lake_population_days",
    "observed_days", "county_jail_entries", "observed_north_lake_arrivals",
    "direct_north_lake_arrivals", "indirect_north_lake_arrivals",
    "county_jail_population_share_of_selected_facilities",
]
q5_data_export = q5_data_export.reindex(columns=[c for c in q5_export_columns if c in q5_data_export.columns])
q5_data_path = ANALYSIS_DIR / "county_jail_capacity_population.tsv"
q5_data_export.to_csv(q5_data_path, sep="\t", index=False)

display(q5_monthly_summary)
print(f"Wrote {q5_data_path} with {len(q5_data_export):,} rows ({len(q5_daily_export):,} daily and {len(q5_monthly_export):,} monthly).")


q5_window = f"{q5_monthly_summary['month'].min()} through {q5_monthly_summary['month'].max()}" if not q5_monthly_summary.empty else "the common complete-month window"
q5_county_peak = int(q5_monthly_summary["county_jail_peak_recorded_population"].max()) if not q5_monthly_summary.empty else 0
q5_north_peak = int(q5_monthly_summary["north_lake_peak_recorded_population"].max()) if not q5_monthly_summary.empty else 0
q5_county_avg = q5_monthly_summary["county_jail_average_recorded_population"].mean() if not q5_monthly_summary.empty else pd.NA
q5_north_avg = q5_monthly_summary["north_lake_average_recorded_population"].mean() if not q5_monthly_summary.empty else pd.NA
q5_total_entries = int(q5_monthly_summary["county_jail_entries"].sum()) if not q5_monthly_summary.empty else 0
q5_total_arrivals = int(q5_monthly_summary["observed_north_lake_arrivals"].sum()) if not q5_monthly_summary.empty else 0
q5_avg_text = "not available" if pd.isna(q5_county_avg) else f"{q5_county_avg:,.1f}"
q5_north_avg_text = "not available" if pd.isna(q5_north_avg) else f"{q5_north_avg:,.1f}"
q5_month_lines = ["| Month | County-jail average | North Lake average | County-jail entries | Observed later North Lake arrivals |", "| --- | ---: | ---: | ---: | ---: |"]
for row in q5_monthly_summary.itertuples():
    q5_month_lines.append(f"| {row.month} | {row.county_jail_average_recorded_population:,.1f} | {row.north_lake_average_recorded_population:,.1f} | {int(row.county_jail_entries):,} | {int(row.observed_north_lake_arrivals):,} |")
q5_month_table = "\n".join(q5_month_lines)

print(f"Question 5 report entry recorded: {q5_total_entries:,} county-jail entries and {q5_total_arrivals:,} later North Lake arrivals.")


# %%
q5_summary = render_markdown_template('pax-question-5-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q5_summary, 'pax-question-5-summary')

# %%
# Keep the visual focused on the question: how the selected county-jail
# occupancy compares with North Lake over the common complete-month window.
_q5_plot = _q5_daily_wide.melt(
    id_vars=["date"],
    value_vars=["county_jail_recorded_population", "north_lake_recorded_population"],
    var_name="facility_group", value_name="recorded_population",
)
_q5_plot["facility_group"] = _q5_plot["facility_group"].replace({
    "county_jail_recorded_population": "Five selected county-jail facilities",
    "north_lake_recorded_population": "North Lake Correctional Facility",
})
fig, ax = plt.subplots(figsize=(12, 5))
sns.lineplot(data=_q5_plot, x="date", y="recorded_population", hue="facility_group", ax=ax)
ax.set_title("Recorded daily population: selected county jails and North Lake")
ax.set_xlabel("Date")
ax.set_ylabel("People recorded in daily population measure")
ax.legend(title="Facility group", loc="upper left")
plt.tight_layout()
figman.render(fig, Q5_FIGURE_PATH.stem,
               alt_text='Recorded daily population: selected county jails and North Lake')


# %% [markdown] tags=["markdown-template:pax-question-5-data-sheet-note"]
# **The 1,800 question.** The reported North Lake figure of 1,800 remains an open question because no source, date, or definition has been established for it. This analysis does not use 1,800 as a capacity limit or claim that the observed population peak is capacity.
#
#
# **Limitations.** The population measures have limited source documentation. This analysis does not establish contractual, operational, or legal capacity; county authorization; specific harms; or a counterfactual North Lake population without county jails.
# %% [markdown] tags=["data-guide:question-5", "report_internal"]
# {question_5_heading}
#
# **Spreadsheet check.** To reproduce the monthly average, average the daily `daily_pop` values for the relevant facility group within each month. To reproduce population-days, sum those daily values. To check the transition counts, sum the monthly `county_jail_entries` and `observed_north_lake_arrivals` rows; these are event counts from the separate recorded-stint analysis, not unique people.

#
# #### Selection and interpretation rules
#
# **How to read the figure.** The blue line sums the recorded daily population measure across the five selected county-jail facility codes, including Monroe's main jail and dorm. The orange line shows North Lake's recorded daily population measure. Missing facility-days remain missing rather than being treated as zero. The figure shows co-occurring recorded occupancy; it does not show that county-jail beds caused North Lake occupancy or that removing them would produce a specific counterfactual population.

# %%
q5_data_sheet_note = render_markdown_template('pax-question-5-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(q5_data_sheet_note, 'pax-question-5-data-sheet-note')

# %% [markdown] tags=["report_internal"]
# #### Generate Pax handoff artifacts
#
# Write the companion data files and reference documents. The report and guide are written by the final cell.

# %% tags=["pax_table_metadata"]
# Register the Pax data sheets with the shared metadata-aware export boundary.
# These schemas live here, beside the Pax calculations and report assembly, so
# changes to a derived field require updating its analyst-facing documentation.
from deportation.table_metadata import Column, Table
import shutil
import subprocess

table_frames = OrderedDict([
    ('oakland_jail_starts', q1_data),
    ('four_jail_arrest_origins', q2_export),
    ('willow_run_source_assessment', q3_source_assessment),
    ('county_jail_north_lake_lags', q4_export),
    ('county_jail_capacity_population', q5_data_export),
])
table_descriptions = {
    'oakland_jail_starts': 'Monthly and all-period counts of retained ICE arrest records recorded at Oakland County Jail.',
    'four_jail_arrest_origins': 'One row per person/stay/destination-jail admission used to classify the recorded arrest origin.',
    'willow_run_source_assessment': 'Source-assessment rows documenting the available airport and departure-field evidence relevant to Willow Run.',
    'county_jail_north_lake_lags': 'One row per selected county-jail visit with subsequent North Lake follow-up fields.',
    'county_jail_capacity_population': 'Daily facility populations and monthly population and transfer summaries for the common complete window.',
}
_common_descriptions = {
    'unique_identifier': ('Person identifier supplied by DeportationData.', 'Retained from the source person identifier; blank values remain blank.'),
    'stay_ID': ('Identifier for the detention stay.', 'Retained from the source stay_ID field.'),
    'stint_ID': ('Identifier for the detention stint.', 'Retained from the source stint_ID field.'),
    'stint_order': ('Order of the stint within the recorded stay path.', 'Copied or derived from the source journey order.'),
    'apprehension_date': ('Date ICE recorded the administrative arrest.', 'Retained from the source apprehension_date field.'),
    'event_landmark': ('Original landmark or place description recorded for the arrest.', 'Retained from the source event_landmark field.'),
    'book_in_date_time': ('Timestamp when the person was booked into a facility.', 'Retained from the source booking timestamp.'),
    'detention_facility_code': ('Code identifying the detention facility.', 'Retained from the source facility code.'),
    'detention_facility_group': ('Analysis grouping for the selected county-jail facility.', 'Mapped from the source facility code using the documented four-jail mapping.'),
    'detention_facility': ('Name of the detention facility.', 'Retained from the source facility name.'),
    'origin_city': ('Recorded city of the linked ICE arrest.', 'Joined from the linked arrest record.'),
    'origin_state': ('Recorded state of the linked ICE arrest.', 'Joined from the linked arrest record.'),
    'origin_county': ('County assigned to the recorded arrest place when the geographic match is usable.', 'Derived from the state-and-place crosswalk; unresolved when the source geography cannot support an assignment.'),
    'origin_category': ('Summary category for the recorded arrest origin.', 'Derived from linked status, state, county match, and destination-jail county.'),
    'link_status': ('Status of the link between the detention admission and an arrest record.', 'Derived from the available person/stay linkage; ambiguous and missing links are retained.'),
    'geography_status': ('Status of the arrest-place geographic match.', 'Derived from the place-to-county crosswalk and ambiguity checks.'),
    'previous_facility': ('Immediately preceding facility in the recorded source path.', 'Derived by ordering recorded stints within the same person and stay.'),
    'month': ('Calendar month for the row.', 'Derived from the applicable event date or supplied monthly summary period.'),
    'date': ('Calendar date for a daily population row.', 'Retained from the daily population source; blank on monthly summary rows.'),
}
def _info(column, table_name):
    if column in _common_descriptions:
        return _common_descriptions[column]
    if column == 'arrest_records': return ('Number of ICE arrest records in the month.', 'Counted from the Oakland County Jail arrest cohort; the ALL MONTHS row is a total, not another month.')
    if column == 'identified_people': return ('Number of distinct nonblank person identifiers.', 'Counted distinctly within the displayed period; monthly distinct counts should not be added.')
    if column in {'origin_county_fips','reviewed_landmark_county_fips'}: return ('FIPS code for the assigned or reviewed county.', 'Derived from the geographic crosswalk or landmark audit.')
    if column.endswith('_at'): return ('Timestamp for the named event.', f'Retained or derived from the corresponding event timestamp for this {table_name} table.')
    if column.endswith('_days'): return ('Elapsed days for the named interval.', 'Derived by subtracting the start event date from the end event date; negative or missing values are retained for review.')
    if column in {'transfer_type','followup_status','sequence_quality_issue','city_landmark_audit_status','reviewed_landmark_county','row_grain','population_measure'}: return ('Analysis classification or row annotation.', 'Derived from the documented sequence, geography, or population-row rules.')
    if column.startswith(('county_jail_','north_lake_')) or column.endswith('_population') or column.endswith('_population_days') or column.endswith('_arrivals') or column.endswith('_entries') or column.endswith('_share_of_selected_facilities'):
        return ('Population or event summary measure for the named facility group.', 'Derived by aggregating the retained daily population or monthly event records at the stated row grain.')
    if column in {'records','people','duplicate_filtered_records','willow_run_value_matches'}: return ('Count recorded in the source assessment.', 'Calculated from the corresponding source-assessment evidence rows.')
    return (f'Field retained for spreadsheet analysis: {column}.', f'Retained or derived by the Pax analysis for the {table_name} data sheet; see the analysis narrative for its role.')

table_specs = OrderedDict()
for _name, _frame in table_frames.items():
    _table = Table(_name, table_descriptions[_name])
    for _column in _frame.columns:
        _description, _derivation = _info(_column, _name)
        _table.add_column(Column(_column, _description, _derivation))
    table_specs[_name] = _table

# Rewrite the five Pax sheets through the schema validator and generate the
# companion definitions and derivations documents.
_pandoc = shutil.which('pandoc')
if _pandoc is None:
    raise RuntimeError(f'Pandoc is required to generate {REPORT_NAME} table documentation.')
for _name, _frame in table_frames.items():
    _table = table_specs[_name]
    _table.to_csv(_frame, ANALYSIS_DIR / f'{_name}.tsv', sep='\t', index=False)
    for _variant, _title, _template in [
        ('definitions', 'Column definitions', '* **{{column_name}}**: {{column_description}}'),
        ('derivations', 'Column derivations', '* **{{column_name}}**: {{column_derivation}}'),
    ]:
        _md = ANALYSIS_DIR / f'{_name}_{_variant}.md'
        _docx = ANALYSIS_DIR / f'{_name}_{_variant}.docx'
        _md.write_text(
            f'# {_name}: {_title}\n\n{_table.description}\n\n'
            + _table.docs_to_output(template=_template) + '\n', encoding='utf-8'
        )
        subprocess.run([_pandoc, _md.name, '-o', _docx.name, '-f', 'markdown-implicit_figures'], check=True, cwd=ANALYSIS_DIR)
        print(f'Wrote {_md}')
        print(f'Wrote {_docx}')


# %% [markdown]
# ## Frequently asked questions

# %% [markdown] tags=["markdown-template:pax-faq"]
# **Is this a statewide report?** No. Question 1 concerns Oakland County Jail; the other questions assess selected facilities and available sources. Arrest origins may be outside Michigan. The main arrest and admission window is {window_label}; source-specific windows are stated with the findings.
#
# **Does no recorded North Lake arrival mean a person never went there?** No. Follow-up varies, and missing or incomplete records limit what can be concluded. The latest observed event is {q4_followup_end_text}; it does not establish complete follow-up for everyone.
#
# **Are population measures counts of people or capacity?** No. Daily populations and repeated daily measurements differ from distinct people and verified capacity. Missing observations do not establish zero population. The comparison does not establish a causal effect on North Lake occupancy.
#
# **What are detention stays, stints, and linked paths?** A stay is a continuous detention episode that can contain multiple facility stints. The [DDP codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays) describes the arrest-to-stay linkage. The facility-path analyses retain the selected stay's recorded stints, including earlier or later context outside the admission window. Source linkage can be absent or ambiguous, booking can precede arrest, and event order or duration can be uncertain. These are recorded administrative sequences, not complete transport logs or proof that a detainer or local agency caused detention, transfer, release, or departure.
#
# {BOOKED_IS_NOT_DEPORTED_FAQ}
#
# {OAKLAND_COUNTS_DIFFER_FAQ}
#
# **Where are the detailed definitions and calculation rules?** See the companion **Pax Data and Methods Guide**, organized under the same five numbered questions as this report.

# %%
report_faq = render_markdown_template('pax-faq', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
markdown(report_faq, 'pax-faq')

# %%
# Build the Data Tables guide section from the table metadata.
report_data_table_lines = [
    '## Data Tables', '',
    'The analysis is accompanied by five data sheets. Each has the row grain described below. Paired definitions and derivations documents explain the fields and how they were produced. Names are shown without file extensions so they can be used as spreadsheet or document names.', '',
]
for _table_name, _table_spec in table_specs.items():
    report_data_table_lines.extend([
        f'### {_table_name}', '', _table_spec.description, '',
        f'Data sheet: `{_table_name}`',
        f'Column definitions: `{_table_name}_definitions`',
        f'Column derivations: `{_table_name}_derivations`',
        '', '#### Column definitions', '',
        _table_spec.docs_to_output(template='* **{{column_name}}**: {{column_description}}'),
        '', '#### Column derivations', '',
        _table_spec.docs_to_output(template='* **{{column_name}}**: {{column_derivation}}'), '',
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
# **What period and geography does the report cover?** The main arrest and admission window is {window_label}. Question 1 concerns arrests recorded at Oakland County Jail. Questions 2 and 4 concern admissions to four selected Michigan county-jail groups and their linked detention paths; origins may be outside Michigan. Question 3 states its departure-date window, and Question 5 states the usable population window in its answer. This is a selected-facility network analysis, not a comprehensive statewide arrest report. Linked detention paths may extend beyond the admission cutoff; the latest event observed in the lag analysis is {q4_followup_end_text}, which does not establish complete follow-up for every person.
#
# **Why are Oakland County arrests and Oakland County Jail starts different measures?** The shared Oakland arrest cohort uses recorded apprehension cities matched to Oakland County. Question 1 instead selects the exact arrest landmark `OAKLAND COUNTY JAIL, PONTIAC, MI`, regardless of a missing or conflicting city. It contains {q1_records:,} retained arrest records identifying {q1_people:,} distinct people; {q1_arrests_missing_person_id:,} records lack a person identifier. The detention-stints source has no Oakland County Jail facility rows, so it does not support a comparable count of detention stays or stints beginning there. A matched detainer is not evidence of an arrest at a jail, and a city-only arrest label does not identify a facility.
#
# **How were arrest origins assigned to counties?** Question 2 uses the linked arrest city and state, the Missouri Census Data Center's 2020 place-to-county crosswalk (available through its [geographic reference page](https://mcdc.missouri.edu/geography/reference/)), and project-maintained Michigan aliases. Multiple linked arrests, missing geography, unmatched cities, and multi-county city matches remain explicit statuses; no county is chosen arbitrarily. A known non-Michigan state can establish an out-of-state origin even if the county remains unresolved. This is a name-based arrest-location classification, not residence or exact address geocoding. Review `geography_status`, `link_status`, `origin_county`, and `origin_category` in `four_jail_arrest_origins`.
#
# The supplemental Oakland city-based cohort uses a different inclusion rule: an ambiguous city is included in every matching county cohort. Those county totals may overlap and should not be summed as unique arrests. That rule does not replace Question 2's unresolved origin statuses or restrict the network analyses to Oakland County.
#
# **How do arrest origin and previous detention facility differ?** Arrest origin is the recorded city and state of the linked ICE arrest. The previous facility is the immediately preceding recorded detention stint before an admission to a selected jail. These describe different events. No earlier recorded stint means the source path contains no earlier facility; it does not prove that no earlier detention occurred. Reviewed landmark conflicts are audit flags and do not override the city-based origin classification.
#
# **How are events, people, and duplicates counted?** Arrest totals count retained arrest records, while person totals count distinct nonblank identifiers. One person can appear in multiple events, months, jail groups, or stays. Question 2 has one row per person/stay/destination-jail admission; a stay visiting two selected jails can contribute to both destinations. Jail columns therefore cannot be added as a unique-person or network total. The source's `duplicate_drop_row` flag is excluded when selecting core arrest and stint records; repeated retained events and facility visits remain separate. Population measurements in Question 5 use a separate source and are not arrest or unique-person counts. Check each data sheet's stated row grain before summing it.
#
# **What are detention stays, stints, and linked paths?** A stay is a continuous detention episode that can contain multiple facility stints. The [DDP codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays) describes the arrest-to-stay linkage. The facility-path analyses retain the selected stay's recorded stints, including earlier or later context outside the admission window. Source linkage can be absent or ambiguous, booking can precede arrest, and event order or duration can be uncertain. These are recorded administrative sequences, not complete transport logs or proof that a detainer or local agency caused detention, transfer, release, or departure. The supplemental Oakland Sankey displays at most three detention stints by default; that display limit does not remove later stints from the full path tables.
#
# **What do direct and indirect North Lake transitions mean?** Direct means North Lake is the next recorded stint after the selected county-jail visit. Indirect means one or more recorded facilities intervene within the same stay. Entry-to-entry lag is elapsed time from county-jail admission to the first subsequent North Lake admission; it is not driving time. A North Lake visit preceding the selected jail visit is not counted as a later transition. Question 4 selects the first qualifying visit among the selected county jails within each person/stay path, rather than counting every jail admission or return visit. Check `county_jail_north_lake_lags`, including the dates, route type, `prior_north_lake_visit`, and sequence-quality fields.
#
# **Does no observed North Lake arrival mean a person never went there?** No. Follow-up varies by admission date. Open or right-censored records, incomplete follow-up, and closed records without a later recorded North Lake stint are reported separately. The 30-day calculation uses entries eligible for at least 30 days of observable follow-up and preserves duration-quality exclusions. First filter `in_main_period` to true when reproducing the entry-cohort results, then apply the relevant follow-up and validity flags. The latest observed event date does not establish that every apparently open stay has ended or that later events could not occur.
#
# **Why can't the available sources establish a Willow Run deportation count?** The source assessment found no suitable removals or flight dataset and no local value matching Willow Run, `YIP`, `KYIP`, or port code `3882`. Detroit departure labels are not specific enough to identify Willow Run, and Oakland County International Airport is PTK, a different airport. Detainer records are requests and recorded dispositions, not a removal-event census. The result is a documented source gap, not a measured zero. Review `willow_run_source_assessment` and `WILLOW_RUN_INVESTIGATION.md`.
#
# **Why are population, population-days, people, and capacity different?** Question 5 compares recorded daily population measures for selected county-jail facilities and North Lake. Monthly averages and peaks summarize those daily measurements; population-days sum repeated daily measurements. Neither is a count of distinct people or a verified contractual capacity. The local utilization source does not define `daily_pop` and `midnight_pop` beyond their field names. Missing facility-days remain missing in the source-based tables and are not evidence of zero population. The reported North Lake figure of 1,800 has no established source, date, or definition here, so it is not used as a capacity limit. These co-occurring population measures do not establish a counterfactual North Lake population without county jails.
#
# **How can I check the source records and calculations?** Use `oakland_jail_starts` for Question 1, `four_jail_arrest_origins` for Question 2, `willow_run_source_assessment` for Question 3, `county_jail_north_lake_lags` for Question 4, and `county_jail_capacity_population` for Question 5. Paired definitions and derivations documents state the row grain and field meanings. The first sheet contains monthly rows and an `ALL MONTHS` total; the population sheet combines daily and monthly rows distinguished by `row_grain`, so those rows must not be summed together. Source identifiers and provenance fields, where provided, support tracing derived records back to the input data. Recorded events do not establish residence, authorization, legal validity, intent, or causation.{GUIDE_REPRODUCE_SECTION}

# %% [markdown] tags=["data-guide:source-sheet-references", "report_internal"]
# ## Additional source-sheet references
#
# The data sheets `oakland_jail_starts`, `four_jail_arrest_origins`, `willow_run_source_assessment`, `county_jail_north_lake_lags`, and `county_jail_capacity_population` support the answers.
#
# The monthly breakdown and all-month total are in the data sheet `oakland_jail_starts`.
#
# The data sheet `four_jail_arrest_origins` contains every row and status.
#
# The data sheet `willow_run_source_assessment` records this field and source check.
#
# The data sheet `county_jail_capacity_population` contains the daily facility fields and monthly summaries used here.

# %% [markdown] tags=["data-guide:data-tables", "report_internal"]
# {report_data_tables}

# %%
# Render after all calculations; the exporter writes the companion guide from these sections.
for section_name, section_text in render_tagged_markdown_cells(
    'data-guide', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH,
):
    emit({"kind": "guide", "name": section_name, "text": section_text}, **{"text/markdown": section_text})

# %%
os.makedirs(EXPORT_DIR, exist_ok=True)

# The inclusion flag is an audit invariant, not a useful spreadsheet field.
# Every export is built from rows already selected by explicit cohort and
# duplicate rules below; fail loudly if a future change introduces a mixed flag.
export_source_audit = []

def _record_export_audit(name, retained_rows, source_rows=None, duplicate_exclusions=0, other_exclusions=0, note=""):
    export_source_audit.append({
        "export": name,
        "retained_rows": int(retained_rows),
        "source_rows_before_export": source_rows,
        "duplicate_rows_excluded": duplicate_exclusions,
        "other_rows_excluded": other_exclusions,
        "note": note,
    })

def _write_export(frame, key):
    frame = frame.copy()
    if "include_in_analysis" in frame.columns:
        values = frame["include_in_analysis"].dropna().astype(bool)
        if not values.all() or frame["include_in_analysis"].isna().any():
            raise ValueError(f"{key}: include_in_analysis contains a value other than True")
        frame = frame.drop(columns=["include_in_analysis"])
    path = os.path.join(EXPORT_DIR, EXPORT_FILES[key])
    frame.to_csv(path, sep="\t", index=False)
    print(f"{key}: {len(frame):,} rows -> {path}")
    return path

def _organize_export(frame, left_columns):
    """Put useful spreadsheet fields first and provenance/audit fields last."""
    frame = frame.copy()
    right_columns = [
        c for c in frame.columns
        if c != "include_in_analysis" and (
            c.startswith(("duplicate_", "file_", "sheet_", "row_"))
            or c in {"source_row_complete", "source_measure"}
            or c in {"counting_grain", "sequence_uncertain", "order_uncertain"}
        )
    ]
    left = [c for c in left_columns if c in frame.columns and c not in right_columns]
    middle = [c for c in frame.columns if c not in {*left, *right_columns}]
    return frame[[*left, *middle, *right_columns]]

# One row per accepted Oakland arrest-linked journey (the apprehension row).
oakland_arrest_journeys_export = oakland_journeys.loc[
    oakland_journeys.event_type.eq("apprehension")
].copy()
# Flatten the first three recorded detention stints onto each arrest row so
# spreadsheet users can inspect the journey without joining on stay_id.
_journey_detention = oakland_journeys.loc[
    oakland_journeys.event_type.eq("detention")
].sort_values(["journey_id", "stop_order", "entered_at", "stint_id"]).copy()
_journey_detention["journey_stint_number"] = _journey_detention.groupby("journey_id").cumcount() + 1
for _n in range(1, 4):
    _stage = _journey_detention.loc[
        _journey_detention.journey_stint_number.eq(_n),
        ["journey_id", "facility_code", "location", "stint_id", "entered_at", "left_at", "stint_release_reason"],
    ].drop_duplicates("journey_id").set_index("journey_id").rename(columns={
        "facility_code": f"stint_{_n}_facility_code",
        "location": f"stint_{_n}_facility_name",
        "stint_id": f"stint_{_n}_id",
        "entered_at": f"stint_{_n}_entry_at",
        "left_at": f"stint_{_n}_exit_at",
        "stint_release_reason": f"stint_{_n}_release_reason",
    })
    oakland_arrest_journeys_export = oakland_arrest_journeys_export.merge(
        _stage, left_on="journey_id", right_index=True, how="left",
    )
_journey_routes = (_journey_detention.groupby("journey_id")["location"]
    .apply(lambda values: " -> ".join(values.dropna().astype(str)))
    .rename("full_recorded_route"))
oakland_arrest_journeys_export = oakland_arrest_journeys_export.merge(
    _journey_routes, left_on="journey_id", right_index=True, how="left"
)
oakland_arrest_journeys_export["arrest_county_name"] = "Oakland County"
oakland_arrest_journeys_export["arrest_county_fips"] = "26125"
oakland_arrest_journeys_export = oakland_arrest_journeys_export.drop(
    columns=["facility_code", "stint_id", "county", "left_at", "stint_release_reason", "event_type", "stop_order"],
    errors="ignore",
)
# Rename source apprehension fields only in this spreadsheet export. The
# analytical dataframes retain the source vocabulary (apprehension_*).
oakland_arrest_journeys_export = oakland_arrest_journeys_export.rename(columns={
    "apprehension_date": "arrest_date",
    "city_key": "arrest_city",
    "city": "arrest_city_original",
    "state": "arrest_state",
    "location": "arrest_landmark",
    "apprehension_city_common_case": "arrest_city",
    "apprehension_city_original": "arrest_city_original",
    "event_landmark": "arrest_landmark",
    "entered_at": "arrest_at",
})
oakland_arrest_journeys_export["counting_grain"] = "one row per source arrest/journey"
oakland_arrest_journeys_export["source_row_complete"] = ~oakland_arrest_journeys_export[[
    "person_id", "file_original_arrest", "sheet_original_arrest", "row_original_arrest"
]].isna().any(axis=1)
oakland_arrest_journeys_export = _organize_export(oakland_arrest_journeys_export, [
    "journey_id", "person_id", "stay_id", "arrest_county_name",
    "arrest_county_fips", "arrest_date", "arrest_city",
    "arrest_city_original", "arrest_state", "arrest_landmark", "arrest_at",
    "stint_1_facility_code", "stint_1_facility_name", "stint_1_id",
    "stint_1_entry_at", "stint_2_facility_code", "stint_2_facility_name",
    "stint_1_exit_at", "stint_1_release_reason", "stint_2_id",
    "stint_2_entry_at", "stint_2_exit_at", "stint_2_release_reason",
    "stint_3_facility_code", "stint_3_facility_name", "stint_3_id",
    "stint_3_entry_at", "stint_3_exit_at", "stint_3_release_reason",
    "full_recorded_route",
])
_record_export_audit(
    "oakland_arrest_journeys", len(oakland_arrest_journeys_export),
    source_rows=len(oakland_candidates),
    duplicate_exclusions=len(oakland_duplicate_arrests),
    other_exclusions=int(oakland_invalid_source_rows),
    note="Ambiguous city names are included in every matching county cohort; source duplicate flags and missing journey identifiers are excluded.",
)
_write_export(oakland_arrest_journeys_export, "oakland_arrest_journeys")

# One row per selected person/stay/jail admission. This is a first target stint,
# so repeated visits can produce multiple rows for one identified person.
four_county_jail_admissions_export = four_jail_origins.copy()
four_county_jail_admissions_export["counting_grain"] = "one row per person/stay/target-jail admission"
four_county_jail_admissions_export["origin_linked"] = four_county_jail_admissions_export["origin_city"].ne("Unlinked or missing")
four_county_jail_admissions_export["jail_admission_at"] = four_county_jail_admissions_export["book_in_date_time"]
four_county_jail_admissions_export["jail_release_at"] = four_county_jail_admissions_export["book_out_date_time"]
four_county_jail_admissions_export["stay_admission_at"] = four_county_jail_admissions_export["stay_book_in_date_time"]
four_county_jail_admissions_export["stay_release_at"] = four_county_jail_admissions_export["stay_book_out_date_time"]
four_county_jail_admissions_export = _organize_export(four_county_jail_admissions_export, [
    "person_id", "stay_ID", "stint_ID", "detention_facility_group",
    "detention_facility_code", "facility", "stint_order",
    "jail_admission_at", "jail_release_at", "stay_admission_at",
    "stay_release_at", "book_in_date_time", "book_out_date_time",
    "origin_city", "origin_state",
    "apprehension_date", "apprehension_city_common_case",
    "entry_date", "entry_status",
])
_four_code_literals = ", ".join("'" + str(code).replace("'", "''") + "'" for code in county_jail_codes)
_four_jail_source_audit = con.execute(f"""
    SELECT count(*) AS source_rows,
           sum(CASE WHEN COALESCE(duplicate_drop_row, FALSE) THEN 1 ELSE 0 END) AS duplicate_rows
    FROM detention_stints
    WHERE detention_facility_code IN ({_four_code_literals})
      AND (?::DATE IS NULL OR book_in_date_time::DATE >= ?::DATE)
      AND (?::DATE IS NULL OR book_in_date_time::DATE <= ?::DATE)
""", [START_DATE, START_DATE, END_DATE, END_DATE]).fetchdf().iloc[0]
_record_export_audit(
    "four_county_jail_admissions", len(four_county_jail_admissions_export),
    source_rows=int(_four_jail_source_audit["source_rows"]),
    duplicate_exclusions=int(_four_jail_source_audit["duplicate_rows"]),
    other_exclusions=(int(_four_jail_source_audit["source_rows"])
                      - int(_four_jail_source_audit["duplicate_rows"])
                      - len(four_county_jail_admissions_export)),
    note="Duplicate target stints and repeated visits within a person/stay/jail group are excluded before export.",
)
_write_export(four_county_jail_admissions_export, "four_county_jail_admissions")

# County Jails' daily population file supports a daily-population extract. The
# wide format has one daily_pop column per selected facility code. Missing dates
# are retained as missing values rather than filled with zero.
util = pd.read_csv(county_jail_utilization_path, usecols=[
    "detention_facility_code", "date", "daily_pop", "midnight_pop"
])
selected_codes = county_jail_codes + [PAX_FACILITY_GROUPS["North Lake Correctional Facility"][0]]
util = util.loc[util.detention_facility_code.isin(selected_codes)].copy()
util["date"] = pd.to_datetime(util["date"]).dt.date
facility_daily_population_export = (
    util.pivot_table(index="date", columns="detention_facility_code", values="daily_pop", aggfunc="first")
    .reindex(columns=selected_codes).reset_index()
)
facility_daily_population_export.columns.name = None
facility_daily_population_export["counting_grain"] = "one row per date; daily_pop by facility code"
facility_daily_population_export["source_measure"] = "County Jails michigan.csv daily_pop; missing facility-date is NA"
facility_daily_population_export = _organize_export(facility_daily_population_export, ["date", *selected_codes])
_record_export_audit(
    "facility_daily_population", len(facility_daily_population_export),
    source_rows=len(util), duplicate_exclusions=capacity_duplicate_facility_days,
    note="One row per date; duplicate facility-days are audited and never silently retained.",
)
_write_export(facility_daily_population_export, "facility_daily_population")

# Detainers are a separate source and are filtered by the Oakland County Jail
# facility code. Keep every nonduplicate detainer record and all source fields.
detainer_source_audit = query("""
    SELECT
        count(*) AS source_rows,
        sum(CASE WHEN COALESCE(duplicate_drop_row, FALSE) THEN 1 ELSE 0 END) AS duplicate_rows
    FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
""", con=con).iloc[0]
oakland_detainers_export = query("""
    SELECT *
    FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
      AND NOT COALESCE(duplicate_drop_row, FALSE)
""", con=con)
oakland_detainers_export["counting_grain"] = "one row per deduplicated Oakland County Jail detainer record"

# Keep spreadsheet real estate focused on analytical fields. Source provenance and
# duplicate diagnostics remain available, but are grouped at the right side.
_detainer_left_columns = [
    "detainer_prepare_date", "detainer_type",
    "detainer_type_original", "detainer_prep_threat_level",
    "detainer_prepared_criminality", "detainer_lift_reason",
    "processing_disposition", "detention_facility",
    "detention_facility_code", "facility_city", "facility_state",
    "facility_aor", "entry_date", "entry_status",
    "unique_identifier", "gender", "birth_year", "birth_country",
    "citizenship_country", "apprehension_date", "apprehension_method",
    "apprehension_method_simple", "case_category", "case_status",
    "arrest_time_case_category", "arrest_time_case_category_code",
    "most_serious_conviction_charge", "msc_charge_code", "msc_charge_date",
    "msc_conviction_date", "msc_sentence_days", "msc_sentence_months",
    "msc_sentence_years", "conviction", "felon", "final_order_date",
    "final_order_yes_no", "order_show_cause_served_yes_no",
    "deportation_ordered_yes_no", "tod_final_program", "departed_date",
    "departure_country", "port_of_departure", "resume_custody_yes_no",
    "statements_made_yes_no",
]
_detainer_right_columns = [
    "duplicate_drop_row", "duplicate_likely", "duplicate_episode_identifier",
    "duplicate_episode_first", "biometric_match_yes_no", "file_original",
    "sheet_original", "row_original", "counting_grain",
]
_detainer_columns = [c for c in _detainer_left_columns + _detainer_right_columns if c in oakland_detainers_export.columns]
_detainer_columns += [c for c in oakland_detainers_export.columns if c not in _detainer_columns]
oakland_detainers_export = oakland_detainers_export[_detainer_columns]
_record_export_audit(
    "oakland_detainers", len(oakland_detainers_export),
    source_rows=int(detainer_source_audit["source_rows"]),
    duplicate_exclusions=int(detainer_source_audit["duplicate_rows"]),
    note="Oakland County Jail detainers with duplicate_drop_row rows excluded before export.",
)
_write_export(oakland_detainers_export, "oakland_detainers")

export_source_audit = pd.DataFrame(export_source_audit)
print("Export inclusion audit (include_in_analysis is omitted because all retained rows passed the invariant):")
display(export_source_audit)

print("Preview: Oakland journeys")
display(oakland_arrest_journeys_export.head(5))
print("Preview: four-county admissions")
display(four_county_jail_admissions_export.head(5))
print("Preview: daily population")
display(facility_daily_population_export.head(5))
print("Preview: Oakland detainers")
display(oakland_detainers_export.head(5))

# %%
from pathlib import Path
import shutil
import subprocess

exports_markdown = Path(CODE_DIR) / "EXPORTS.md"
exports_docx = Path(EXPORT_DIR) / "EXPORTS.docx"
assert shutil.which("pandoc"), "Pandoc is required for this conversion"
subprocess.run(["pandoc", str(exports_markdown), "-o", str(exports_docx)], check=True)
print(f"Wrote {exports_docx}")

# %% [markdown] tags=["report_internal"]
# # Internal: Report final output

# %% tags=["report_internal"]
# Write the report, its Word copy and the companion guide. A full run (papermill) must be complete,
# so this stays strict. To preview a partly run notebook in JupyterLab, run this cell as
# session.write(report, ANALYSIS_DIR, allow_partial=True, guide_stem='Pax_Data_and_Methods_Guide')
# (the preview says what is still missing).
session.write(report, ANALYSIS_DIR, guide_stem='Pax_Data_and_Methods_Guide')
print(f'Wrote {REPORT_PATH}')
