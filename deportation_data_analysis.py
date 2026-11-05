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
# # ICE Deportation & Detention Data Analysis
#
# Analysis of administrative immigration enforcement, detainer requests, and detention operations using the [Deportation Data Project](https://deportationdata.org) core datasets.
#
# ### Reference & Documentation
# - **Codebook**: [https://deportationdata.org/docs/ice/codebook.html](https://deportationdata.org/docs/ice/codebook.html)
# - **Preprint**: [Graeme Blair, David Hausman, Phil Neff (2025/2026)](https://deportationdata.org/docs/ice/ice-data-preprint.pdf)
# - **Core Datasets (Parquet)**:
#   1. `arrests-latest.parquet` (~896k records) — All ICE administrative arrests.
#   2. `detainers-latest.parquet` (~740k records) — Requests to state/local jails to hold noncitizens.
#   3. `detention-stays-latest.parquet` (~1.26M records) — Continuous periods in detention (consolidated stays).
#   4. `detention-stints-latest.parquet` (~3.20M records) — Individual detention center book-ins and facility transfers.
#   5. `joined-arrests-detention-stays-latest.parquet` (~886k records) — Arrests linked with subsequent detention stays.
#
# ### Key Analysis Sections
# 1. **Dataset Inventory & Verification**: Verification of table sizes, record counts, and date boundaries.
# 2. **ICE Administrative Arrests**: Monthly arrest trajectories, criminality classifications, and apprehension methods.
# 3. **ICE Detainer Requests**: Detainer issuance by threat level and primary receiving correctional facilities.
# 4. **Detention Stays & Transfers**: Length of stay distributions, transfer dynamics (stints per stay), and facility volume.
# 5. **The Arrest-to-Detention Pipeline**: Detention probability following arrest across criminality and enforcement programs.
# 6. **Michigan & Calhoun County Focus**: In-depth examination of Michigan detention facilities, with a deep dive into Calhoun County Jail in Battle Creek.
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
    else Path(NOTEBOOK_DIR) / "deportation_data_analysis.ipynb"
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
    get_oakland_county_summary,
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
    "oakland_arrest_journeys": "oakland_arrest_journeys.tsv",
    "four_county_jail_admissions": "four_county_jail_admissions.tsv",
    "facility_daily_population": "facility_daily_population.tsv",
    "oakland_detainers": "oakland_detainers.tsv",
}
SANKEY_PNG_PATH = os.path.join(EXPORT_DIR, "oakland_arrest_journeys_sankey.png")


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
# ## Statewide Analysis
#
# The following sections provide statewide and multi-county context before the Oakland County analysis.

# %% [markdown]
# ### 2. ICE Administrative Arrests
#
# Analysis of ICE administrative arrests (`arrests-latest.parquet`):
# - Overall monthly volume over time
# - Apprehension methods: **Custodial** (CAP / jails), **At-Large** (community / worksite), and **287(g)**
# - Criminality breakdown: **1 Convicted Criminal**, **2 Pending Criminal Charges**, and **3 Other Immigration Violator**
# - Geographic distribution by state and Area of Responsibility (AOR)
#

# %%
# Monthly arrests by criminality & apprehension method
arrest_trends = get_arrest_trends(freq='month', con=con)
fmt_table(arrest_trends.tail(12), title="Monthly Arrest Trends (Recent 12 Months)")


# %%
# Plot monthly arrests by criminality category and apprehension method
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

# Filter to complete months
plot_df = arrest_trends[arrest_trends['period'] < '2026-08-01'].copy()
periods = pd.to_datetime(plot_df['period'])

# Chart 1: Stacked by Criminality
ax1.stackplot(
    periods,
    plot_df['convicted_criminal'],
    plot_df['pending_charges'],
    plot_df['other_violator'],
    labels=['1 Convicted Criminal', '2 Pending Charges', '3 Non-Criminal Violator'],
    colors=['#2b5c8f', '#e69f00', '#d55e00'],
    alpha=0.85
)
ax1.set_title('Monthly ICE Arrests by Criminality Status', fontsize=12, fontweight='bold')
ax1.set_ylabel('Number of Arrests')
ax1.legend(loc='upper left', frameon=True)
ax1.grid(True, alpha=0.3)

# Chart 2: Stacked by Apprehension Method
ax2.stackplot(
    periods,
    plot_df['custodial'],
    plot_df['at_large'],
    plot_df['program_287g'],
    labels=['Custodial (Jails/CAP)', 'At-Large (Community)', '287(g) Program'],
    colors=['#0072b2', '#009e73', '#cc79a7'],
    alpha=0.85
)
ax2.set_title('Monthly ICE Arrests by Apprehension Method', fontsize=12, fontweight='bold')
ax2.set_ylabel('Number of Arrests')
ax2.legend(loc='upper left', frameon=True)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# %%
# Top 15 States by Apprehension Volume
top_states = get_state_arrest_breakdown(con=con, top_n=15)
fmt_table(top_states, title="Top 15 States by ICE Arrest Volume")


# %% [markdown]
# ### 3. ICE Detainer Requests
#
# A detainer is a request from ICE to a local, county, or state law enforcement agency (jail/prison) to hold a noncitizen for up to 48 hours beyond their scheduled release.
# Here we examine detainer volume, threat levels assigned by ICE, and the primary jurisdictions receiving detainers.
#

# %%
detainer_threats = query("""
    SELECT
        COALESCE(detainer_prep_threat_level, 'Missing / Unspecified') as threat_level,
        COUNT(*) as total_detainers,
        ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM detainers), 2) as pct_of_total
    FROM detainers
    GROUP BY 1
    ORDER BY total_detainers DESC
""", con=con)

fmt_table(detainer_threats, title="Detainer Distribution by Prepared Threat Level")


# %%
# Top facilities receiving ICE detainers
top_detainer_facilities = query("""
    SELECT
        detention_facility as facility_name,
        facility_state as state,
        COUNT(*) as detainer_count,
        ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM detainers), 2) as pct_of_total
    FROM detainers
    WHERE detention_facility IS NOT NULL
    GROUP BY 1, 2
    ORDER BY detainer_count DESC
    LIMIT 15
""", con=con)

fmt_table(top_detainer_facilities, title="Top 15 Facilities Receiving ICE Detainers")


# %% [markdown]
# ### 4. Detention Stays & Facility Transfers
#
# In ICE operations:
# - A **stint** is a single book-in to a specific detention facility.
# - A **stay** is a continuous period of detention for an individual (which may include multiple facility stints due to transfers).
#
# We examine stay durations (`stay_length_days`), transfer rates (`n_stints`), top detention centers, and release dispositions.
#

# %%
# Distribution of stay length in days
stay_length_stats = query("""
    SELECT
        COUNT(*) as total_stays,
        ROUND(AVG(stay_length_days), 1) as mean_days,
        ROUND(MEDIAN(stay_length_days), 1) as median_days,
        ROUND(QUANTILE_CONT(stay_length_days, 0.25), 1) as p25_days,
        ROUND(QUANTILE_CONT(stay_length_days, 0.75), 1) as p75_days,
        ROUND(QUANTILE_CONT(stay_length_days, 0.90), 1) as p90_days,
        ROUND(MAX(stay_length_days), 1) as max_days
    FROM detention_stays
    WHERE stay_length_days >= 0
""", con=con)

fmt_table(stay_length_stats, title="Detention Stay Length Summary (Days)")


# %%
# Transfer frequency: Number of stints per stay
stint_dist = query("""
    SELECT
        CASE
            WHEN n_stints = 1 THEN '1 stint (No transfer)'
            WHEN n_stints = 2 THEN '2 stints (1 transfer)'
            WHEN n_stints = 3 THEN '3 stints (2 transfers)'
            WHEN n_stints >= 4 THEN '4+ stints (3+ transfers)'
        END as transfer_category,
        COUNT(*) as stay_count,
        ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM detention_stays), 2) as pct_of_stays
    FROM detention_stays
    GROUP BY 1
    ORDER BY MIN(n_stints)
""", con=con)

fmt_table(stint_dist, title="Facility Transfer Distribution per Stay")


# %%
# Top 15 Detention Facilities Nationally
top_facilities_natl = get_facility_stats(limit=15, con=con)
fmt_table(top_facilities_natl, title="Top 15 Detention Facilities Nationally (by Stays)")


# %% [markdown]
# ### 5. The Arrest-to-Detention Pipeline
#
# Using `joined-arrests-detention-stays-latest.parquet`, we analyze what share of arrests lead to an actual detention book-in (`has_detention_stay`), and how detention rates vary by criminality and apprehension type.
#

# %%
pipeline_by_criminality = query("""
    SELECT
        COALESCE(apprehension_criminality, 'Unknown') as criminality,
        COUNT(*) as total_arrests,
        COUNT(CASE WHEN has_detention_stay = true THEN 1 END) as detained_count,
        ROUND(COUNT(CASE WHEN has_detention_stay = true THEN 1 END) * 100.0 / COUNT(*), 1) as pct_detained
    FROM joined_arrests_stays
    GROUP BY 1
    ORDER BY total_arrests DESC
""", con=con)

fmt_table(pipeline_by_criminality, title="Detention Rate by Criminality Classification")


# %%
pipeline_by_method = query("""
    SELECT
        COALESCE(apprehension_method_simple, 'Other') as apprehension_method,
        COUNT(*) as total_arrests,
        COUNT(CASE WHEN has_detention_stay = true THEN 1 END) as detained_count,
        ROUND(COUNT(CASE WHEN has_detention_stay = true THEN 1 END) * 100.0 / COUNT(*), 1) as pct_detained
    FROM joined_arrests_stays
    GROUP BY 1
    ORDER BY total_arrests DESC
""", con=con)

fmt_table(pipeline_by_method, title="Detention Rate by Apprehension Method")


# %% [markdown]
# ### 6. Michigan & Calhoun County Jail Focus
#
# Focus on Michigan facilities, with special attention to the **Calhoun County Jail** in Battle Creek, Michigan (a key county jail facility contracting with ICE).
#

# %%
# Michigan Facilities Overview
mi_facilities = get_facility_stats(state='MI', limit=10, con=con)
fmt_table(mi_facilities, title="ICE Detention Facilities in Michigan")


# %%
# Calhoun County Jail Deep Dive
calhoun_data = get_calhoun_summary(con=con)

print("=== Calhoun County Jail Metrics ===")
for k, v in calhoun_data['overview'].items():
    print(f"  • {k.replace('_', ' ').title()}: {v}")

print("\n--- Top Nationalities Detained at Calhoun County Jail ---")
display(calhoun_data['top_citizenship'])

print("\n--- Criminality Status at Calhoun County Jail ---")
display(calhoun_data['criminality'])


# %%
# Monthly Stays at Calhoun County Jail
calhoun_monthly = query("""
    SELECT
        date_trunc('month', stay_book_in_date_time)::DATE as month,
        COUNT(*) as stays
    FROM detention_stays
    WHERE detention_facility_longest ILIKE '%CALHOUN%'
      AND stay_book_in_date_time >= '2023-01-01'
    GROUP BY 1
    ORDER BY 1 ASC
""", con=con)

fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(pd.to_datetime(calhoun_monthly['month']), calhoun_monthly['stays'], marker='o', color='#d55e00', lw=2)
ax.set_title('Monthly Detention Stays at Calhoun County Jail (Battle Creek, MI)', fontsize=13, fontweight='bold')
ax.set_ylabel('New Stays')
ax.set_xlabel('Month')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# %% [markdown]
# ## 7. Oakland County
#
# The opening cells select Michigan arrest records by `apprehension_city_common_case` using the Missouri Census Data Center crosswalk and the project alias table. County candidates are counted **before** selecting Oakland (`county_fips = '26125'`). Cities matching multiple counties are excluded and shown in full below.
#
# - **Arrest cohort:** `oakland_arrests` is a pandas DataFrame of accepted source arrests, excluding ambiguous county assignments and source-flagged duplicate rows. No landmark fallback is applied; a shared label such as `ERO STREET ARREST` cannot expand the cohort.
# - **Transfer pipeline:** the exact source arrests in this DataFrame are followed through linked stays and stints. Downstream detention facilities may be outside Oakland County.
# - **Detainers:** requests are a separate dataset, selected using Oakland facility identifiers and names in the Detainers subsection. They do not use the arrest cohort.
#
# Township aliases retain `match_type = 'township_or_unincorporated'`. They support county assignment but are not incorporated Census places. These are name-based assignments using 2020 reference geography, not exact arrest-address geocoding. Missing or unmatched cities are outside this cohort.

# %%
from deportation.geography import get_place_county_lookup, get_county_arrests

# Shared arrest-date controls apply to the cohort, exclusions table, and journeys.
oakland_start_date = None  # Example: "2025-01-01"
oakland_end_date = None

# Keep all county candidates in the lookup so border cities remain ambiguous.
# The reference views were loaded in Dataset Inventory & Verification.
mi_place_lookup = get_place_county_lookup(state_abbreviation="MI", con=con)
oakland_candidates = get_county_arrests(
    county_fips="26125", place_lookup=mi_place_lookup, state_name="MICHIGAN",
    start_date=oakland_start_date, end_date=oakland_end_date, con=con,
)

# From here onward the small arrest cohort is managed in pandas.
oakland_ambiguous_arrests = oakland_candidates.loc[
    oakland_candidates.county_status.eq("county_ambiguous")
].copy()
oakland_duplicate_arrests = oakland_candidates.loc[
    oakland_candidates.county_status.eq("eligible")
    & oakland_candidates.duplicate_drop_row.fillna(False)
].copy()
oakland_arrests = oakland_candidates.loc[
    oakland_candidates.county_status.eq("eligible")
    & ~oakland_candidates.duplicate_drop_row.fillna(False)
].copy()

assert len(oakland_candidates) == (
    len(oakland_arrests) + len(oakland_ambiguous_arrests) + len(oakland_duplicate_arrests)
)
print(f"Candidate arrest records: {len(oakland_candidates):,}")
print(f"Excluded for ambiguous county: {len(oakland_ambiguous_arrests):,}")
print(f"Excluded source-flagged duplicates among unambiguous arrests: {len(oakland_duplicate_arrests):,}")
print(f"Accepted Oakland arrest records (oakland_arrests): {len(oakland_arrests):,}")

# %% [markdown]
# ### Arrests excluded because the county is ambiguous
#
# The table shows **every source arrest record** in the selected date range whose city matches Oakland and at least one other county. These records are retained in `oakland_ambiguous_arrests` for inspection and excluded from `oakland_arrests` and its journey/Sankey analysis.
#
# Fenton and Northville are current examples; the list is derived from the full crosswalk rather than hard-coded. The recorded landmarks are shown as context and do not override the ambiguity. Census population shares cannot locate an individual arrest. Rows count arrest records, not distinct people; the DataFrame retains all original fields, including person identifiers, duplicate flags, and source coordinates.

# %%
print(f"Excluded ambiguous-county arrest records: {len(oakland_ambiguous_arrests):,}")
if oakland_ambiguous_arrests.empty:
    print("No ambiguous-county arrest records in the selected date range.")
else:
    ambiguous_table = oakland_ambiguous_arrests[[
        "apprehension_date", "apprehension_city_original", "event_landmark",
        "candidate_counties", "exclusion_reason",
    ]].rename(columns={
        "apprehension_date": "Arrest date",
        "apprehension_city_original": "Recorded city",
        "event_landmark": "Recorded landmark",
        "candidate_counties": "Candidate counties",
        "exclusion_reason": "Reason excluded",
    }).reset_index(drop=True)
    # Show every row and the full reason; do not truncate this exclusion table.
    with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
        display(ambiguous_table)

# %% [markdown]
# ### Oakland County arrest-linked journeys
#
# The cells below use the exact source rows in `oakland_arrests`, then fetch their linked detention stays and stints. DuckDB reads the large Parquet files; the selected journeys are returned as a pandas DataFrame. A **journey** is one source arrest and its linked detention stay; one person may have multiple journeys.
#
# `oakland_journeys` retains every recorded stint, source ID, facility code, and timestamp.
#
# Links come from the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays): arrests are matched within a window around stay entry. Apprehension is displayed as stage 0, but booking can precede the recorded arrest. Stints are ordered by entry time; ties or missing times are flagged, with deterministic ordering for inspection. The chart excludes those uncertain sequences by default. Source duplicate flags are applied; repeated visits to the same facility are retained.
#
# **Scope:** only stays linked to the accepted, unambiguous Oakland arrest cohort above. County-ambiguous records remain excluded even if they share a landmark with an accepted arrest.
#
# A **stay** is a continuous detention episode. It may contain one or more facility-level **stints**. A **journey** is the analysis record anchored to one arrest: it starts with the apprehension and follows that arrest into its linked stay and stints. A journey can end at apprehension when no stay is linked, and a person can have multiple journeys. Some stays may exist without a successfully matched arrest.
#
# Journey IDs require the person identifier and source-row coordinates. The analysis reports and excludes source arrest rows missing those fields rather than fabricating an identifier; the underlying source records remain available in the joined data.
#

# %%
import re

from deportation import (
    get_arrest_journeys,
    summarize_journey_flows,
    summarize_journey_routes,
)

# Fetch journeys for the already-filtered DataFrame using exact source IDs.
# This cannot admit another arrest just because it shares an event landmark.
oakland_journeys = get_arrest_journeys(
    arrest_cohort=oakland_arrests, con=con, drop_invalid_source_rows=True,
)
oakland_invalid_source_rows = oakland_journeys.attrs["excluded_invalid_source_rows"]
print(f"Accepted source arrests excluded from journeys for missing person/source identifiers: {oakland_invalid_source_rows:,}")

# Carry the accepted cohort's normalized city key into every apprehension stop.
# The journey helper keeps the source city for auditability; this key is used for
# grouping so capitalization and project aliases do not create separate nodes.
source_key_columns = ["unique_identifier", "file_original", "sheet_original", "row_original"]
city_key_by_source = oakland_arrests.set_index(source_key_columns)["city_key"].to_dict()
journey_source_keys = list(zip(
    oakland_journeys.person_id,
    oakland_journeys.file_original_arrest,
    oakland_journeys.sheet_original_arrest,
    oakland_journeys.row_original_arrest,
))
oakland_journeys["city_key"] = [city_key_by_source.get(key) for key in journey_source_keys]

# Canonicalize explicit project aliases (for example, Pontaic -> Pontiac).
mi_place_aliases = query("SELECT * FROM mi_place_aliases", con=con)
def _place_key(value):
    if pd.isna(value):
        return None
    value = str(value).upper().strip()
    value = re.sub(r"[^A-Z0-9]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return re.sub(r"\s+(CITY|VILLAGE|TOWN|CDP)$", "", value).strip()

alias_to_canonical_key = dict(zip(
    mi_place_aliases.raw_name.map(_place_key),
    mi_place_aliases.canonical_name.map(_place_key),
))
oakland_journeys.loc[oakland_journeys.event_type.eq("apprehension"), "city_key"] = (
    oakland_journeys.loc[oakland_journeys.event_type.eq("apprehension"), "city_key"]
    .map(lambda value: alias_to_canonical_key.get(value, value))
)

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
# Preview the first three full journeys; IDs and source coordinates remain in the dataset.
preview_ids = arrest_stops.journey_id.head(3)
display(oakland_journeys.loc[oakland_journeys.journey_id.isin(preview_ids), [
    "person_id", "journey_id", "stay_id", "stop_order", "event_type", "location",
    "facility_code", "entered_at", "left_at",
]])


# %% [markdown]
# ### Journey flows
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
from collections import defaultdict
from textwrap import fill
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle

if oakland_flows.empty:
    print("No journeys match the selected locations and dates.")
else:
    node_info, incoming, outgoing = {}, defaultdict(int), defaultdict(int)
    for edge in oakland_flows.itertuples(index=False):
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
    # A common count scale across all columns preserves comparable ribbon widths.
    total = chart_journeys.journey_id.nunique()
    # Reserve physical space for wrapped labels, including one-record endpoints.
    # The count-to-inch scale remains identical for every ribbon and node.
    counts_per_inch = total / 6
    gap = counts_per_inch * 0.18
    labels = {node: fill(node_info[node][0], 26) + f"\n{weights[node]:,} journeys"
              for node in node_info}
    slots = {node: max(weights[node], len(labels[node].splitlines()) * 0.19 * counts_per_inch)
             for node in node_info}
    height = max(sum(slots[node] for node in nodes) + gap * (len(nodes) - 1)
                 for nodes in stage_nodes.values())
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
    node_width = 0.025
    for edge in oakland_flows.itertuples(index=False):
        src, dst = (edge.source_stage, edge.source_key), (edge.target_stage, edge.target_key)
        sx, sy = positions[src]; tx, ty = positions[dst]
        sy += source_used[src]; ty += target_used[dst]
        source_used[src] += edge.journeys; target_used[dst] += edge.journeys
        sx += node_width
        mid = (sx + tx) / 2
        w = edge.journeys
        vertices = [(sx, sy), (mid, sy), (mid, ty), (tx, ty),
                    (tx, ty+w), (mid, ty+w), (mid, sy+w), (sx, sy+w), (sx, sy)]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                 MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=colors[node_info[dst][1]],
                               alpha=0.22, edgecolor="none"))
    for node, (x, y) in positions.items():
        label, kind = node_info[node]
        ax.add_patch(Rectangle((x, y), node_width, weights[node], color=colors[kind]))
        ax.text(x + node_width + 0.015, y + weights[node] / 2,
                labels[node], fontsize=10,
                va="center", ha="left", color="#253443",
                bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.5))
    for stage in stages:
        title = "Apprehension" if stage == 0 else (
            "Remaining records / outcome" if stage > max_detention_stops
            else f"Detention stint {stage} / outcome")
        ax.text(stage, height + gap * 1.1, title, fontsize=12, fontweight="bold")
    ax.set_xlim(-0.05, max(stages) + 0.95)
    ax.set_ylim(-gap, height + gap * 2)
    ax.axis("off")
    dates = arrest_stops.apprehension_date.dropna()
    period = f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}" if len(dates) else "Dates unavailable"
    fig.suptitle(f"Oakland County arrest-city-to-detention journeys\n{period} · {total:,} journeys",
                 fontsize=18, x=0.06, ha="left")
    fig.text(0.06, 0.015,
             "Source: local joined arrests/stays and detention-stints Parquet files. Width = journeys.\n"
             "First columns show recorded stints; exits are labeled outcomes. Later stints are retained in the full dataset.\n"
             "The first stage is the recorded apprehension city; downstream stages are detention facilities. Linked booking may precede the arrest timestamp.", fontsize=11)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.89, bottom=0.09)
    os.makedirs(os.path.dirname(SANKEY_PNG_PATH), exist_ok=True)
    fig.savefig(SANKEY_PNG_PATH, dpi=180, bbox_inches="tight")
    print(f"Saved Sankey PNG: {SANKEY_PNG_PATH}")
    plt.show()


# %% [markdown]
# ### Full Sankey-leg location tables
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


# %% [markdown]
# ### Most common recorded routes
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


# %% [markdown]
# ### Detainers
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
import matplotlib.colors as mcolors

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
distinct_colors = plt.cm.tab20.colors[:num_categories]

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


# %% [markdown]
# ### Pax Questions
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
# #### Pax handoff artifact setup
#
# These constants and the ordered narrative map are shared by the five question subsections. Each question replaces its own entry when its cells are rerun; the final report-generation cells assemble the entries in Pax's original order and write all outputs under `exports/analysis-1/`.

# %%
# Initialize Pax handoff artifact paths and the ordered report-section map.
from collections import OrderedDict
from pathlib import Path

PAX_ANALYSIS_DIR = OUTPUT_BASE_DIR / 'analysis-1'
PAX_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
PAX_REPORT_PATH = PAX_ANALYSIS_DIR / 'ANALYSIS-1.md'
PAX_REPORT_DOCX_PATH = PAX_ANALYSIS_DIR / 'ANALYSIS-1.docx'
PAX_REPORT_QUESTION_ORDER = tuple(f'question_{n}' for n in range(1, 6))
pax_report_sections = OrderedDict()
print(f'Pax handoff output directory: {PAX_ANALYSIS_DIR}')

# %% [markdown] tags=["report_internal"]
# #### Shared setup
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
pax_start_date = "2025-01-01"
pax_source_max_dates = [
    con.execute("SELECT MAX(apprehension_date) FROM arrests").fetchone()[0],
    con.execute("SELECT MAX(CAST(book_in_date_time AS DATE)) FROM detention_stints").fetchone()[0],
    con.execute("SELECT MAX(CAST(departed_date AS DATE)) FROM detainers").fetchone()[0],
]
if any(value is None for value in pax_source_max_dates):
    raise RuntimeError(f"Cannot determine a common Pax end date from source maxima: {pax_source_max_dates}")
pax_earliest_source_max = min(pd.Timestamp(value) for value in pax_source_max_dates)
pax_end_date = (
    pax_earliest_source_max.to_period("M").start_time - pd.Timedelta(days=1)
).date().isoformat()
pax_window_label = f"{pd.Timestamp(pax_start_date):%B %Y} through {pd.Timestamp(pax_end_date):%B %Y}"
print(f"Common Pax event window: {pax_window_label}")
print(f"Source maximum dates used: {pax_source_max_dates}")


# %%
pax_county_jail_codes = [
    code
    for group in [
        "Calhoun County Jail", "Monroe County Jail",
        "St. Clair County Jail", "Chippewa County Jail",
    ]
    for code in PAX_FACILITY_GROUPS[group]
]
pax_code_to_group = {
    code: group
    for group in [
        "Calhoun County Jail", "Monroe County Jail",
        "St. Clair County Jail", "Chippewa County Jail",
    ]
    for code in PAX_FACILITY_GROUPS[group]
}

pax_four_jail_paths = get_facility_stay_paths(
    pax_county_jail_codes, start_date=pax_start_date,
    end_date=pax_end_date, con=con
)
pax_four_jail_entries = first_target_stints(pax_four_jail_paths).copy()
pax_four_jail_entries["detention_facility_group"] = pax_four_jail_entries["detention_facility_code"].map(pax_code_to_group)

# For Question 2, select target-jail admissions whose own entry date falls in
# the main period. The complete path may include earlier/later context, but an
# out-of-window target visit must not become a Question 2 admission.
pax_q2_entry_dates = pd.to_datetime(pax_four_jail_paths["book_in_date_time"], errors="coerce").dt.date
pax_q2_in_window = pax_q2_entry_dates.between(
    pd.Timestamp(pax_start_date).date(), pd.Timestamp(pax_end_date).date(), inclusive="both"
)
pax_four_jail_admissions = pax_four_jail_paths.loc[
    pax_four_jail_paths["is_target_facility"].fillna(False) & pax_q2_in_window
].copy()
# The lag analysis continues to use pax_four_jail_entries, which intentionally
# selects the first county-jail group in each complete path and then applies its
# own main-period entry flag.
pax_four_jail_admissions["detention_facility_group"] = pax_four_jail_admissions["detention_facility_code"].map(pax_code_to_group)
pax_four_jail_admissions = (
    pax_four_jail_admissions
    .sort_values(["unique_identifier", "stay_ID", "detention_facility_group", "stint_order"])
    .drop_duplicates(["unique_identifier", "stay_ID", "detention_facility_group"], keep="first")
    .reset_index(drop=True)
)


# %% [markdown]
# #### 1. How many interactions start at Oakland County Jail?
#
# For this notebook, Oakland County Jail starts are defined from ICE arrest records whose exact `event_landmark` is Oakland County Jail. The current detention-stints data does not represent Oakland County Jail as an ICE detention facility, so it is not used to create a second stay-start measure.
#
# The calculation below queries the existing DuckDB view for the exact landmark `OAKLAND COUNTY JAIL, PONTIAC, MI`, excludes source-marked duplicates, and counts records and identified people by month. This jail-specific cohort is separate from the earlier city-based Oakland cohort; missing or conflicting cities do not remove a jail-landmark arrest.
#
# ##### Arrests recorded at the jail

# %%
# Definition 1: an ICE arrest record whose event landmark is Oakland County Jail.
pax_oakland_jail_arrests = get_oakland_jail_arrests(
    start_date=pax_start_date, end_date=pax_end_date, con=con
).copy()
if not pax_oakland_jail_arrests.empty:
    pax_oakland_jail_arrests["month"] = pd.to_datetime(
        pax_oakland_jail_arrests["apprehension_date"]
    ).dt.to_period("M").astype(str)
    pax_oakland_jail_arrests_monthly = (
        pax_oakland_jail_arrests.groupby("month", as_index=False)
        .agg(arrest_records=("unique_identifier", "size"),
             identified_people=("unique_identifier", "nunique"))
    )
else:
    pax_oakland_jail_arrests_monthly = pd.DataFrame(
        columns=["month", "arrest_records", "identified_people"]
    )

print("Oakland County Jail arrest records by month")
display(pax_oakland_jail_arrests_monthly)
print(
    f"Arrest records: {len(pax_oakland_jail_arrests):,}; "
    f"identified people: {pax_oakland_jail_arrests.unique_identifier.nunique():,}"
)


# %% [markdown]
# ##### Question 1 handoff data and narrative
#
# The following cell writes the monthly companion data sheet and records the plain-language answer in the ordered report map. The measure is explicitly arrest-based: the current detention-stints source does not support a comparable Oakland County Jail stint-start measure.

# %% [markdown] tags=["markdown-template:pax-question-1", "report_internal"]
# ## 1. How many interactions begin at Oakland County Jail?
#
# **Finding.** The current extract contains **{pax_q1_records:,} deduplicated ICE arrest records** at the recorded Oakland County Jail landmark, involving **{pax_q1_people:,} identified people**. The monthly breakdown and all-month total are in the data sheet `oakland_jail_starts`.
#
# **Spreadsheet check.** To verify the all-month arrest-record total, sum the monthly `arrest_records` rows while excluding the `ALL MONTHS` total row. The all-month `identified_people` value is a distinct-person count and should not be reconstructed by summing monthly distinct counts.
#
# **Definition and limitation.** This is an arrest-based measure: it counts records whose `event_landmark` is `OAKLAND COUNTY JAIL, PONTIAC, MI`, after excluding source-marked duplicates. The detention-stints source represents ICE detention facilities and does not provide a supported Oakland County Jail stint-start measure. Therefore these counts answer how many ICE arrest records begin at the jail; they should not be interpreted as a count of detention stays or stints beginning there, or as evidence that no such interactions occurred.

# %%
# Write Question 1's companion data sheet and narrative report entry.
pax_q1_monthly = pax_oakland_jail_arrests_monthly.copy()
pax_q1_total = pd.DataFrame([{
    'month': 'ALL MONTHS',
    'arrest_records': len(pax_oakland_jail_arrests),
    'identified_people': pax_oakland_jail_arrests['unique_identifier'].nunique(),
}])
pax_q1_data = pd.concat([pax_q1_monthly, pax_q1_total], ignore_index=True)
pax_q1_data_path = PAX_ANALYSIS_DIR / 'oakland_jail_starts.tsv'
pax_q1_data.to_csv(pax_q1_data_path, sep='\t', index=False)
pax_q1_records = len(pax_oakland_jail_arrests)
pax_q1_people = pax_oakland_jail_arrests['unique_identifier'].nunique()
pax_report_sections['question_1'] = render_markdown_template('pax-question-1', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
display(pax_q1_data)
print(f'Wrote {pax_q1_data_path}')
print(f'Question 1 report entry recorded: {pax_q1_records:,} arrest records; {pax_q1_people:,} identified people.')

# %% [markdown]
# #### 2. Where were people arrested before entering the four county ICE jails?
#
# This analysis starts with every recorded admission to the four provisional county-jail groups during the main period, including stays without a linked arrest and arrests outside Michigan. The primary origin table has one row per person/stay/destination-jail combination. A stay that visits two selected jails contributes one row to each jail; network totals are calculated separately and are not obtained by adding jail columns.
#
# The primary origin is the linked ICE arrest city and state. Separate statuses preserve no linked arrest, ambiguous linkage, missing geography, unmatched city, and multi-county city. A matched place is a name-based county assignment, not address geocoding or a residence measure. The previous detention facility is reported separately as the recorded movement immediately before the selected jail admission.
#
# ##### Build the person/stay/jail origin table

# %%
# Question 2: person/stay/destination-jail origin table.
pax_stay_ids = pax_four_jail_admissions["stay_ID"].dropna().astype(str).unique().tolist()
if pax_stay_ids:
    pax_origin_rows = con.execute("SELECT unique_identifier, stay_ID, apprehension_date, apprehension_city_original, apprehension_city_common_case, apprehension_state_filled_in, event_landmark, file_original_arrest, sheet_original_arrest, row_original_arrest FROM joined_arrests_stays WHERE stay_ID IN (SELECT unnest(?::VARCHAR[])) AND NOT COALESCE(duplicate_drop_row,FALSE) ORDER BY unique_identifier, stay_ID, apprehension_date, file_original_arrest, sheet_original_arrest, row_original_arrest", [pax_stay_ids]).df()
else:
    pax_origin_rows = pd.DataFrame(columns=["unique_identifier","stay_ID","apprehension_date","apprehension_city_original","apprehension_city_common_case","apprehension_state_filled_in","event_landmark","file_original_arrest","sheet_original_arrest","row_original_arrest"])
pax_origin_rows["link_count"] = pax_origin_rows.groupby(["unique_identifier","stay_ID"])["row_original_arrest"].transform("size")
pax_origin_rows["multiple_linked_arrests"] = pax_origin_rows["link_count"].gt(1)
pax_origin_first = pax_origin_rows.drop_duplicates(["unique_identifier","stay_ID"], keep="first")
pax_four_jail_origins = pax_four_jail_admissions.merge(pax_origin_first, on=["unique_identifier","stay_ID"], how="left", suffixes=("","_arrest"))
pax_four_jail_origins["link_status"] = np.select([pax_four_jail_origins.link_count.isna(), pax_four_jail_origins.link_count.gt(1)], ["no_linked_arrest","ambiguous_linkage"], default="linked_arrest")
from deportation.origins import (
    STATE_ABBREVIATIONS, audit_landmark, build_origin_lookup,
    geocode_origin, normalize_census_place_key, normalize_place_key,
    origin_category,
)

assert normalize_place_key("Traverse City") == normalize_census_place_key("Traverse City city, MI")
assert normalize_place_key("Bay City") == normalize_census_place_key("Bay City city, MI")
state_abbr = STATE_ABBREVIATIONS
m = con.execute("SELECT \"State abbreviation\" AS st, \"Place name\" AS place, \"County name\" AS county, \"County FIPS code\" AS fips FROM mcdc_place_counties WHERE \"Place name\" <> '[not in a place]'").df()
a = con.execute('SELECT raw_name, state_abbreviation, canonical_name, county_fips, match_type FROM mi_place_aliases').df()
lookup, county_names = build_origin_lookup(m, a)
assert {x[0] for x in lookup[("MI", "TRAVERSE CITY")]} == {"26055", "26089"}
assert lookup[("MI", "SAULT SAINTE MARIE")] == lookup[("MI", "SAULT STE MARIE")]
assert {x[0] for x in lookup[("MI", "WATERFORD")]} == {"26125"}

pax_four_jail_origins = pd.concat([pax_four_jail_origins,pax_four_jail_origins.apply(lambda row: pd.Series(geocode_origin(row, lookup)),axis=1)],axis=1)
dest={"Calhoun County Jail":"26025","Monroe County Jail":"26115","St. Clair County Jail":"26147","Chippewa County Jail":"26033"}
pax_four_jail_origins["destination_county_fips"] = pax_four_jail_origins.detention_facility_group.map(dest)
pax_four_jail_origins["origin_category"] = pax_four_jail_origins.apply(lambda row: origin_category(row, row.destination_county_fips), axis=1)
paths=pax_four_jail_paths.set_index(["unique_identifier","stay_ID","stint_order"])
def prev(r):
    try: n=int(r.stint_order)
    except (TypeError,ValueError): return "Unknown prior path"
    if n<=1: return "No earlier recorded stint"
    try:
        x=paths.loc[(r.unique_identifier,r.stay_ID,n-1)]; return str(x.detention_facility) if pd.notna(x.detention_facility) else "Unknown facility"
    except KeyError: return "Unknown prior path"
pax_four_jail_origins["previous_facility"] = pax_four_jail_origins.apply(prev,axis=1)
print(f"Person/stay/destination-jail rows: {len(pax_four_jail_origins):,}")
display(pax_four_jail_origins.link_status.value_counts(dropna=False).rename_axis("link_status").to_frame("admissions"))
display(pax_four_jail_origins.geography_status.value_counts(dropna=False).rename_axis("geography_status").to_frame("admissions"))


# %% [markdown]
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
pax_four_jail_origins = pd.concat([
    pax_four_jail_origins,
    pax_four_jail_origins.apply(lambda row: pd.Series(audit_landmark(row, q2_reviewed_landmark_counties, county_names)), axis=1),
], axis=1)
pax_q2_landmark_audit = pax_four_jail_origins.loc[
    pax_four_jail_origins.city_landmark_audit_status.isin([
        "city_landmark_conflict", "city_county_unresolved", "compatible_but_city_ambiguous"
    ]),
    ["detention_facility_group", "apprehension_date", "origin_city", "origin_state",
     "origin_county", "event_landmark", "reviewed_landmark_county",
     "city_landmark_audit_status", "origin_category", "unique_identifier", "stay_ID"],
].sort_values(["city_landmark_audit_status", "detention_facility_group", "apprehension_date"])
display(pax_four_jail_origins.city_landmark_audit_status.value_counts().rename_axis(
    "city_landmark_audit_status").to_frame("admissions"))
with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
    display(pax_q2_landmark_audit)


# %% [markdown]
# ##### Origin summaries and figures
#
# The tables use admission rows as their denominator. The county table includes uniquely matched counties; unresolved geography remains explicit in the state and destination-category summaries. The previous-facility table counts the recorded stint immediately before each selected admission, when one exists.

# %%
pax_q2_origin_counties=(pax_four_jail_origins.query("geography_status == 'matched_county'").groupby(["origin_county","detention_facility_group"],as_index=False).agg(admissions=("stay_ID","size"),people=("unique_identifier","nunique")))
pax_q2_state_summary=pax_four_jail_origins.groupby(["origin_state","origin_category"],dropna=False,as_index=False).agg(admissions=("stay_ID","size"),people=("unique_identifier","nunique")).sort_values("admissions",ascending=False)
pax_q2_jail_categories=pax_four_jail_origins.groupby(["detention_facility_group","origin_category"],as_index=False).agg(admissions=("stay_ID","size"),people=("unique_identifier","nunique"))
pax_q2_previous_facilities=pax_four_jail_origins.groupby(["previous_facility","detention_facility_group"],as_index=False).agg(admissions=("stay_ID","size"),people=("unique_identifier","nunique")).sort_values("admissions",ascending=False)
pax_q2_top_origin_counties=(pax_q2_origin_counties.sort_values(["detention_facility_group","admissions"],ascending=[True,False]).groupby("detention_facility_group",as_index=False,group_keys=False).head(3))
display(pax_q2_top_origin_counties); display(pax_q2_state_summary); display(pax_q2_jail_categories); display(pax_q2_previous_facilities.head(30))
# Compact visual: all admissions remain in the denominator, and unresolved
# geography stays visible rather than disappearing from the chart.
category_order=["out_of_state","other_michigan_county","same_county_as_destination","unresolved"]
category_labels={"out_of_state":"Out of state","other_michigan_county":"Other Michigan county","same_county_as_destination":"Same county","unresolved":"Unresolved"}
category_colors={"out_of_state":"#315A7D","other_michigan_county":"#428C99","same_county_as_destination":"#D89B4A","unresolved":"#C8C9C7"}
plot=(pax_q2_jail_categories.pivot(index="detention_facility_group",columns="origin_category",values="admissions").reindex(columns=category_order,fill_value=0).fillna(0))
totals=plot.sum(axis=1)
shares=plot.div(totals,axis=0)
fig,ax=plt.subplots(figsize=(11,4.8))
left=np.zeros(len(shares)); y=np.arange(len(shares))
for category in category_order:
    values=shares[category].to_numpy()
    bars=ax.barh(y, values, left=left, color=category_colors[category], label=category_labels[category], edgecolor="white", linewidth=0.6)
    for i,(share,count) in enumerate(zip(values,plot[category].to_numpy())):
        if count <= 0: continue
        if share >= 0.08:
            ax.text(left[i]+share/2, i, f"{int(count):,}", ha="center", va="center", fontsize=9, color="white" if category != "same_county_as_destination" else "#253443")
        elif category == "same_county_as_destination":
            ax.text(left[i]+share+0.01, i, f"{int(count):,}", ha="left", va="center", fontsize=8, color="#253443")
    left += values
ax.set_yticks(y)
ax.set_yticklabels([f"{name} (n={int(totals.loc[name]):,})" for name in shares.index])
ax.set_xlim(0,1); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
ax.set_xlabel("Share of person/stay/destination-jail admissions")
ax.set_title("Recorded arrest origins by destination county jail")
ax.legend(title="Origin category",bbox_to_anchor=(1.02,1),loc="upper left")
ax.invert_yaxis(); plt.tight_layout()
q2_category_path=PAX_ANALYSIS_DIR/"origin_categories_by_jail.png"; fig.savefig(q2_category_path,dpi=180,bbox_inches="tight"); plt.show()


# %% [markdown]
# ##### Question 2 handoff data and narrative
#
# The derived data sheet records the person/stay/destination-jail rows used for the classifications and previous-facility table. It is included because the crosswalk, alias, linkage, and sequence transformations should not be reconstructed manually from the four primary data sheets.

# %% [markdown] tags=["markdown-template:pax-question-2", "report_internal"]
# ## 2. Where were people arrested before entering the four county ICE jails?
#
# **Finding.** In the **{pax_window_label}** event window, the analysis identifies **{n:,} person/stay/destination-jail admissions** involving **{people:,} identified people**. A county was assigned to **{matched:,} admissions** through a state-and-place match. **{unresolved:,} admissions** remain unresolved because the arrest was not linked, geography was missing, the city was not in the crosswalk, or the city matched multiple counties. The data sheet `four_jail_arrest_origins` contains every row and status.
#
# **What the origins mean.** The origin is the recorded ICE arrest city and state, not residence or an address-level measure. A known non-Michigan state is classified as `out_of_state` even when the county lookup fails; `origin_county` remains unresolved in those rows. The compact chart keeps all admissions in the denominator and makes unresolved geography visible. A stay entering two selected jails appears once for each destination jail, so jail columns cannot be added for a network total.
#
# ![Recorded arrest origin category by destination county jail](origin_categories_by_jail.png)
#
# **City and landmark checks.** **{q2_same_county:,} admissions** have a recorded arrest city assigned to the destination jail’s county. This is not an estimate of all local admissions: many admissions lack linked arrest geography. The data sheet flags **{q2_conflicts:,} city–landmark conflicts** against the reviewed jail landmarks. These flags identify disagreement between source fields; they do not change the city-based classification. Landmarks outside the reviewed list have not been assessed.
#
# **Leading assigned origin counties.** These are the three most frequent successfully assigned counties for each destination jail; they exclude rows without an assigned county, but can include assigned counties outside Michigan.
#
# {q2_top_table}
#
# **Previous facility.** The data sheet records the immediately preceding facility in the complete source path. “No earlier recorded stint” means no earlier facility was present in the source path; it does not prove that no earlier detention occurred.
#
# **Spreadsheet check.** To verify admission totals, sum the `admissions` rows in the displayed summaries, excluding any total row if one is added. The `people` columns are distinct-person counts and should be checked separately rather than added across jails.
#
# **Limitations.** The four-jail mapping is provisional. Multiple linked arrests are retained as `ambiguous_linkage`; unmatched and multi-county places are not assigned arbitrarily. These classifications describe recorded events and do not establish residence, county authorization, or causation.

# %%
q2cols=["unique_identifier","stay_ID","stint_ID","detention_facility_group","detention_facility_code","stint_order","book_in_date_time","origin_city","origin_state","origin_state_abbreviation","origin_county","origin_county_fips","link_status","geography_status","origin_category","previous_facility","apprehension_date","event_landmark","multiple_linked_arrests","reviewed_landmark_county","reviewed_landmark_county_fips","city_landmark_audit_status","city_landmark_conflict"]
q2_export=pax_four_jail_origins.copy()
for col in q2cols:
    if col not in q2_export: q2_export[col]=pd.NA
q2_export=q2_export[q2cols].sort_values(["detention_facility_group","stay_ID","stint_order"]); q2_data_path=PAX_ANALYSIS_DIR/"four_jail_arrest_origins.tsv"; q2_export.to_csv(q2_data_path,sep="\t",index=False)
n=len(q2_export); people=q2_export.unique_identifier.nunique(); matched=int(q2_export.geography_status.eq("matched_county").sum()); unresolved=int(q2_export.origin_category.eq("unresolved").sum())
q2_conflicts = int(q2_export.city_landmark_conflict.sum())
q2_same_county = int(q2_export.origin_category.eq("same_county_as_destination").sum())
q2_top_lines=["| Destination jail | Three leading assigned origin counties |", "| --- | --- |"]
for jail, group in pax_q2_top_origin_counties.groupby("detention_facility_group", sort=False):
    q2_top_lines.append(f"| {jail} | " + "; ".join(f"{row.origin_county} ({int(row.admissions):,})" for row in group.itertuples()) + " |")
q2_top_table="\n".join(q2_top_lines)
pax_report_sections['question_2'] = render_markdown_template('pax-question-2', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
display(q2_export.head(20)); print(f"Wrote {q2_data_path}")


# %% [markdown]
# #### 3. How many people are deported through Willow Run Airport?
#
# See the detailed search notes in [Willow Run investigation](WILLOW_RUN_INVESTIGATION.md). The source assessment below tests the available event files and records the exact airport and port labels found in the detainer data.
#
# A removal or flight source with a verified Willow Run identifier is required to answer this question. The available files contain no such source. The detainer table has `port_of_departure`, but detainer rows represent requests and outcomes, not deportation events.
#
# ##### Source assessment and airport-label check

# %%
# Question 3: assess whether the available sources can identify Willow Run deportations.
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
        willow_matches = int(con.execute(f"""
            SELECT COUNT(*)
            FROM {view_name}
            WHERE regexp_matches(upper(COALESCE(CAST(port_of_departure AS VARCHAR), '')), 'WILLOW|YIP|KYIP|3882|WAYNE|ROMULUS')
        """).fetchone()[0])
    q3_source_rows.append({
        'source': dataset_label,
        'event_type': event_type,
        'airport_or_port_fields': ', '.join(port_fields) if port_fields else 'none found',
        'willow_run_value_matches': willow_matches,
        'supports_people_deported_count': False,
        'assessment': 'No removals or flight source with a verified Willow Run identifier',
    })
pax_q3_source_assessment = pd.DataFrame(q3_source_rows)

# The detainer table is the only local source with port_of_departure. Summarize
# its relevant labels for the available complete-month window, while retaining
# the distinction between detainer records and removals.
q3_detainer_max_date = pd.to_datetime(
    con.execute("SELECT MAX(CAST(departed_date AS DATE)) FROM detainers").fetchone()[0]
)
q3_detainer_latest_complete_month = q3_detainer_max_date.to_period('M').start_time - pd.Timedelta(days=1)
q3_detainer_start = pd.Timestamp(pax_start_date)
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
display(pax_q3_source_assessment)
display(q3_label_summary)
print(f'Complete detainer departure window: {q3_detainer_start:%Y-%m-%d} through {q3_detainer_latest_complete_month:%Y-%m-%d}')
print('Willow Run value matches in local sources:', int(pax_q3_source_assessment['willow_run_value_matches'].sum()))


# %% [markdown]
# ##### Question 3 handoff data and narrative
#
# The source assessment data sheet records which local event files contain port or airport fields and whether a Willow Run value was found. It preserves the source gap instead of creating an unsupported zero-valued deportation count.

# %% [markdown] tags=["markdown-template:pax-question-3", "report_internal"]
# ## 3. How many people are deported through Willow Run Airport?
#
# **Finding.** The available sources cannot produce a defensible count of people deported through Willow Run Airport. The source assessment found no removals or flight dataset and no local value matching Willow Run, `YIP`, `KYIP`, or port code `3882`. The data sheet `willow_run_source_assessment` records this field and source check. Detailed source-search notes are in `WILLOW_RUN_INVESTIGATION.md`.
#
# **What was found.** The detainer data is the only local source with `port_of_departure`. In the complete departure-date window from {q3_detainer_start:%B %Y} through {q3_detainer_latest_complete_month:%B %Y}, it contains {q3_detroit_records:,} Detroit-labeled records involving {q3_detroit_people:,} identified people after combining the Detroit labels, and {q3_oakland_records:,} records involving {q3_oakland_people:,} identified people labeled `OAKLAND COUNTY INTERNATIONAL AIRPORT - USER FEE`. The latter is Oakland County International Airport (PTK), not Willow Run (YIP/KYIP). The Detroit labels are not specific enough to recode as Willow Run.
#
# **Interpretation and limitation.** A detainer is a request to hold a person and may record a subsequent outcome; it is not a removal event. The Detroit and Oakland County airport values therefore must not be presented as deportation counts. The available data support a documented source gap, not a measured zero. A future removals or flight source would need a verified departure-airport field or code, a departure date, a person identifier or passenger count, and duplicate and missing-identifier rules.
#
# **Spreadsheet check.** There is no deportation total to verify from the current sources. To inspect the source assessment, filter `willow_run_value_matches` and confirm that every value is zero; the Detroit and Oakland airport rows are contextual detainer labels and should not be summed as deportations.

# %%
q3_data_path = PAX_ANALYSIS_DIR / 'willow_run_source_assessment.tsv'
pax_q3_source_assessment.to_csv(q3_data_path, sep='\t', index=False)
q3_detroit = q3_label_summary.loc[q3_label_summary['port_of_departure'].str.upper().str.startswith('DETROIT')].sum(numeric_only=True)
q3_oakland = q3_label_summary.loc[q3_label_summary['port_of_departure'].str.upper().eq('OAKLAND COUNTY INTERNATIONAL AIRPORT - USER FEE')].sum(numeric_only=True)
q3_detroit_records = int(q3_detroit.get('records', 0))
q3_detroit_people = int(q3_detroit.get('identified_people', 0))
q3_detroit_filtered_records = int(q3_detroit.get('duplicate_filtered_records', 0))
q3_oakland_records = int(q3_oakland.get('records', 0))
q3_oakland_people = int(q3_oakland.get('identified_people', 0))
q3_oakland_filtered_records = int(q3_oakland.get('duplicate_filtered_records', 0))
pax_report_sections['question_3'] = render_markdown_template('pax-question-3', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
display(pax_q3_source_assessment)
display(q3_label_summary)
print(f'Wrote {q3_data_path}')


# %% [markdown]
# #### 4. What is the lag from county jail to North Lake?
#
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

pax_north_lake_code = PAX_FACILITY_GROUPS["North Lake Correctional Facility"][0]
pax_county_north_lake_lag = build_north_lake_lag_observations(
    pax_four_jail_entries, pax_four_jail_paths, pax_north_lake_code
)
if not pax_county_north_lake_lag.empty:
    pax_county_north_lake_lag["county_jail_entry_at"] = pd.to_datetime(pax_county_north_lake_lag["county_jail_entry_at"], errors="coerce")
    pax_county_north_lake_lag["north_lake_entry_at"] = pd.to_datetime(pax_county_north_lake_lag["north_lake_entry_at"], errors="coerce")
    pax_lag_cutoff = pd.to_datetime(pax_four_jail_paths["book_in_date_time"], errors="coerce").max()
    pax_county_north_lake_lag["eligible_for_30_day_followup"] = (
        pax_county_north_lake_lag["county_jail_entry_at"] <= pax_lag_cutoff - pd.Timedelta(days=30)
    )
    pax_county_north_lake_lag["north_lake_within_30_days"] = pd.NA
    eligible = pax_county_north_lake_lag["eligible_for_30_day_followup"]
    pax_county_north_lake_lag.loc[eligible, "north_lake_within_30_days"] = (
        pax_county_north_lake_lag.loc[eligible, "days_jail_entry_to_north_lake"].le(30)
    )
    pax_county_north_lake_lag["entry_month"] = pax_county_north_lake_lag["county_jail_entry_at"].dt.to_period("M").astype(str)
    pax_county_north_lake_lag["in_main_period"] = pax_county_north_lake_lag["county_jail_entry_at"].dt.date >= pd.Timestamp(pax_start_date).date()


# %% [markdown]
# ##### Validate lag denominators and sequence quality
#
# This audit makes the denominator explicit. Follow-up is available through the latest
# observed date in the selected stint records, not merely the latest North Lake entry.
# A 30-day arrival share uses only entries with at least 30 days of observable follow-up;
# open stays and incomplete follow-up remain separate from closed stays with no later
# North Lake stint. Invalid intervals and uncertain ordering are retained for audit but
# excluded from duration summaries. A prior North Lake visit is not treated as a later
# arrival from the selected county-jail stint.
#

# %%
# Methodological validation for the North Lake lag table.
# The observation end is the latest dated event in the selected complete paths.
if not pax_county_north_lake_lag.empty:
    _lag = pax_county_north_lake_lag.copy()
    _paths = pax_four_jail_paths.copy()
    _paths["_order"] = pd.to_numeric(_paths["stint_order"], errors="coerce")
    _paths["_in"] = pd.to_datetime(_paths["book_in_date_time"], errors="coerce")
    _paths["_out"] = pd.to_datetime(_paths["book_out_date_time"], errors="coerce")
    pax_observation_end = pd.concat([_paths["_in"], _paths["_out"]], ignore_index=True).max()
    _lag["observation_end_at"] = pax_observation_end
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
            "prior_north_lake_visit": bool(((path["detention_facility_code"] == pax_north_lake_code) & orders.lt(min_order)).any()) if pd.notna(min_order) else False,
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
    pax_county_north_lake_lag = _lag

    pax_lag_validation = pd.Series({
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
    display(pax_lag_validation.to_frame())
    assert not _lag.loc[_lag["valid_duration_observation"], "days_jail_entry_to_north_lake"].lt(0).any()
else:
    pax_observation_end = pd.NaT
    pax_lag_validation = pd.Series(dtype="int64", name="count")


# %% [markdown]
# ##### Summarize observed arrivals
#
# Build the per-jail and entry-month summaries from the main-period entries. The median and quartiles use only recorded arrival intervals.

# %%
pax_lag_summary = pd.DataFrame()
pax_lag_monthly = pd.DataFrame()
if not pax_county_north_lake_lag.empty:
    pax_lag_analysis = pax_county_north_lake_lag.loc[pax_county_north_lake_lag["in_main_period"]].copy()
    def _q25(x): return x.dropna().quantile(.25)
    def _q50(x): return x.dropna().quantile(.50)
    def _q75(x): return x.dropna().quantile(.75)
    _group = pax_lag_analysis.groupby("detention_facility_group", dropna=False)
    pax_lag_summary = (_group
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
    pax_lag_monthly = (pax_lag_analysis.groupby(["entry_month", "detention_facility_group"], dropna=False)
        .agg(admissions=("stay_id", "size"), north_lake_arrivals=("north_lake_stint_observed", "sum"),
             eligible_30_day=("eligible_for_30_day_followup", "sum"),
             arrivals_within_30_days=("north_lake_within_30_days", lambda s: s.eq(True).sum()),
             direct_arrivals=("transfer_type", lambda s: s.eq("direct").sum()),
             indirect_arrivals=("transfer_type", lambda s: s.eq("indirect").sum()),
             median_entry_to_north_lake=("valid_days_jail_entry_to_north_lake", _q50),
             median_exit_to_north_lake=("valid_days_jail_exit_to_north_lake", _q50))
        .reset_index())


# %% [markdown]
# ##### Summary tables and record preview
#
# The first table summarizes the main period. The next two displays preview the monthly summary and individual interval records; their complete DataFrames remain available for inspection. The printed total of observed later North Lake entries includes the earlier-context rows.

# %%
print(f"County-jail admissions in main period: {len(pax_lag_analysis) if not pax_county_north_lake_lag.empty else 0:,}")
print(f"Earlier-context admissions retained: {len(pax_county_north_lake_lag) - len(pax_lag_analysis) if not pax_county_north_lake_lag.empty else 0:,}")
print(f"Observed later North Lake entries: {int(pax_county_north_lake_lag.north_lake_reached.sum()) if not pax_county_north_lake_lag.empty else 0:,}")
display(pax_lag_summary)
display(pax_lag_monthly.head(20))
display(pax_county_north_lake_lag.head(10))


# %% [markdown]
# ##### Lag distribution and arrivals by entry month
#
# The boxplot shows days from jail entry to an observed North Lake entry. The line chart groups arrivals by the **county-jail entry month**, not the month of arrival at North Lake.

# %%
if not pax_county_north_lake_lag.empty and pax_county_north_lake_lag["north_lake_stint_observed"].any():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    lag_plot = pax_lag_analysis.loc[
        pax_lag_analysis.north_lake_stint_observed
        & pax_lag_analysis.valid_duration_observation
    ]
    sns.boxplot(data=lag_plot, x="detention_facility_group", y="valid_days_jail_entry_to_north_lake", ax=axes[0])
    axes[0].set_title("Entry-to-entry lag")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Days from county-jail entry to North Lake entry")
    if not pax_lag_monthly.empty:
        sns.lineplot(data=pax_lag_monthly, x="entry_month", y="north_lake_arrivals", hue="detention_facility_group", marker="o", ax=axes[1])
        axes[1].set_title("Observed arrivals by jail-entry month")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("Observed arrivals")
        axes[1].tick_params(axis="x", rotation=45)
    else:
        axes[1].set_visible(False)
    fig.suptitle("Observed same-stay transitions to North Lake; valid arrivals only", y=1.02)
    plt.tight_layout()
    q4_lag_figure_path = PAX_ANALYSIS_DIR / "county_jail_north_lake_lags.png"
    fig.savefig(q4_lag_figure_path, dpi=160, bbox_inches="tight")
    plt.show()


# %% [markdown]
# **Interpretation and remaining questions.** These are recorded same-stay transitions, not driving times or proof of a transfer operation. The 30-day denominator includes only entries with at least 30 days of observable follow-up. Open or incomplete records are not treated as non-arrivals; closed records without a later North Lake stint are counted separately. The source does not establish that every apparently open stay has ended, and a prior North Lake visit is not counted as a later arrival from the selected jail.
#

# %% [markdown]
# ##### Question 4 handoff data and narrative
#
# The derived data sheet contains one row per first qualifying county-jail visit per person and stay. It is included because the same-stay sequence, follow-up status, and lag calculations cannot be reconstructed safely from the four primary data sheets alone.
#

# %% [markdown] tags=["markdown-template:pax-question-4", "report_internal"]
# ## 4. What is the lag from county jail to North Lake?
#
# **Finding.** The analysis follows **{q4_admissions:,} first qualifying county-jail visits** involving **{q4_people:,} identified people** in the {q4_window} entry cohort. A later North Lake stint appears in the same stay for **{q4_arrivals:,} observations**. Of those records, **{q4_direct:,}** have North Lake as the next recorded stint and **{q4_indirect:,}** have one or more recorded facilities in between. Among valid observed arrivals, the median elapsed time from county-jail entry to North Lake entry is **{q4_report_entry_median}**.
#
# **Follow-up and denominator.** **{q4_eligible:,}** entries have at least 30 days of observable follow-up. **{q4_within30:,}** of those valid observations reached North Lake within 30 days. The analysis keeps **{q4_open:,}** open or right-censored records, **{q4_incomplete:,}** incomplete-follow-up records, and **{q4_closed:,}** closed records without a later North Lake stint separate. These categories explain why the 30-day result is conditional and should not be read as an arrival rate for every entry.
#
# **Definitions.** “Entry-to-North Lake” is the elapsed time between the selected county-jail admission and the first subsequent North Lake admission within the same stay. Direct and indirect describe the recorded stint sequence; neither measure is driving time. A North Lake visit before the selected county-jail visit is retained as a prior visit and is not counted as the later transition.
#
# **How to read the chart.** The boxplot shows the distribution of entry-to-entry lags for each county jail. The line is the median, the box covers the middle half of observed lags, whiskers show the usual range under the standard boxplot rule, and circles mark unusually long observations. The monthly line counts observed later North Lake arrivals by the month of county-jail entry.
#
# **Supporting data and spreadsheet check.** The data sheet `county_jail_north_lake_lags` contains one row per first qualifying county-jail visit per person and stay, including the dates, route type, follow-up status, and lag fields. To verify the displayed admission total, count rows whose `in_main_period` value is true. To verify the observed-arrival total, count rows with `north_lake_entry_at` filled in; for the 30-day result, count rows where `eligible_for_30_day_followup` and `north_lake_within_30_days` are both true. The median entry-to-entry lag can be checked by taking the median of `entry_to_north_lake_days` after excluding blank values and rows where `valid_duration_observation` is false.
#
# ![Observed same-stay county-jail to North Lake lags](county_jail_north_lake_lags.png)
#
# **Limitations.** The source provides recorded facility stints and dates, not a complete transport log. The follow-up cutoff is the latest dated event in the selected paths; continuity through that date is not independently documented. The four-jail mapping is provisional, and visits to different jail groups can overlap across the network, so per-jail counts should not be added as a unique-person total.

# %%
# Write Question 4's derived data sheet and narrative report entry.
q4_export = pax_county_north_lake_lag.copy()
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
q4_data_path = PAX_ANALYSIS_DIR / "county_jail_north_lake_lags.tsv"
q4_export.to_csv(q4_data_path, sep="\t", index=False)

q4_main = pax_lag_analysis if not pax_county_north_lake_lag.empty else pd.DataFrame()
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
q4_window = f"{pd.Timestamp(pax_start_date):%B %Y} through {pd.Timestamp(pax_end_date):%B %Y}" if pax_end_date is not None else f"{pd.Timestamp(pax_start_date):%B %Y} through the latest available record"
pax_report_sections['question_4'] = render_markdown_template('pax-question-4', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
display(q4_export.head(20))
print(f"Wrote {q4_data_path}")
print(f"Question 4 report entry recorded: {q4_admissions:,} admissions; {q4_arrivals:,} observed North Lake arrivals.")


# %% [markdown]
# #### 5. How do county jails contribute to the detention network's capacity?
#
# This first-pass analysis uses the County Jails utilization file's `daily_pop` measure for the four selected county-jail groups and North Lake. It reports daily population, person-days, monthly average population, monthly maximum, and coverage. The source records population measurements; it does not establish contractual capacity or what North Lake would have held without county jails.
#
# The common comparison window starts in January 2025 and ends at the last complete calendar month shared by all six selected facility codes (currently February 2026; March 2026 is partial). The validation cell checks duplicate facility-days and missing `daily_pop`/`midnight_pop` values and leaves missing facility-days as missing rather than zero. The local file provides field names but no fuller definition of those measures, so results are recorded-population summaries, not contractual capacity or a verified simultaneous headcount. North Lake's reported 1,800 figure remains an unverified question and is not used as a capacity threshold.
#

# %%
# First-pass capacity and population comparison from the County Jails utilization file.
capacity_source_path = os.path.join(
    BASE_DIR, "County Jails", "Detention Utilization ", "michigan.csv"
)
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
    & (capacity_raw["date"] >= pd.Timestamp(pax_start_date))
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


# %% [markdown]
# ##### Validate population coverage and measure grain
#
# The utilization file contains one row per facility and date in this extract. The
# local source does not document `daily_pop` and `midnight_pop` beyond their field
# names, so these results are reported as recorded population measures rather than
# contractual capacity or a verified simultaneous headcount. We check duplicate
# facility-days, missing values, expected calendar-day coverage, and the common
# complete-month window before aggregating. Missing rows are not filled with zero.
#

# %%
# Population-source audit: coverage, duplicates, missing measures, and complete months.
from deportation import audit_population_coverage

_capacity_result = audit_population_coverage(capacity_raw, capacity_codes, pax_start_date)
_capacity_audit = _capacity_result["audit"]
capacity_coverage = _capacity_result["coverage"]
capacity_common_complete_months = _capacity_result["common_complete_months"]
capacity_duplicate_facility_days = _capacity_result["duplicate_count"]
capacity_measure_missing = _capacity_result["missing_counts"]
capacity_population_validation = _capacity_result["summary"]
display(capacity_population_validation.to_frame())
display(capacity_coverage.loc[~capacity_coverage["complete_month"]])
assert capacity_duplicate_facility_days == 0


# %% [markdown]
# ##### Question 5 handoff data and narrative
#
# The data sheet `county_jail_capacity_population` combines the daily population
# measure for the five selected county-jail facility codes and North Lake with
# monthly summaries and recorded county-jail-to-North-Lake transition counts. Its
# population rows describe the source's recorded occupancy measures; they do not
# establish contractual capacity, unique people, or what North Lake would have
# held without county-jail beds.
#

# %% [markdown] tags=["markdown-template:pax-question-5", "report_internal"]
# ## 5. How do county jails contribute to the detention network's capacity?
#
# **Finding.** In the common complete-month window **{q5_window}**, the five selected county-jail facility codes recorded an average combined daily population of **{q5_avg_text}** and a monthly peak of **{q5_county_peak:,}**. North Lake recorded an average daily population of **{q5_north_avg_text}** and a monthly peak of **{q5_north_peak:,}**. These are recorded population measures, not contractual capacity, verified simultaneous occupancy, or a count of unique people. The data sheet `county_jail_capacity_population` contains the daily facility fields and monthly summaries used here.
#
# The same window contains **{q5_total_entries:,}** selected county-jail entries and **{q5_total_arrivals:,}** later North Lake arrivals in the separate same-stay lag analysis. Those event counts should not be added to population totals: people can appear in multiple events, and population-days are repeated daily measurements.
#
# **Monthly comparison.**
#
# {q5_month_table}
#
# **How to read the figure.** The blue line sums the recorded daily population measure across the five selected county-jail facility codes, including Monroe's main jail and dorm. The orange line shows North Lake's recorded daily population measure. Missing facility-days remain missing rather than being treated as zero. The figure shows co-occurring recorded occupancy; it does not show that county-jail beds caused North Lake occupancy or that removing them would produce a specific counterfactual population.
#
# ![Recorded daily population: selected county jails and North Lake](county_jail_population_comparison.png)
#
# **The 1,800 question.** The reported North Lake figure of 1,800 remains an open question because no source, date, or definition has been established for it. This analysis does not use 1,800 as a capacity limit or claim that the observed population peak is capacity.
#
# **Spreadsheet check.** To reproduce the monthly average, average the daily `daily_pop` values for the relevant facility group within each month. To reproduce population-days, sum those daily values. To check the transition counts, sum the monthly `county_jail_entries` and `observed_north_lake_arrivals` rows; these are event counts from the separate recorded-stint analysis, not unique people.
#
# **Limitations.** The local utilization file does not define `daily_pop` or `midnight_pop` beyond the field names, so the reported measures should be treated as recorded source measures. This analysis does not establish contractual, operational, or legal capacity; county authorization; specific harms; or a counterfactual North Lake population without county jails.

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
_q5_monthly_jail = (pax_lag_monthly.groupby("entry_month", as_index=False)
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
q5_data_path = PAX_ANALYSIS_DIR / "county_jail_capacity_population.tsv"
q5_data_export.to_csv(q5_data_path, sep="\t", index=False)

display(q5_monthly_summary)
print(f"Wrote {q5_data_path} with {len(q5_data_export):,} rows ({len(q5_daily_export):,} daily and {len(q5_monthly_export):,} monthly).")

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
q5_population_figure_path = PAX_ANALYSIS_DIR / "county_jail_population_comparison.png"
fig.savefig(q5_population_figure_path, dpi=160, bbox_inches="tight")
plt.show()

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
pax_report_sections['question_5'] = render_markdown_template('pax-question-5', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
print(f"Question 5 report entry recorded: {q5_total_entries:,} county-jail entries and {q5_total_arrivals:,} later North Lake arrivals.")


# %% [markdown] tags=["report_internal"]
# #### Generate Pax handoff artifacts
#
# Assemble the Pax report, convert it to DOCX, and write its companion data files and reference document.

# %% tags=["pax_table_metadata"]
# Register the Pax data sheets with the shared metadata-aware export boundary.
# These schemas live here, beside the Pax calculations and report assembly, so
# changes to a derived field require updating its analyst-facing documentation.
from deportation.table_metadata import Column, Table
import shutil
import subprocess

pax_table_frames = OrderedDict([
    ('oakland_jail_starts', pax_q1_data),
    ('four_jail_arrest_origins', q2_export),
    ('willow_run_source_assessment', pax_q3_source_assessment),
    ('county_jail_north_lake_lags', q4_export),
    ('county_jail_capacity_population', q5_data_export),
])
pax_table_descriptions = {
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
def _pax_info(column, table_name):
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

pax_table_specs = OrderedDict()
for _name, _frame in pax_table_frames.items():
    _table = Table(_name, pax_table_descriptions[_name])
    for _column in _frame.columns:
        _description, _derivation = _pax_info(_column, _name)
        _table.add_column(Column(_column, _description, _derivation))
    pax_table_specs[_name] = _table

# Rewrite the five Pax sheets through the schema validator and generate the
# companion definitions and derivations documents.
_pandoc = shutil.which('pandoc')
if _pandoc is None:
    raise RuntimeError('Pandoc is required to generate Pax table documentation.')
for _name, _frame in pax_table_frames.items():
    _table = pax_table_specs[_name]
    _table.to_csv(_frame, PAX_ANALYSIS_DIR / f'{_name}.tsv', sep='\t', index=False)
    for _variant, _title, _template in [
        ('definitions', 'Column definitions', '* **{{column_name}}**: {{column_description}}'),
        ('derivations', 'Column derivations', '* **{{column_name}}**: {{column_derivation}}'),
    ]:
        _md = PAX_ANALYSIS_DIR / f'{_name}_{_variant}.md'
        _docx = PAX_ANALYSIS_DIR / f'{_name}_{_variant}.docx'
        _md.write_text(
            f'# {_name}: {_title}\n\n{_table.description}\n\n'
            + _table.docs_to_output(template=_template) + '\n', encoding='utf-8'
        )
        subprocess.run([_pandoc, _md.name, '-o', _docx.name, '-f', 'markdown-implicit_figures'], check=True, cwd=PAX_ANALYSIS_DIR)
        print(f'Wrote {_md}')
        print(f'Wrote {_docx}')


# %% [markdown] tags=["markdown-template:pax-intro", "report_internal"]
# # Oakland County and the detention network analysis
#
# This report covers Questions 1 through 5 for the current validation pass. The event analyses use a common window from January 2025 through the latest common usable month. The data sheets `oakland_jail_starts`, `four_jail_arrest_origins`, `willow_run_source_assessment`, `county_jail_north_lake_lags`, and `county_jail_capacity_population` support the answers.
#
# Question 1 is an arrest-based measure. Question 2 describes recorded arrest origins before selected county-jail admissions. Question 3 documents a source gap for airport-specific deportation counts. Question 4 describes observed same-stay timing to North Lake. Question 5 compares recorded population measures for selected county jails and North Lake. None of these measures establishes residence or causation.
#

# %% [markdown] tags=["markdown-template:pax-caveats", "report_internal"]
#
# ## Shared caveats
#
# These results describe recorded source events and should not be interpreted as residence, detention-stint, deportation, authorization, or causal measures unless the relevant source and definition are stated.
#

# %%
# Assemble the current report from the ordered narrative map.
expected_pax_report_keys = ['question_1', 'question_2', 'question_3', 'question_4', 'question_5']
missing_pax_report_keys = [
    key for key in expected_pax_report_keys if key not in pax_report_sections
]
if missing_pax_report_keys:
    raise RuntimeError(f'Missing Pax report sections: {missing_pax_report_keys}')

pax_report_intro = render_markdown_template('pax-intro', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
pax_report_caveats = render_markdown_template('pax-caveats', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
pax_report_data_tables = [
    '## Data Tables', '',
    'The analysis is accompanied by five data sheets. Each has the row grain described below. Paired definitions and derivations documents explain the fields and how they were produced. Names are shown without file extensions so they can be used as spreadsheet or document names.', '',
]
for _table_name, _table_spec in pax_table_specs.items():
    pax_report_data_tables.extend([
        f'### {_table_name}', '', _table_spec.description, '',
        f'Data sheet: `{_table_name}`',
        f'Column definitions: `{_table_name}_definitions`',
        f'Column derivations: `{_table_name}_derivations`', '',
    ])
pax_report_data_tables = '\n'.join(pax_report_data_tables).rstrip()

pax_report_text = (
    pax_report_intro.rstrip() + '\n\n'
    + '\n\n'.join(pax_report_sections[key].strip() for key in expected_pax_report_keys)
    + '\n\n' + pax_report_caveats.strip()
    + '\n\n' + pax_report_data_tables + '\n'
)
PAX_REPORT_PATH.write_text(pax_report_text, encoding='utf-8')
print(f'Wrote {PAX_REPORT_PATH}')


# %%
# Convert the current report to DOCX for handoff review.
import shutil
import subprocess
pandoc_path = shutil.which('pandoc')
if pandoc_path is None:
    raise RuntimeError('Pandoc is required to create ANALYSIS-1.docx; install it and rerun this cell.')
conversion = subprocess.run(
    [pandoc_path, str(PAX_REPORT_PATH.name), '-o', str(PAX_REPORT_DOCX_PATH.name), '-f', 'markdown-implicit_figures'],
    capture_output=True, text=True, cwd=str(PAX_ANALYSIS_DIR)
)
if conversion.returncode:
    raise RuntimeError(f'Pandoc conversion failed: {conversion.stderr}')
print(f'Wrote {PAX_REPORT_DOCX_PATH}')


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
    other_exclusions=len(oakland_ambiguous_arrests) + int(oakland_invalid_source_rows),
    note="Source duplicate flags, ambiguous cities, and missing journey identifiers are excluded before export.",
)
_write_export(oakland_arrest_journeys_export, "oakland_arrest_journeys")

# One row per selected person/stay/jail admission. This is a first target stint,
# so repeated visits can produce multiple rows for one identified person.
four_county_jail_admissions_export = pax_four_jail_origins.copy()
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
_four_code_literals = ", ".join("'" + str(code).replace("'", "''") + "'" for code in pax_county_jail_codes)
_four_jail_source_audit = con.execute(f"""
    SELECT count(*) AS source_rows,
           sum(CASE WHEN COALESCE(duplicate_drop_row, FALSE) THEN 1 ELSE 0 END) AS duplicate_rows
    FROM detention_stints
    WHERE detention_facility_code IN ({_four_code_literals})
      AND (?::DATE IS NULL OR book_in_date_time::DATE >= ?::DATE)
      AND (?::DATE IS NULL OR book_in_date_time::DATE <= ?::DATE)
""", [pax_start_date, pax_start_date, pax_end_date, pax_end_date]).fetchdf().iloc[0]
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
county_jail_utilization_path = os.path.join(
    BASE_DIR, "County Jails", "Detention Utilization ", "michigan.csv"
)
util = pd.read_csv(county_jail_utilization_path, usecols=[
    "detention_facility_code", "date", "daily_pop", "midnight_pop"
])
selected_codes = pax_county_jail_codes + [PAX_FACILITY_GROUPS["North Lake Correctional Facility"][0]]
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
exports_docx = OUTPUT_BASE_DIR / "EXPORTS.docx"
assert shutil.which("pandoc"), "Pandoc is required for this conversion"
subprocess.run(["pandoc", str(exports_markdown), "-o", str(exports_docx)], check=True)
print(f"Wrote {exports_docx}")

# %% [markdown]
# ### CAFE Analysis
#
# This section begins a detainer-centered analysis of Oakland County Jail records. It starts on January 1, 2025 and ends at the latest complete month in the detainer source. Request counts and identified-person counts are reported separately because one person can have more than one request.
#
# The source records what ICE entered as the disposition of a request. `Booked into Detention` is used as an operational measure of a request recorded as honored; it is not an independent observation of every action taken by Oakland County. This first pass covers request volume and dispositions. Later questions will compare these records with arrests and detention events without treating a time sequence as proof of causation.

# %% [markdown] tags=["report_internal"]
# #### Setup and reporting window
#
# All CAFE results begin on January 1, 2025. Because the latest Oakland County Jail detainer record falls in a partial month, the analysis ends on the final day of the preceding month.

# %%
from collections import OrderedDict
from pathlib import Path

CAFE_START_DATE = pd.Timestamp('2025-01-01')
cafe_source_max_date = pd.to_datetime(
    con.execute("""
        SELECT MAX(CAST(detainer_prepare_date AS DATE))
        FROM detainers
        WHERE detention_facility_code = 'OAKLAMI'
    """).fetchone()[0]
)
if pd.isna(cafe_source_max_date):
    raise RuntimeError('No Oakland County Jail detainer preparation dates are available.')
CAFE_END_DATE = cafe_source_max_date.to_period('M').start_time - pd.Timedelta(days=1)
if CAFE_END_DATE < CAFE_START_DATE:
    raise RuntimeError('The Oakland County Jail detainer source has no complete month on or after January 1, 2025.')

CAFE_ANALYSIS_DIR = OUTPUT_BASE_DIR / 'analysis-cafe'
CAFE_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
CAFE_TABLE_DOCS_DIR = CAFE_ANALYSIS_DIR
CAFE_TABLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
CAFE_REPORT_PATH = CAFE_ANALYSIS_DIR / 'ANALYSIS-CAFE.md'
CAFE_Q1_FIGURE_PATH = CAFE_ANALYSIS_DIR / 'oakland_detainer_requests_by_month.png'
CAFE_Q2_FIGURE_PATH = CAFE_ANALYSIS_DIR / 'oakland_detainer_disposition_groups.png'
CAFE_Q3_FIGURE_PATH = CAFE_ANALYSIS_DIR / 'oakland_honored_detainers_criminality_by_month.png'
CAFE_Q4_FIGURE_PATH = CAFE_ANALYSIS_DIR / 'oakland_county_arrests_by_month.png'
CAFE_Q5_FIGURE_PATH = CAFE_ANALYSIS_DIR / 'oakland_local_jail_arrests_by_month.png'
cafe_report_sections = OrderedDict()
cafe_months = pd.date_range(CAFE_START_DATE, CAFE_END_DATE, freq='MS')

print(f'CAFE reporting window: {CAFE_START_DATE:%Y-%m-%d} through {CAFE_END_DATE:%Y-%m-%d}')
print(f'Latest Oakland County Jail detainer preparation date: {cafe_source_max_date:%Y-%m-%d}')
print(f'CAFE output directory: {CAFE_ANALYSIS_DIR}')
CAFE_Q6_JOURNEY_FIGURE_PATH = CAFE_ANALYSIS_DIR / 'oakland_arrest_detention_journeys_sankey.png'

CAFE_DETAINER_REQUESTS_PATH = CAFE_ANALYSIS_DIR / 'oakland_detainer_requests.tsv'
CAFE_ARRESTS_PATH = CAFE_ANALYSIS_DIR / 'oakland_arrests.tsv'
CAFE_DETENTION_STINTS_PATH = CAFE_ANALYSIS_DIR / 'oakland_detention_stints.tsv'
CAFE_ARREST_DETAINER_MATCHES_PATH = CAFE_ANALYSIS_DIR / 'oakland_arrest_detainer_matches.tsv'
CAFE_HANDOFF_PATHS = OrderedDict([
    ('oakland_detainer_requests', CAFE_DETAINER_REQUESTS_PATH),
    ('oakland_arrests', CAFE_ARRESTS_PATH),
    ('oakland_detention_stints', CAFE_DETENTION_STINTS_PATH),
    ('oakland_arrest_detainer_matches', CAFE_ARREST_DETAINER_MATCHES_PATH),
])


# %% [markdown]
# #### 1. How many Oakland County Jail detainer requests are recorded?
#
# The primary measure is the number of deduplicated detainer requests prepared each month. The monthly data sheet retains distinct identified people, requests without a person identifier, and additional within-month requests as audit fields, but those measures are not mixed into the request-volume chart.

# %%
cafe_q1_monthly = query(f"""
    SELECT
        DATE_TRUNC('month', CAST(detainer_prepare_date AS DATE))::DATE AS month,
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id,
        COUNT(unique_identifier) - COUNT(DISTINCT unique_identifier) AS additional_identified_requests
    FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{CAFE_START_DATE:%Y-%m-%d}'
                                                     AND DATE '{CAFE_END_DATE:%Y-%m-%d}'
    GROUP BY 1
    ORDER BY 1
""", con=con)
cafe_q1_monthly['month'] = pd.to_datetime(cafe_q1_monthly['month'])
cafe_q1_monthly = (
    cafe_q1_monthly.set_index('month').reindex(cafe_months, fill_value=0)
    .rename_axis('month').reset_index()
)
for column in ['request_count', 'identified_people', 'requests_missing_person_id', 'additional_identified_requests']:
    cafe_q1_monthly[column] = cafe_q1_monthly[column].astype(int)

cafe_q1_period = query(f"""
    SELECT
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id,
        COUNT(unique_identifier) - COUNT(DISTINCT unique_identifier) AS additional_identified_requests
    FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{CAFE_START_DATE:%Y-%m-%d}'
                                                     AND DATE '{CAFE_END_DATE:%Y-%m-%d}'
""", con=con).iloc[0]
cafe_q1_source_audit = query(f"""
    SELECT
        COUNT(*) AS source_rows,
        COUNT(*) FILTER (WHERE COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)) AS duplicate_rows_excluded
    FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{CAFE_START_DATE:%Y-%m-%d}'
                                                     AND DATE '{CAFE_END_DATE:%Y-%m-%d}'
""", con=con).iloc[0]

cafe_q1_monthly['counting_grain'] = 'one row per complete calendar month'

fmt_table(cafe_q1_monthly.drop(columns='counting_grain'), title='Monthly Oakland County Jail Detainer Requests')


# %%
import matplotlib.dates as mdates

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(cafe_q1_monthly['month'], cafe_q1_monthly['request_count'], marker='o', linewidth=2.2, color='#3569a8')
ax.set_title('Oakland County Jail detainer requests by month')
ax.set_xlabel('Detainer preparation month')
ax.set_ylabel('Deduplicated detainer requests')
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b\n%Y'))
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(CAFE_Q1_FIGURE_PATH, dpi=180, bbox_inches='tight')
plt.show()
print(f'Wrote {CAFE_Q1_FIGURE_PATH}')

# %% [markdown] tags=["markdown-template:cafe-question-1", "report_internal"]
# ## 1. How many Oakland County Jail detainer requests are recorded?
#
# From {CAFE_START_DATE:%B %-d, %Y} through {CAFE_END_DATE:%B %-d, %Y}, ICE data records **{cafe_q1_requests:,} deduplicated detainer requests** sent to Oakland County Jail. Repeated requests for the same person remain separate requests. The source duplicate flag excludes {cafe_q1_duplicates:,} rows from this total.
#
# The figure shows the monthly request volume.
#
# ![Monthly Oakland County Jail detainer requests](oakland_detainer_requests_by_month.png)
#
# The data sheet `oakland_detainer_requests` contains one row per retained request, including the preparation date and month, person identifier, exact source fields, and duplicate flag.
#
# **Check this answer in the data sheets.** In `oakland_detainer_requests`, count `request_id` to count requests, then group by `detainer_prepare_month` to reproduce the monthly line. Every row is one retained request, including requests with a blank person identifier. Count distinct nonblank `unique_identifier` values only when asking about people. Include all calendar months in the stated reporting period.

# %%
cafe_q1_requests = int(cafe_q1_period['request_count'])
cafe_q1_duplicates = int(cafe_q1_source_audit['duplicate_rows_excluded'])
cafe_report_sections['question_1'] = render_markdown_template('cafe-question-1', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
print(cafe_report_sections['question_1'])

# %% [markdown]
# #### 2. What dispositions were recorded for the requests?
#
# This combines the honored-request and other-disposition questions. `Booked into Detention` is the operational measure of a request that ICE recorded as honored. The report groups the smaller categories as `Other` for presentation, while the monthly data sheet retains every exact source lift reason. Only `Detainer Declined by LEA` explicitly records a declined request.

# %%
cafe_q2_observed = query(f"""
    WITH filtered AS (
        SELECT
            DATE_TRUNC('month', CAST(detainer_prepare_date AS DATE))::DATE AS month,
            COALESCE(NULLIF(TRIM(detainer_lift_reason), ''), 'Missing / Unspecified') AS disposition,
            unique_identifier
        FROM detainers
        WHERE detention_facility_code = 'OAKLAMI'
          AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
          AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{CAFE_START_DATE:%Y-%m-%d}'
                                                         AND DATE '{CAFE_END_DATE:%Y-%m-%d}'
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
cafe_q2_observed['month'] = pd.to_datetime(cafe_q2_observed['month'])

cafe_q2_disposition_order = [
    'Booked into Detention',
    'Detainer Declined by LEA',
    *sorted(d for d in cafe_q2_observed['disposition'].unique() if d not in {'Booked into Detention', 'Detainer Declined by LEA'}),
]
cafe_q2_grid = pd.MultiIndex.from_product(
    [cafe_months, cafe_q2_disposition_order], names=['month', 'disposition']
).to_frame(index=False)
cafe_q2_month_totals = cafe_q1_monthly[[
    'month', 'request_count', 'identified_people'
]].rename(columns={
    'request_count': 'month_total_requests',
    'identified_people': 'month_total_identified_people',
})
cafe_q2_monthly = cafe_q2_grid.merge(
    cafe_q2_observed.drop(columns=['month_total_requests', 'month_total_identified_people', 'request_share_pct']),
    on=['month', 'disposition'], how='left'
).merge(cafe_q2_month_totals, on='month', how='left')
for column in ['request_count', 'identified_people', 'requests_missing_person_id', 'month_total_requests', 'month_total_identified_people']:
    cafe_q2_monthly[column] = cafe_q2_monthly[column].fillna(0).astype(int)
cafe_q2_monthly['request_share_pct'] = np.where(
    cafe_q2_monthly['month_total_requests'].gt(0),
    (100 * cafe_q2_monthly['request_count'] / cafe_q2_monthly['month_total_requests']).round(1),
    np.nan,
)
cafe_q2_monthly['counting_grain'] = 'one row per complete calendar month and recorded disposition'

cafe_q2_period = query(f"""
    SELECT
        COALESCE(NULLIF(TRIM(detainer_lift_reason), ''), 'Missing / Unspecified') AS disposition,
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id
    FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{CAFE_START_DATE:%Y-%m-%d}'
                                                     AND DATE '{CAFE_END_DATE:%Y-%m-%d}'
    GROUP BY 1
    ORDER BY request_count DESC, disposition
""", con=con)
cafe_q2_period['request_share_pct'] = (100 * cafe_q2_period['request_count'] / cafe_q1_requests).round(1)
cafe_q2_report_groups = query(f"""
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
          AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{CAFE_START_DATE:%Y-%m-%d}'
                                                         AND DATE '{CAFE_END_DATE:%Y-%m-%d}'
    )
    SELECT
        report_group,
        COUNT(*) AS request_count,
        COUNT(DISTINCT unique_identifier) AS identified_people,
        COUNT(*) FILTER (WHERE unique_identifier IS NULL) AS requests_missing_person_id
    FROM classified
    GROUP BY report_group
""", con=con)
cafe_q2_report_group_order = [
    'Booked into Detention', 'Detainer Declined by LEA', 'Missing / Unspecified', 'Other'
]
cafe_q2_report_groups['report_order'] = cafe_q2_report_groups['report_group'].map(
    {name: index for index, name in enumerate(cafe_q2_report_group_order)}
)
cafe_q2_report_groups = cafe_q2_report_groups.sort_values('report_order').drop(columns='report_order').reset_index(drop=True)
cafe_q2_report_groups['request_share_pct'] = (
    100 * cafe_q2_report_groups['request_count'] / cafe_q1_requests
).round(1)
if int(cafe_q2_report_groups['request_count'].sum()) != cafe_q1_requests:
    raise RuntimeError('Question 2 report groups do not reconcile to the Question 1 request denominator.')

fmt_table(cafe_q2_period, title='Oakland County Jail Detainer Dispositions, Full Reporting Period')
display(cafe_q2_monthly.head(12))


# %%
cafe_q2_group_colors = ['#2e7d32', '#b71c1c', '#9e9e9e', '#3569a8']
cafe_q2_group_counts = cafe_q2_report_groups['request_count'].astype(int).to_numpy()
cafe_q2_group_legend = [
    f"{row.report_group}: {int(row.request_count):,} ({float(row.request_share_pct):.1f}%)"
    for row in cafe_q2_report_groups.itertuples(index=False)
]
fig, ax = plt.subplots(figsize=(9, 6.5))
wedges, _, _ = ax.pie(
    cafe_q2_group_counts,
    colors=cafe_q2_group_colors,
    startangle=90,
    counterclock=False,
    autopct=lambda pct: f'{pct:.1f}%' if pct >= 2 else '',
    pctdistance=0.7,
    textprops={'fontsize': 11},
    wedgeprops={'edgecolor': 'white', 'linewidth': 1.2},
)
ax.set_title('Oakland County Jail detainer requests by recorded disposition', pad=16)
ax.legend(wedges, cafe_q2_group_legend, title='Report group', loc='center left', bbox_to_anchor=(0.98, 0.5), frameon=True)
ax.axis('equal')
fig.tight_layout()
fig.savefig(CAFE_Q2_FIGURE_PATH, dpi=180, bbox_inches='tight')
plt.show()
print(f'Wrote {CAFE_Q2_FIGURE_PATH}')

# %% [markdown] tags=["markdown-template:cafe-question-2", "report_internal"]
# ## 2. What dispositions were recorded for the requests?
#
# This analysis treats `Booked into Detention` as the operational measure of a request that ICE recorded as honored. The Deportation Data Project documents the detainer lift-reason field and cautions that it should not be read as direct evidence of a local agency's broader policy or actions; see its [detainer data release documentation](https://deportationdata.org/news/2026-09-08-detainers-release.html). Under that definition, ICE recorded **{cafe_q2_booked_request_count:,} of {cafe_q1_requests:,} requests ({cafe_q2_booked_request_share_pct:.1f}%) as booked into detention**, involving {cafe_q2_booked_identified_people:,} identified people. The remaining {cafe_q2_non_booked_requests:,} requests have another or missing recorded disposition. Only {cafe_q2_declined_requests:,} request is explicitly recorded as `Detainer Declined by LEA`.
#
# The remaining {cafe_q2_non_booked_requests:,} requests have another or missing recorded disposition. Only {cafe_q2_declined_requests:,} request is explicitly recorded as `Detainer Declined by LEA`. The report's `Other` group combines {cafe_q2_other_labels_text} for presentation. It does not imply that those source outcomes have the same meaning or that they were all honored or refused. These are ICE-recorded outcomes, not independent observations of every action taken by Oakland County.
#
# {cafe_q2_table_markdown}
#
# The pie chart uses the same four period-level groups as the table. The exact denominator is {cafe_q1_requests:,} deduplicated requests.
#
# ![Oakland County Jail detainer disposition groups](oakland_detainer_disposition_groups.png)
#
# The data sheet `oakland_detainer_requests` retains each request's exact `detainer_lift_reason` alongside the presentation `disposition_group`, preparation month, person identifier, and duplicate flag. It does not replace smaller source categories with `Other`.
#
# **Check this answer in the data sheets.** In `oakland_detainer_requests`, group by `disposition_group` and count `request_id` to reproduce the period table and chart. Use `detainer_lift_reason` to inspect exact recorded reasons, and add `detainer_prepare_month` to examine change over time. For people, count distinct nonblank `unique_identifier` values within the selected group; do not add monthly person counts to obtain a period total.

# %%
cafe_q2_booked = cafe_q2_report_groups.loc[cafe_q2_report_groups['report_group'].eq('Booked into Detention')]
if len(cafe_q2_booked) != 1:
    raise RuntimeError('Expected exactly one Booked into Detention disposition row.')
cafe_q2_booked = cafe_q2_booked.iloc[0]
cafe_q2_declined = cafe_q2_report_groups.loc[cafe_q2_report_groups['report_group'].eq('Detainer Declined by LEA')]
cafe_q2_declined_requests = int(cafe_q2_declined['request_count'].iloc[0]) if len(cafe_q2_declined) else 0
cafe_q2_non_booked_requests = cafe_q1_requests - int(cafe_q2_booked['request_count'])
cafe_q2_other_source_labels = cafe_q2_period.loc[
    ~cafe_q2_period['disposition'].isin({'Booked into Detention', 'Detainer Declined by LEA', 'Missing / Unspecified'}),
    'disposition',
].tolist()
cafe_q2_other_labels_text = ', '.join(f'`{label}`' for label in cafe_q2_other_source_labels)
cafe_q2_report_table = cafe_q2_report_groups.rename(columns={
    'report_group': 'Disposition group',
    'request_count': 'Requests',
    'identified_people': 'Identified people',
    'requests_missing_person_id': 'Requests missing person ID',
    'request_share_pct': 'Share of requests',
})
cafe_q2_report_table['Share of requests'] = cafe_q2_report_table['Share of requests'].map(lambda value: f'{value:.1f}%')
cafe_q2_headers = list(cafe_q2_report_table.columns)
cafe_q2_table_lines = [
    '| ' + ' | '.join(cafe_q2_headers) + ' |',
    '| ' + ' | '.join(['---'] * len(cafe_q2_headers)) + ' |',
]
for row in cafe_q2_report_table.itertuples(index=False, name=None):
    cafe_q2_table_lines.append('| ' + ' | '.join(str(value) for value in row) + ' |')
cafe_q2_table_markdown = '\n'.join(cafe_q2_table_lines)
cafe_q2_booked_identified_people = int(cafe_q2_booked['identified_people'])
cafe_q2_booked_request_count = int(cafe_q2_booked['request_count'])
cafe_q2_booked_request_share_pct = float(cafe_q2_booked['request_share_pct'])
cafe_report_sections['question_2'] = render_markdown_template('cafe-question-2', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
print(cafe_report_sections['question_2'])

# %% [markdown]
# #### 3. What criminality classifications are recorded for honored detainers?
#
# This question describes the criminality classification ICE recorded when it prepared a detainer that was later recorded as `Booked into Detention`. The unit is a retained detainer request, summarized by the month of detainer preparation. Missing or unrecognized values remain visible as `Missing / Unknown`.

# %%
# Question 3: monthly criminality composition among requests recorded as booked into detention.
cafe_q3_monthly_observed = query(f"""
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
          AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{CAFE_START_DATE:%Y-%m-%d}'
                                                         AND DATE '{CAFE_END_DATE:%Y-%m-%d}'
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
cafe_q3_monthly_observed['month'] = pd.to_datetime(cafe_q3_monthly_observed['month'])
cafe_q3_categories = [
    '1 Convicted Criminal',
    '2 Pending Criminal Charges',
    '3 Other Immigration Violator',
    'Missing / Unknown',
]
cafe_q3_grid = pd.MultiIndex.from_product(
    [cafe_months, cafe_q3_categories], names=['month', 'criminality']
).to_frame(index=False)
cafe_q3_month_totals = cafe_q3_monthly_observed[
    ['month', 'month_total_booked_requests', 'month_total_booked_identified_people']
].drop_duplicates('month')
cafe_q3_monthly = cafe_q3_grid.merge(
    cafe_q3_monthly_observed,
    on=['month', 'criminality'], how='left'
).drop(columns=['month_total_booked_requests', 'month_total_booked_identified_people'], errors='ignore').merge(
    cafe_q3_month_totals, on='month', how='left'
)
for column in ['request_count', 'identified_people', 'requests_missing_person_id', 'month_total_booked_requests', 'month_total_booked_identified_people']:
    cafe_q3_monthly[column] = cafe_q3_monthly[column].fillna(0).astype(int)
cafe_q3_monthly['request_share_pct'] = np.where(
    cafe_q3_monthly['month_total_booked_requests'].gt(0),
    (100 * cafe_q3_monthly['request_count'] / cafe_q3_monthly['month_total_booked_requests']).round(1),
    np.nan,
)
cafe_q3_monthly['counting_grain'] = 'one row per complete calendar month and criminality classification among booked requests'
cafe_q3_period = cafe_q3_monthly.groupby('criminality', as_index=False).agg(
    request_count=('request_count', 'sum'),
    identified_people=('identified_people', 'sum'),
    requests_missing_person_id=('requests_missing_person_id', 'sum'),
)
# Use a direct period query as the reconciliation denominator. The monthly
# denominator is repeated once per criminality category in the export, so taking
# max() or summing the raw rows would not be a reliable period total.
cafe_q3_booked_period = query(f"""
    SELECT COUNT(*) AS booked_request_count
    FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
      AND detainer_lift_reason = 'Booked into Detention'
      AND CAST(detainer_prepare_date AS DATE) BETWEEN DATE '{CAFE_START_DATE:%Y-%m-%d}'
                                                     AND DATE '{CAFE_END_DATE:%Y-%m-%d}'
""", con=con).iloc[0]
cafe_q3_booked_request_total = int(cafe_q3_booked_period['booked_request_count'])
cafe_q3_monthly_denominator_total = int(
    cafe_q3_month_totals['month_total_booked_requests'].sum()
)
cafe_q3_period['request_share_pct'] = np.where(
    cafe_q3_booked_request_total > 0,
    (100 * cafe_q3_period['request_count'] / cafe_q3_booked_request_total).round(1),
    np.nan,
)
cafe_q3_period['report_order'] = cafe_q3_period['criminality'].map({name: i for i, name in enumerate(cafe_q3_categories)})
cafe_q3_period = cafe_q3_period.sort_values('report_order').drop(columns='report_order').reset_index(drop=True)
if int(cafe_q3_period['request_count'].sum()) != cafe_q3_booked_request_total:
    raise RuntimeError('Question 3 criminality categories do not reconcile to the direct booked-request total.')
if cafe_q3_monthly_denominator_total != cafe_q3_booked_request_total:
    raise RuntimeError('Question 3 monthly booked-request denominators do not reconcile to the direct booked-request total.')
fmt_table(cafe_q3_period, title='Criminality Classifications Among Oakland County Jail Requests Recorded as Booked')
display(cafe_q3_monthly.head(12))


# %%
# Stacked monthly bars show the composition of ICE-recorded criminality classifications.
cafe_q3_plot = cafe_q3_monthly.pivot(index='month', columns='criminality', values='request_count').reindex(
    index=cafe_months, columns=cafe_q3_categories, fill_value=0
)
q3_colors = ['#7b2cbf', '#f28e2b', '#4e79a7', '#9e9e9e']
fig, ax = plt.subplots(figsize=(11, 5.5))
cafe_q3_plot.plot(kind='bar', stacked=True, ax=ax, color=q3_colors, width=0.82)
ax.set_title('Criminality classifications among Oakland County Jail detainers recorded as booked')
ax.set_xlabel('Detainer preparation month')
ax.set_ylabel('Retained detainer requests')
ax.set_xticklabels([date.strftime('%b\n%Y') for date in cafe_q3_plot.index], rotation=0)
ax.legend(title='ICE-recorded criminality', bbox_to_anchor=(1.02, 1), loc='upper left')
ax.grid(True, axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(CAFE_Q3_FIGURE_PATH, dpi=180, bbox_inches='tight')
plt.show()
print(f'Wrote {CAFE_Q3_FIGURE_PATH}')

# %% [markdown] tags=["markdown-template:cafe-question-3", "report_internal"]
# ## 3. What criminality classifications are recorded for honored detainers?
#
# Among the **{cafe_q3_booked_requests:,} retained requests** that ICE recorded as `Booked into Detention`, the source records the criminality classifications shown below. These are classifications ICE recorded when preparing the detainer; they are not an independent legal finding made by this analysis.
#
# {cafe_q3_table_markdown}
#
# The stacked bar chart shows how the recorded composition changes by detainer preparation month. The data sheet `oakland_detainer_requests` contains the preparation date and month, exact source criminality label, `criminality_group`, and lift reason for every request. `Missing / Unknown` combines blank values and values outside the three documented source labels so that unclassified records remain in the denominator. In total, **{cafe_q3_unknown_requests:,} booked requests ({cafe_q3_unknown_share_pct:.1f}%)** have no recognized criminality classification in this analysis.
#
# ![Monthly criminality classifications among honored detainers](oakland_honored_detainers_criminality_by_month.png)
#
# The chart and counts describe recorded classifications among requests with a recorded booked outcome. They do not establish why a request was honored, whether the underlying charge led to detention, or a causal relationship between criminality and the outcome.
#
# **Check this answer in the data sheets.** Filter `oakland_detainer_requests` to `detainer_lift_reason = Booked into Detention`. Group by `detainer_prepare_month` and `criminality_group` and count `request_id` to reproduce the stacked bars. For the period table, group by `criminality_group` and divide each request count by all requests remaining after the booked-outcome filter. Use the unmodified `detainer_prepared_criminality` to inspect what was grouped as missing or unknown.

# %%
# Add the completed Question 3 narrative to the ordered report map.
cafe_q3_booked_requests = cafe_q3_booked_request_total
cafe_q3_unknown_requests = int(cafe_q3_period.loc[cafe_q3_period['criminality'].eq('Missing / Unknown'), 'request_count'].sum())
cafe_q3_table = cafe_q3_period.rename(columns={
    'criminality': 'Criminality classification',
    'request_count': 'Booked requests',
    'identified_people': 'Identified people',
    'requests_missing_person_id': 'Requests missing person ID',
    'request_share_pct': 'Share of booked requests',
}).copy()
cafe_q3_table['Share of booked requests'] = cafe_q3_table['Share of booked requests'].map(lambda value: f'{value:.1f}%')
cafe_q3_headers = list(cafe_q3_table.columns)
cafe_q3_table_lines = [
    '| ' + ' | '.join(cafe_q3_headers) + ' |',
    '| ' + ' | '.join(['---'] * len(cafe_q3_headers)) + ' |',
]
for row in cafe_q3_table.itertuples(index=False, name=None):
    cafe_q3_table_lines.append('| ' + ' | '.join(str(value) for value in row) + ' |')
cafe_q3_table_markdown = '\n'.join(cafe_q3_table_lines)
cafe_q3_unknown_share_pct = 100 * cafe_q3_unknown_requests / cafe_q3_booked_requests
cafe_report_sections['question_3'] = render_markdown_template('cafe-question-3', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
print(cafe_report_sections['question_3'])

# %%
# Question 4: build the Oakland County arrest cohort and explicit local-jail evidence fields.
# The city-based cohort is the established Oakland methodology. Local-jail evidence
# is a separate, conservative label based on recorded landmark/method fields.
cafe_q4_arrests = oakland_arrests.loc[
    pd.to_datetime(oakland_arrests["apprehension_date"], errors="coerce").between(
        CAFE_START_DATE, CAFE_END_DATE, inclusive="both"
    )
].copy()
if cafe_q4_arrests.empty:
    raise RuntimeError("No accepted Oakland County arrest records are available in the CAFE reporting window.")

cafe_q4_arrests["arrest_date"] = pd.to_datetime(cafe_q4_arrests["apprehension_date"], errors="coerce")
cafe_q4_arrests["month"] = cafe_q4_arrests["arrest_date"].dt.to_period("M").dt.to_timestamp()
cafe_q4_arrests["arrest_landmark"] = cafe_q4_arrests["event_landmark"].fillna("").astype(str).str.strip()
cafe_q4_arrests["arrest_city"] = cafe_q4_arrests["apprehension_city_common_case"].fillna(
    cafe_q4_arrests["apprehension_city_original"]
).fillna("").astype(str).str.strip()
cafe_q4_arrests["arrest_method"] = cafe_q4_arrests["apprehension_method_simple"].fillna(
    cafe_q4_arrests["apprehension_method"]
).fillna("Missing / Unspecified").astype(str).str.strip()
_landmark_upper = cafe_q4_arrests["arrest_landmark"].str.upper()
_method_upper = cafe_q4_arrests["arrest_method"].str.upper()
# A named jail/correctional/detention landmark is the strongest available
# local-jail indicator. CAP Local Incarceration is retained as method evidence.
cafe_q4_arrests["local_jail_evidence"] = np.select(
    [
        _landmark_upper.str.contains(r"JAIL|DETENTION|CORRECTIONAL", regex=True, na=False),
        _method_upper.eq("CUSTODIAL ARREST") & _method_upper.str.contains("INCARCERATION", na=False),
        _method_upper.eq("CAP LOCAL INCARCERATION"),
    ],
    ["named_local_jail_or_detention_landmark", "custodial_incarceration_method", "cap_local_incarceration_method"],
    default="no_explicit_local_jail_evidence",
)
cafe_q4_arrests["local_jail_record"] = cafe_q4_arrests["local_jail_evidence"].ne("no_explicit_local_jail_evidence")

print(f"CAFE Q4 accepted Oakland County arrest records: {len(cafe_q4_arrests):,}")
print(f"CAFE Q4 identified people: {cafe_q4_arrests.unique_identifier.nunique():,}")
print(f"Records with explicit local-jail evidence: {int(cafe_q4_arrests.local_jail_record.sum()):,}")


# %%
# Link Oakland County Jail detainer requests by person identifier and classify
# the recorded preparation date relative to each arrest date.
cafe_q4_detainers = query(f"""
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
cafe_q4_detainers["detainer_date"] = pd.to_datetime(cafe_q4_detainers["detainer_prepare_date"], errors="coerce")
cafe_q4_detainers = cafe_q4_detainers.loc[cafe_q4_detainers["detainer_date"].notna()].copy()

# Build one compact arrest-level row. Multiple detainers for one person are
# retained as candidate counts and summarized; they are not silently exploded.
_detainers_by_person = {pid: group.sort_values(["detainer_date", "detainer_row_original"], na_position="last")
                        for pid, group in cafe_q4_detainers.groupby("unique_identifier", dropna=True)}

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

cafe_q4_arrests = pd.concat([cafe_q4_arrests, cafe_q4_arrests.apply(_q4_detainer_link, axis=1)], axis=1)
cafe_q4_arrests["detainer_booked_outcome"] = np.where(
    cafe_q4_arrests["detainer_booked_into_detention"], "Booked into Detention", "Not recorded as booked"
)
print(cafe_q4_arrests["detainer_date_relationship"].value_counts(dropna=False).to_string())


# %%
# Question 4 monthly and breakdown data sheets.
cafe_q4_monthly = (cafe_q4_arrests.groupby("month", as_index=False)
    .agg(
        arrest_records=("unique_identifier", "size"),
        identified_people=("unique_identifier", "nunique"),
        local_jail_evidence_records=("local_jail_record", "sum"),
    ))
# Distinct-person counts must be computed with the same row-level filter, not
# by summing monthly distinct values.
cafe_q4_monthly["local_jail_evidence_people"] = [
    cafe_q4_arrests.loc[cafe_q4_arrests["month"].eq(month) & cafe_q4_arrests["local_jail_record"], "unique_identifier"].nunique()
    for month in cafe_q4_monthly["month"]
]
for status, column in [
    ("matched one detainer", "detainer_matched_records"),
    ("ambiguous multiple detainers", "detainer_ambiguous_records"),
    ("no matching detainer", "detainer_no_match_records"),
]:
    cafe_q4_monthly[column] = [
        int((cafe_q4_arrests.loc[cafe_q4_arrests["month"].eq(month), "detainer_match_status"] == status).sum())
        for month in cafe_q4_monthly["month"]
    ]
for relation, column in [
    ("detainer before arrest", "detainer_before_arrest_records"),
    ("detainer same date as arrest", "detainer_same_date_records"),
    ("detainer after arrest", "detainer_after_arrest_records"),
    ("ambiguous", "detainer_ambiguous_date_records"),
    ("no matching detainer", "detainer_no_match_date_records"),
]:
    cafe_q4_monthly[column] = [
        int((cafe_q4_arrests.loc[cafe_q4_arrests["month"].eq(month), "detainer_date_relationship"] == relation).sum())
        for month in cafe_q4_monthly["month"]
    ]
cafe_q4_monthly["month"] = cafe_q4_monthly["month"].dt.strftime("%Y-%m-%d")

cafe_q4_locations = (cafe_q4_arrests.assign(location=cafe_q4_arrests["arrest_landmark"].replace("", "Missing / Unspecified"))
    .groupby(["location", "local_jail_evidence"], as_index=False)
    .agg(arrest_records=("unique_identifier", "size"), identified_people=("unique_identifier", "nunique"))
    .sort_values("arrest_records", ascending=False))
cafe_q4_methods = (cafe_q4_arrests.assign(method=cafe_q4_arrests["arrest_method"].replace("", "Missing / Unspecified"))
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
q4_detail = cafe_q4_arrests[[c for c in q4_detail_columns if c in cafe_q4_arrests.columns]].copy()


# %%
# Question 4 visualization: monthly Oakland County arrest-record count.
# The local-jail subset is reserved for Question 5.
_cafe_q4_plot = cafe_q4_monthly.copy()
_cafe_q4_plot["month"] = pd.to_datetime(_cafe_q4_plot["month"])
fig, ax = plt.subplots(figsize=(12, 5.5))
x = np.arange(len(_cafe_q4_plot))
ax.bar(x, _cafe_q4_plot["arrest_records"], color="#315A7D", width=0.72)
ax.set_title("Oakland County ICE arrest records by month")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.set_xticks(x)
ax.set_xticklabels([month.strftime("%b\n%Y") for month in _cafe_q4_plot["month"]], rotation=0)
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(CAFE_Q4_FIGURE_PATH, dpi=180, bbox_inches="tight")
plt.show()
print(f"Wrote {CAFE_Q4_FIGURE_PATH}")

# Keep the local-jail comparison chart as a Question 5 handoff artifact.
fig, ax = plt.subplots(figsize=(12, 5.5))
ax.bar(x, _cafe_q4_plot["local_jail_evidence_records"], color="#D89B4A", width=0.72)
ax.set_title("ICE arrest records with explicit local-jail evidence by month")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.set_xticks(x)
ax.set_xticklabels([month.strftime("%b\n%Y") for month in _cafe_q4_plot["month"]], rotation=0)
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(CAFE_Q5_FIGURE_PATH, dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"Wrote {CAFE_Q5_FIGURE_PATH}")

# %% [markdown] tags=["markdown-template:cafe-question-4", "report_internal"]
# ## 4. How many ICE arrests are recorded in Oakland County, and how does this compare with CAFE's count?
#
# From {CAFE_START_DATE:%B %-d, %Y} through {CAFE_END_DATE:%B %-d, %Y}, the established Oakland County city-based cohort contains **{cafe_q4_records:,} arrest records involving {cafe_q4_people:,} identified people**. These are ICE arrest records whose normalized apprehension city was assigned to Oakland County by the reviewed place-to-county method. The data sheet `oakland_arrests` gives one row per retained arrest, including the arrest date and month, normalized city, county classification, and person identifier.
#
# The cohort contains **{cafe_q4_local_records:,} records involving {cafe_q4_local_people:,} identified people with explicit local-jail evidence** in the recorded landmark or apprehension method. A named jail, detention, or correctional landmark is the strongest available indicator; missing or generic landmarks do not establish a jail setting. The same `oakland_arrests` data sheet retains the recorded landmark, apprehension method, and local-jail classification.
#
# For the same arrest cohort, {cafe_q4_no_match:,} arrest records have no matching retained Oakland County Jail detainer by person identifier. The matched and ambiguous records are classified in the detail data sheet by detainer date relative to the arrest: before, same date, after, or ambiguous when multiple detainer candidates exist. **{cafe_q4_booked_match:,} arrest records have at least one matched detainer whose ICE-recorded lift reason includes `Booked into Detention`.** These are observed overlaps in administrative records, not evidence that the detainer caused the arrest or that a county action enabled it.
#
# ### 2026 sanity check
#
# From January 1, 2026 through {CAFE_END_DATE:%B %-d, %Y}, the cohort contains **{cafe_q4_2026_records:,} arrest records involving {cafe_q4_2026_people:,} identified people**. These figures are in the same general range as CAFE's approximate **609** Oakland County count. This is a **rough sanity check**, not an exact reconciliation: arrest records count events, while identified people count individuals. The comparison is meaningful only after checking the date range, Oakland place-to-county assignment, ambiguous-city exclusions, duplicate exclusions, and unresolved or missing geography.
#
# The monthly figure shows the full Oakland County arrest-record count.
#
# ![Oakland County ICE arrest records by month](oakland_county_arrests_by_month.png)
#
# The `oakland_arrests` data sheet preserves the arrest date, normalized city, original landmark, method, person identifier, source coordinates, duplicate flag, detainer candidate count, detainer dates, and recorded lift reasons.
#
# **Check this answer in the data sheets.** In `oakland_arrests`, count `arrest_id` by `apprehension_month` to reproduce the monthly chart. Filter `apprehension_date` to 2026 and count distinct nonblank `unique_identifier` values for the people comparison. Filter `any_detainer_booked_into_detention` to true for the booked-detainer overlap. To inspect candidate matches, use `oakland_arrest_detainer_matches`, which contains both events' dates and source fields; count distinct `arrest_id` because one arrest can have several candidate requests.

# %%
# Record the completed Question 4 narrative.
cafe_q4_records = len(cafe_q4_arrests)
cafe_q4_people = cafe_q4_arrests["unique_identifier"].nunique()
cafe_q4_local_records = int(cafe_q4_arrests["local_jail_record"].sum())
cafe_q4_local_people = cafe_q4_arrests.loc[cafe_q4_arrests["local_jail_record"], "unique_identifier"].nunique()
cafe_q4_no_match = int(cafe_q4_arrests["detainer_match_status"].eq("no matching detainer").sum())
cafe_q4_booked_match = int(cafe_q4_arrests["detainer_booked_into_detention"].sum())
cafe_q4_2026 = cafe_q4_arrests.loc[cafe_q4_arrests["arrest_date"].dt.year.eq(2026)].copy()
cafe_q4_2026_records = len(cafe_q4_2026)
cafe_q4_2026_people = cafe_q4_2026["unique_identifier"].nunique()
cafe_q4_relation_table = (cafe_q4_arrests["detainer_date_relationship"].value_counts()
                          .rename_axis("Date relationship").rename("Arrest records").to_frame())
cafe_q4_location_preview = cafe_q4_locations.head(10).to_string(index=False)
cafe_q4_method_preview = cafe_q4_methods.to_string(index=False)
cafe_report_sections['question_4'] = render_markdown_template('cafe-question-4', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
print(cafe_report_sections["question_4"])


# %% [markdown]
# #### 4. How many ICE arrests are recorded in Oakland County, and how does this compare with CAFE's count?
#
# This is a rough consistency check against the approximate 2026 Oakland County count.

# %% [markdown]
# #### 5. What ICE arrests are recorded in local jails?
#
# This question focuses on the Oakland County Jail signal within the county-wide Oakland arrest cohort. It separates records with a named Oakland County Jail landmark, the one other named jail in the cohort, other `Custodial Arrest` records, and records with no explicit local-jail reference. The last category does not mean a street arrest; it means the recorded fields do not identify a jail under these rules.

# %%
# Question 5: classify the Oakland County arrest cohort around Oakland County Jail.
cafe_q5_source = cafe_q4_arrests.copy()
_landmark = cafe_q5_source["arrest_landmark"].fillna("").astype(str).str.upper()
_method = cafe_q5_source["arrest_method"].fillna("").astype(str).str.upper()

cafe_q5_source["q5_jail_group"] = np.select(
    [
        _landmark.str.contains("OAKLAND COUNTY JAIL", na=False),
        _landmark.str.contains("WAYNE COUNTY JAIL", na=False),
        _method.eq("CUSTODIAL ARREST"),
    ],
    [
        "Oakland County Jail",
        "Other named jail",
        "Other Custodial Arrest",
    ],
    default="No explicit local-jail reference",
)

cafe_q5_group_order = [
    "Oakland County Jail",
    "Other named jail",
    "Other Custodial Arrest",
    "No explicit local-jail reference",
]
cafe_q5_rows = []
for month in cafe_months:
    month_rows = cafe_q5_source.loc[cafe_q5_source["month"].eq(month)]
    for group in cafe_q5_group_order:
        group_rows = month_rows.loc[month_rows["q5_jail_group"].eq(group)]
        cafe_q5_rows.append({
            "month": month,
            "q5_jail_group": group,
            "arrest_records": int(len(group_rows)),
            "identified_people": int(group_rows["unique_identifier"].nunique()),
        })
cafe_q5_long = pd.DataFrame(cafe_q5_rows)
cafe_q5_monthly = cafe_q5_long.pivot(index="month", columns="q5_jail_group", values=["arrest_records", "identified_people"]).fillna(0)
cafe_q5_monthly.columns = [f"{metric}_{group.lower().replace(' ', '_').replace('-', '_')}" for metric, group in cafe_q5_monthly.columns]
cafe_q5_monthly = cafe_q5_monthly.reset_index()
cafe_q5_monthly["total_arrest_records"] = cafe_q5_monthly[[f"arrest_records_{g.lower().replace(' ', '_').replace('-', '_')}" for g in cafe_q5_group_order]].sum(axis=1).astype(int)
cafe_q5_monthly["total_identified_people"] = [
    int(cafe_q5_source.loc[cafe_q5_source["month"].eq(month), "unique_identifier"].nunique())
    for month in cafe_q5_monthly["month"]
]
cafe_q5_monthly["oakland_county_jail_share_pct"] = (
    100 * cafe_q5_monthly["arrest_records_oakland_county_jail"]
    / cafe_q5_monthly["total_arrest_records"].replace(0, np.nan)
).round(1)

# Each monthly category must reconcile to the full Oakland County cohort.
_category_cols = [f"arrest_records_{g.lower().replace(' ', '_').replace('-', '_')}" for g in cafe_q5_group_order]
if not (cafe_q5_monthly["total_arrest_records"] == cafe_q5_monthly[_category_cols].sum(axis=1)).all():
    raise RuntimeError("Question 5 jail categories do not reconcile to the monthly arrest cohort.")
fmt_table(cafe_q5_monthly, title="Oakland County ICE Arrest Records by Jail Evidence Category")


# %%
# Question 5 visualization: monthly arrest records by jail evidence category.
_cafe_q5_plot = cafe_q5_monthly.copy()
_cafe_q5_plot["month"] = pd.to_datetime(_cafe_q5_plot["month"])
x = np.arange(len(_cafe_q5_plot))
fig, ax = plt.subplots(figsize=(12, 5.5))
bottom = np.zeros(len(_cafe_q5_plot))
_q5_colors = {
    "Oakland County Jail": "#D89B4A",
    "Other named jail": "#8B5E83",
    "Other Custodial Arrest": "#5A8F9E",
    "No explicit local-jail reference": "#B8C4CE",
}
for group in cafe_q5_group_order:
    column = f"arrest_records_{group.lower().replace(' ', '_').replace('-', '_')}"
    values = _cafe_q5_plot[column].to_numpy()
    ax.bar(x, values, bottom=bottom, color=_q5_colors[group], width=0.72, label=group)
    bottom += values
ax.set_title("Oakland County ICE arrest records by jail evidence category")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.set_xticks(x)
ax.set_xticklabels([month.strftime("%b\n%Y") for month in _cafe_q5_plot["month"]])
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.grid(True, axis="y", alpha=0.3)
ax.legend(loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig(CAFE_Q5_FIGURE_PATH, dpi=180, bbox_inches="tight")
plt.show()
print(f"Wrote {CAFE_Q5_FIGURE_PATH}")

# %% [markdown] tags=["markdown-template:cafe-question-5", "report_internal"]
# ## 5. What ICE arrests are recorded in local jails?
#
# From {CAFE_START_DATE:%B %-d, %Y} through {CAFE_END_DATE:%B %-d, %Y}, the Oakland County arrest cohort contains **{cafe_q5_records:,} arrest records involving {cafe_q5_people:,} identified people**. **{cafe_q5_oakland_records:,} records ({cafe_q5_oakland_share:.1f}%) involving {cafe_q5_oakland_people:,} identified people explicitly name Oakland County Jail** in the recorded arrest landmark.
#
# The remaining records are separated into **{cafe_q5_other_named_records:,} other named-jail record** (Wayne County Jail), **{cafe_q5_custodial_records:,} other `Custodial Arrest` records**, and **{cafe_q5_no_reference_records:,} records with no explicit local-jail reference**. The last category does not mean the arrest occurred on the street; it means the recorded landmark and method do not identify a jail under this conservative classification.
#
# ![Oakland County ICE arrest records by jail evidence category](oakland_local_jail_arrests_by_month.png)
#
# The data sheet `oakland_arrests` contains the monthly arrest fields, all four jail-evidence categories, the underlying landmark, method, city, person identifier, and source fields for manual review.
#
# This is a documented classification of ICE-recorded arrest fields. It does not establish who requested, authorized, or caused an arrest, and `Custodial Arrest` does not identify a specific facility.
#
# **Check this answer in the data sheets.** In `oakland_arrests`, group by `apprehension_month` and `arrest_setting` and count `arrest_id` to reproduce the stacked chart. Filter `arrest_setting` to `Oakland County Jail` to examine that jail; keep `Other named jail` separate. Review `event_landmark` and `apprehension_method` to check the classification.

# %%
# Record the completed Question 5 narrative.
cafe_q5_records = int(cafe_q5_monthly["total_arrest_records"].sum())
cafe_q5_people = cafe_q5_source["unique_identifier"].nunique()
cafe_q5_oakland_records = int(cafe_q5_source["q5_jail_group"].eq("Oakland County Jail").sum())
cafe_q5_oakland_people = cafe_q5_source.loc[cafe_q5_source["q5_jail_group"].eq("Oakland County Jail"), "unique_identifier"].nunique()
cafe_q5_other_named_records = int(cafe_q5_source["q5_jail_group"].eq("Other named jail").sum())
cafe_q5_custodial_records = int(cafe_q5_source["q5_jail_group"].eq("Other Custodial Arrest").sum())
cafe_q5_no_reference_records = int(cafe_q5_source["q5_jail_group"].eq("No explicit local-jail reference").sum())
cafe_q5_oakland_share = 100 * cafe_q5_oakland_records / cafe_q5_records if cafe_q5_records else float("nan")
cafe_report_sections['question_5'] = render_markdown_template('cafe-question-5', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
print(cafe_report_sections["question_5"])

# %% [markdown]
# #### 6. What recorded journeys follow Oakland County arrests and detainers?
#
# This journey view follows each accepted Oakland County arrest from its most-specific recorded starting location through up to three later ICE detention stays and a final recorded outcome. Oakland County Jail detainer-linked arrests and Oakland County Jail arrests without a matched detainer are separate starting categories; other journeys begin at the normalized arrest city. The diagram shows recorded sequences and associations, not causation.

# %%
# Question 6: build one journey per accepted Oakland County arrest.
# Multiple arrests for the same person remain multiple journeys.
cafe_q6_arrests = cafe_q4_arrests.copy().reset_index(drop=True)
# Reuse the exact stable journey IDs created by get_arrest_journeys.
_q6_journey_id_by_source = (
    oakland_journeys[["journey_id", "person_id", "file_original_arrest", "sheet_original_arrest", "row_original_arrest"]]
    .drop_duplicates()
    .set_index(["person_id", "file_original_arrest", "sheet_original_arrest", "row_original_arrest"])["journey_id"]
    .to_dict()
)
cafe_q6_arrests["journey_id"] = [
    _q6_journey_id_by_source.get((r.unique_identifier, r.file_original, r.sheet_original, r.row_original))
    for r in cafe_q6_arrests.itertuples(index=False)
]
cafe_q6_arrests = cafe_q6_arrests.loc[cafe_q6_arrests["journey_id"].notna()].copy()
if cafe_q6_arrests.empty:
    raise RuntimeError("No CAFE Question 6 arrests matched the established Oakland journey IDs.")
_landmark = cafe_q6_arrests["arrest_landmark"].fillna("").astype(str).str.upper()
_city = cafe_q6_arrests["arrest_city"].fillna("").astype(str).str.strip()
_detainer = pd.to_numeric(cafe_q6_arrests["detainer_candidate_count"], errors="coerce").fillna(0).gt(0)
cafe_q6_arrests["start_location"] = np.select(
    [_detainer, _landmark.str.contains("OAKLAND COUNTY JAIL", na=False), _city.ne("")],
    ["Oakland County Jail — Detainer", "Oakland County Jail — No Detainer", _city],
    default="Unknown",
)
# Keep the raw mutually exclusive location in the data sheet, but group the
# long tail of city labels in the figure so the entry column remains readable.
_special_start_locations = {"Oakland County Jail — Detainer", "Oakland County Jail — No Detainer", "Unknown"}
_city_start_counts = cafe_q6_arrests.loc[
    ~cafe_q6_arrests["start_location"].isin(_special_start_locations), "start_location"
].value_counts()
_cafe_q6_top_start_cities = set(_city_start_counts.head(8).index)
cafe_q6_arrests["start_location_display"] = cafe_q6_arrests["start_location"].where(
    cafe_q6_arrests["start_location"].isin(_special_start_locations)
    | cafe_q6_arrests["start_location"].isin(_cafe_q6_top_start_cities),
    "Other",
)
# Pontiac is the city associated with Oakland County Jail; label the
# city-only entries explicitly so they are not mistaken for jail records.
cafe_q6_arrests.loc[cafe_q6_arrests["start_location_display"].eq("Pontiac"), "start_location_display"] = "Pontiac (Non-Jail)"

# The canonical linked-stint table is the only journey source for both the
# data sheets and the figure. Preserve ungrouped facility identities here.
_cafe_q6_ids = set(cafe_q6_arrests['journey_id'])
cafe_q6_canonical_journeys = oakland_journeys.loc[
    oakland_journeys['journey_id'].isin(_cafe_q6_ids)
].copy()
if cafe_q6_canonical_journeys.loc[cafe_q6_canonical_journeys.stop_order.eq(0), 'journey_id'].nunique() != len(cafe_q6_arrests):
    raise RuntimeError('Canonical journey cohort does not reconcile to the accepted journey arrests.')
cafe_q6_journeys = cafe_q6_arrests.copy()
print(f'Question 6 canonical arrest journeys: {len(cafe_q6_journeys):,}')


# %%
# Question 6 Sankey: use the same linked-stint journey structure as the Oakland Sankey.
from collections import defaultdict
from textwrap import fill
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle

# Restrict the established long-form journey table to the CAFE arrest cohort.
# This retains every linked detention stint and the shared endpoint logic.
_cafe_q6_ids = set(cafe_q6_arrests["journey_id"].dropna())
cafe_q6_chart_journeys = cafe_q6_canonical_journeys.copy()
if cafe_q6_chart_journeys.empty:
    raise RuntimeError("No established Oakland journeys matched the CAFE Question 6 arrest cohort.")

# Replace the apprehension labels and explicitly group the long tail before
# summarizing. This keeps both Oakland County Jail categories visible even when
# one falls below the ordinary top-five cutoff.
_q6_start_by_journey = cafe_q6_arrests.set_index("journey_id")["start_location_display"].to_dict()
_q6_apprehensions = cafe_q6_chart_journeys["event_type"].eq("apprehension")
cafe_q6_chart_journeys.loc[_q6_apprehensions, "location"] = cafe_q6_chart_journeys.loc[_q6_apprehensions, "journey_id"].map(_q6_start_by_journey)
cafe_q6_chart_journeys.loc[_q6_apprehensions, "facility_code"] = None

_q6_special_entries = {"Oakland County Jail — Detainer", "Oakland County Jail — No Detainer", "Unknown"}
_q6_top_cities = set(cafe_q6_arrests.loc[~cafe_q6_arrests["start_location"].isin(_q6_special_entries), "start_location"].value_counts().head(8).index)
for idx in cafe_q6_chart_journeys.index[_q6_apprehensions]:
    value = cafe_q6_chart_journeys.at[idx, "location"]
    if value in _q6_special_entries:
        label = value if value == "Unknown" else f"{value} (MI)"
    elif value.removesuffix(" (Non-Jail)") in _q6_top_cities:
        label = f"{value} (MI)"
    else:
        label = "Other (MI)"
    cafe_q6_chart_journeys.at[idx, "location"] = label

_q6_detentions = cafe_q6_chart_journeys["event_type"].eq("detention")
_q6_detention_rows = cafe_q6_chart_journeys.loc[_q6_detentions].copy()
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
        cafe_q6_chart_journeys.at[idx, "location"] = f"{row.location} ({state_label})"
    else:
        cafe_q6_chart_journeys.at[idx, "location"] = f"Other ({state_label})"
        cafe_q6_chart_journeys.at[idx, "facility_code"] = None

# The labels above already perform the desired grouping; a high helper cutoff
# prevents it from replacing those explicit Other (MI)/(Out-of-State) labels.
cafe_q6_flows = summarize_journey_flows(cafe_q6_chart_journeys, max_stops=3, top_n=100)

# Preserve the exact figure stages, including endpoints at each stage, for
# independent spreadsheet reconstruction of every Sankey band.
from deportation.cafe_tables import canonical_journey_labels
cafe_q6_stage_labels = canonical_journey_labels(cafe_q6_chart_journeys, cafe_q6_flows)


node_info, incoming, outgoing = {}, defaultdict(int), defaultdict(int)
for edge in cafe_q6_flows.itertuples(index=False):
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
total = cafe_q6_chart_journeys.loc[cafe_q6_chart_journeys.stop_order.eq(0), "journey_id"].nunique()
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
for edge in cafe_q6_flows.itertuples(index=False):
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
fig.suptitle("Oakland County arrest-to-ICE-detention journeys", fontsize=18, x=.06, ha="left")
fig.text(.06, .015, "Width = arrest journeys. This uses the same linked-stint journey structure as the Oakland Sankey. Oakland County Jail entry categories take priority; less-common locations are grouped as Other. Gray nodes are recorded outcomes. A recorded sequence is not proof of causation.", fontsize=11)
fig.subplots_adjust(left=.05, right=.99, top=.89, bottom=.09)
fig.savefig(CAFE_Q6_JOURNEY_FIGURE_PATH, dpi=180, bbox_inches="tight")
plt.show()
print(f"Question 6 linked-stint journeys: {total:,}")
print(f"Wrote {CAFE_Q6_JOURNEY_FIGURE_PATH}")


# %% [markdown] tags=["markdown-template:cafe-question-6", "report_internal"]
# ## 6. What recorded journeys follow Oakland County arrests and detainers?
#
# The journey table contains **{cafe_q6_journey_records:,} arrest journeys involving {cafe_q6_people:,} identified people**. Each arrest remains a separate journey, even when the same person appears more than once. **{cafe_q6_detainer:,} journeys** begin with a matched Oakland County Jail detainer; other journeys begin with the most-specific available arrest location, usually a normalized city. The figure keeps both Oakland County Jail entry categories visible, labels locations with their states, shows the leading Michigan cities separately, and groups remaining locations as `Other (MI)` or `Other (Out-of-State)`.
#
# The Sankey follows up to three later linked ICE detention stints, using the same journey structure as the Oakland Sankey, and then a final recorded disposition. Exits appear in the first stage where a journey ends, so shorter journeys do not create empty later-stage space. **{cafe_q6_stay1:,} journeys** have at least one qualifying ICE stay after the arrest. The leading facilities remain visible and less-common facilities are grouped by state; journeys with fewer stays move directly to their final outcome.
#
# ![Oakland County arrest-to-ICE-detention journeys](oakland_arrest_detention_journeys_sankey.png)
#
# The data sheet `oakland_arrests` contains one row per accepted arrest journey, including the starting location, detainer relationship, canonical journey location labels, and terminal outcome. The data sheet `oakland_detention_stints` contains the linked facility stints and transfers. Outcomes use a combined hierarchy: a recorded departure, an open detention record, a recorded release or transfer, and `Unknown` when the available fields do not support a clearer label. These are observed administrative sequences, not proof that a detainer or local agency caused a later arrest, detention, transfer, or departure.
#
# **Check this answer in the data sheets.** Filter `oakland_arrests` to `journey_status = Included`. Count `journey_id` by `entry_location` to check the first column. For any band, group adjacent pairs among `entry_location`, `stint_1_location`, `stint_2_location`, `stint_3_location`, and `remaining_location`, then count `journey_id`, excluding blank labels. Use `oakland_detention_stints` for an ungrouped facility view: filter to one `stint_order` and count `journey_id` by `detention_facility` and `state`, or follow one journey across orders. Counting stint rows counts facility visits, not arrests or unique people.

# %%
# Add the completed Question 6 journey narrative.
cafe_q6_people = cafe_q6_journeys["unique_identifier"].dropna().nunique()
cafe_q6_stay1 = cafe_q6_chart_journeys.loc[
    cafe_q6_chart_journeys["event_type"].eq("detention") & cafe_q6_chart_journeys["stop_order"].eq(1), "journey_id"
].nunique()
cafe_q6_detainer = cafe_q6_journeys["start_location"].eq("Oakland County Jail — Detainer").sum()
cafe_q6_journey_records = len(cafe_q6_journeys)
cafe_q6_report = render_markdown_template('cafe-question-6', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
cafe_report_sections["question_6"] = cafe_q6_report
print(cafe_q6_report)

# %%
# Four self-contained event tables support the complete CAFE report.
from deportation.cafe_tables import (
    build_detainer_requests, build_arrests, build_stints, build_matches,
)
# Keep all available dates for candidate matching; restrict requests only when
# building the reporting-window request sheet. Missing person IDs remain there.
cafe_handoff_detainers = query("""
    SELECT * FROM detainers
    WHERE detention_facility_code = 'OAKLAMI'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
""", con=con)
# Table-specific metadata lives here, beside the CAFE handoff calculations.

# The reusable Table/Column implementation remains in deportation.table_metadata; these

# definitions are the analyst-facing contract for each exported data sheet.

from deportation.table_metadata import Column, Table

cafe_handoff_table_specs = OrderedDict()

cafe_handoff_table_specs['oakland_detainer_requests'] = Table(
    'oakland_detainer_requests',
    'One row per retained Oakland County Jail detainer request.',
)

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'include_in_analysis',
    'Whether the request passed the analysis selection and duplicate rules.',
    'Set to True after retaining the source row and excluding source-marked duplicates.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'request_id',
    'Stable identifier for one detainer request row.',
    'Derived from the source coordinates in file_original, sheet_original, and row_original.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'unique_identifier',
    'DeportationData person identifier, when the source provides one.',
    'Copied from DeportationData field unique_identifier; blank values remain blank and are not counted as identified people.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'detainer_prepare_date',
    'Date ICE recorded preparing the detainer request.',
    'Copied from DeportationData field detainer_prepare_date.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'detainer_prepare_month',
    'Calendar month in which ICE recorded preparing the request.',
    'Derived from DeportationData field detainer_prepare_date by extracting year and month.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'detainer_lift_reason',
    'Exact disposition or lift reason recorded by ICE for the request.',
    'Copied from DeportationData field detainer_lift_reason; retain this field when using disposition_group.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'detainer_prepared_criminality',
    'Criminality classification recorded when ICE prepared the detainer.',
    'Copied from DeportationData field detainer_prepared_criminality; the numeric prefixes are source labels, not scores.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'detainer_type',
    'Type of detainer request recorded by ICE.',
    'Copied from DeportationData field detainer_type.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'detention_facility',
    'Facility name associated with the detainer record.',
    'Copied from DeportationData field detention_facility.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'detention_facility_code',
    'Source code identifying the detention facility or agency.',
    'Copied from DeportationData field detention_facility_code; Oakland County Jail is selected using its source code.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'facility_city',
    'City associated with the facility in the source record.',
    'Copied from DeportationData field facility_city.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'facility_state',
    'State associated with the facility in the source record.',
    'Copied from DeportationData field facility_state.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'conviction',
    'Source conviction information associated with the detainer record.',
    'Copied from DeportationData field conviction; it is separate from detainer_prepared_criminality.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'most_serious_conviction_charge',
    'Most serious conviction charge recorded in the source data.',
    'Copied from DeportationData field most_serious_conviction_charge.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'msc_charge_code',
    'Code for the most serious conviction charge.',
    'Copied from DeportationData field msc_charge_code; interpret with the applicable offense codebook.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'disposition_group',
    'Report grouping of the exact ICE-recorded disposition.',
    'Derived from detainer_lift_reason: Booked into Detention and Detainer Declined by LEA remain distinct; blank values become Missing / Unspecified and other categories become Other.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'criminality_group',
    'Report grouping of the source criminality classification.',
    'Derived from detainer_prepared_criminality; the three recognized source labels remain distinct and other or blank values become Missing / Unknown.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'duplicate_drop_row',
    'Source flag indicating that the row was marked for duplicate removal.',
    'Copied from DeportationData field duplicate_drop_row; rows marked true are excluded before export.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'file_original',
    'Original source file name or identifier.',
    'Copied from DeportationData provenance field file_original.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'sheet_original',
    'Original source sheet name or identifier.',
    'Copied from DeportationData provenance field sheet_original.',
))

cafe_handoff_table_specs['oakland_detainer_requests'].add_column(Column(
    'row_original',
    'Original source row number or identifier.',
    'Copied from DeportationData provenance field row_original.',
))

cafe_handoff_table_specs['oakland_arrests'] = Table(
    'oakland_arrests',
    'One row per accepted Oakland County arrest record, with canonical journey labels when available.',
)

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'include_in_analysis',
    'Whether the arrest record passed the analysis selection and duplicate rules.',
    'Set to True after the Oakland County cohort and duplicate filters.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'arrest_id',
    'Stable identifier for one source arrest record.',
    'Derived from file_original, sheet_original, and row_original source coordinates.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'journey_id',
    'Identifier for the canonical arrest journey when source coordinates permit a journey.',
    'Copied from the linked-stint journey builder; blank for excluded journey rows.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'unique_identifier',
    'DeportationData person identifier.',
    'Copied from DeportationData field unique_identifier.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'apprehension_date',
    'Date ICE recorded the administrative arrest.',
    'Copied from DeportationData field apprehension_date.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'apprehension_month',
    'Calendar month of the recorded arrest.',
    'Derived from apprehension_date.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'apprehension_date_time',
    'Timestamp of the recorded arrest when available.',
    'Copied from DeportationData field apprehension_date_time.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'apprehension_city_common_case',
    'Normalized city recorded for the arrest.',
    'Copied from the normalized arrest-city field used for county matching.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'apprehension_city_original',
    'Original arrest city value.',
    'Copied from DeportationData field apprehension_city_original.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'apprehension_state_filled_in',
    'State used with the arrest city for geographic matching.',
    'Copied or filled from the source arrest geography.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'event_landmark',
    'Original landmark or place description recorded for the arrest.',
    'Copied from DeportationData field event_landmark.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'apprehension_method',
    'Original ICE method recorded for the arrest.',
    'Copied from DeportationData field apprehension_method.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'apprehension_method_simple',
    'Simplified presentation grouping of the arrest method.',
    'Derived from apprehension_method for readable summaries.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'apprehension_criminality',
    'Criminality classification recorded for the arrest.',
    'Copied from DeportationData field apprehension_criminality.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'arrest_setting',
    'Analysis classification of the recorded arrest setting.',
    'Derived from local-jail evidence and source arrest fields.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'county_status',
    'County-assignment status for the normalized arrest city.',
    'Derived from the city-to-county geographic matching.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'candidate_counties',
    'Candidate counties associated with the normalized arrest city.',
    'Derived from the geographic crosswalk and retained for ambiguity review.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'match_type',
    'Type of city-to-county match used for inclusion.',
    'Derived from the Oakland County place and alias lookup.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'detainer_timing_category',
    'Relative timing category for candidate detainer requests.',
    'Derived by comparing detainer preparation dates with apprehension_date; it does not establish causation.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'detainer_candidate_count',
    'Number of candidate detainer requests matched to this arrest person.',
    'Count of same-person candidate requests under the documented matching rule.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'any_detainer_booked_into_detention',
    'Whether any candidate request has the recorded Booked into Detention disposition.',
    'Derived from matched detainer_lift_reason values.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'detainer_lift_reasons',
    'Combined exact disposition values from candidate detainer requests.',
    'Aggregated from matched detainer_lift_reason values.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'detainer_first_date',
    'Earliest preparation date among candidate detainer requests.',
    'Derived from matched detainer_prepare_date values.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'detainer_last_date',
    'Latest preparation date among candidate detainer requests.',
    'Derived from matched detainer_prepare_date values.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'start_location',
    'Most specific recorded starting location used for the journey.',
    'Derived from Oakland County Jail evidence, normalized city, and Unknown fallback.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'journey_status',
    'Whether this arrest has a canonical journey record.',
    'Included requires person ID and source coordinates sufficient for the stable journey identifier.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'entry_location',
    'Entry node label used in the canonical Sankey.',
    'Derived from start_location and the journey entry grouping.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'stint_1_location',
    'First detention-stage label used in the canonical Sankey.',
    'Derived from the first linked detention stint or recorded endpoint.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'stint_2_location',
    'Second detention-stage label used in the canonical Sankey.',
    'Derived from the second linked detention stint or recorded endpoint.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'stint_3_location',
    'Third detention-stage label used in the canonical Sankey.',
    'Derived from the third linked detention stint or recorded endpoint.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'remaining_location',
    'Remaining-records or terminal label used in the canonical Sankey.',
    'Derived from the first available recorded endpoint after the displayed stages.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'journey_outcome',
    'Recorded terminal outcome or end-of-available-records state.',
    'Derived from the canonical linked-stint journey sequence.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'has_detention_stay',
    'Whether a linked detention stay was found for the journey.',
    'Derived from the canonical journey records.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'recorded_stints',
    'Number of detention stints recorded for the journey.',
    'Counted from canonical linked detention events.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'expected_stints',
    'Expected number of stints under the source journey structure.',
    'Derived from the canonical journey builder.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'order_uncertain',
    'Whether the source order of journey events is uncertain.',
    'Derived from source date/order checks.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'booking_before_apprehension',
    'Whether a linked booking timestamp precedes the arrest timestamp.',
    'Derived by comparing source booking and apprehension timestamps.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'stint_count_mismatch',
    'Whether recorded and expected stint counts differ.',
    'Derived by comparing recorded_stints and expected_stints.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'duplicate_drop_row',
    'Source flag indicating that the arrest was marked for duplicate removal.',
    'Copied from DeportationData field duplicate_drop_row; excluded rows are not exported.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'file_original',
    'Original source file name or identifier.',
    'Copied from DeportationData provenance field file_original.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'sheet_original',
    'Original source sheet name or identifier.',
    'Copied from DeportationData provenance field sheet_original.',
))

cafe_handoff_table_specs['oakland_arrests'].add_column(Column(
    'row_original',
    'Original source row number or identifier.',
    'Copied from DeportationData provenance field row_original.',
))

cafe_handoff_table_specs['oakland_detention_stints'] = Table(
    'oakland_detention_stints',
    'One row per linked ICE detention stint associated with an accepted Oakland arrest journey.',
)

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'include_in_analysis',
    'Whether the stint row passed the analysis selection rules.',
    'Set to True after selecting canonical linked detention events.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'journey_id',
    'Identifier for the arrest journey containing this stint.',
    'Copied from the canonical linked-stint journey.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'arrest_id',
    'Identifier for the associated source arrest record.',
    'Joined from the documented arrest table using journey_id.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'unique_identifier',
    'DeportationData person identifier.',
    'Copied from the canonical journey person_id field.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'stay_ID',
    'Identifier for the detention stay containing this stint.',
    'Copied from the source stay_ID field.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'stint_ID',
    'Identifier for this detention stint.',
    'Copied from the source stint_ID field.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'stint_order',
    'Order of this stint within the journey.',
    'Derived from the canonical journey stop_order.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'apprehension_date',
    'Date of the associated ICE arrest.',
    'Joined from the arrest table.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'apprehension_month',
    'Calendar month of the associated arrest.',
    'Joined from the arrest table.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'book_in_date_time',
    'Timestamp when the person was booked into this facility.',
    'Copied from the source book_in_date_time field as entered_at.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'book_in_month',
    'Calendar month of the facility booking.',
    'Derived from book_in_date_time.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'book_out_date_time',
    'Timestamp when the person was booked out of this facility.',
    'Copied from the source book_out_date_time field as left_at.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'detention_facility',
    'Name of the facility for this stint.',
    'Copied from the canonical journey location field.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'detention_facility_code',
    'Source code identifying the facility.',
    'Copied from the canonical journey facility_code field.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'city',
    'City associated with the detention facility.',
    'Copied from the source facility geography.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'state',
    'State associated with the detention facility.',
    'Copied from the source facility geography.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'county',
    'County associated with the detention facility.',
    'Copied from the source facility geography when available.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'stay_book_out_date_time',
    'Timestamp when the containing stay ended.',
    'Copied from the source stay-level book-out timestamp.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'stay_release_reason',
    'Reason recorded for ending the containing stay.',
    'Copied from the source stay_release_reason field.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'detention_release_reason',
    'Reason recorded for ending this detention stint.',
    'Copied from the source stint_release_reason field.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'apprehension_city_common_case',
    'Normalized city of the associated arrest.',
    'Joined from the arrest table.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'event_landmark',
    'Original landmark of the associated arrest.',
    'Joined from the arrest table.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'arrest_setting',
    'Analysis classification of the associated arrest setting.',
    'Joined from the arrest table.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'start_location',
    'Most specific starting location for the associated journey.',
    'Joined from the arrest table.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'journey_outcome',
    'Recorded terminal outcome for the associated journey.',
    'Joined from the canonical journey summary.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'order_uncertain',
    'Whether event order is uncertain for the journey.',
    'Copied from the canonical journey quality flag.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'booking_before_apprehension',
    'Whether booking preceded the associated arrest timestamp.',
    'Copied from the canonical journey quality flag.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'stint_count_mismatch',
    'Whether recorded and expected stint counts differ.',
    'Copied from the canonical journey quality flag.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'duplicate_drop_row',
    'Source duplicate flag for the stint.',
    'Set False because canonical flagged stints are excluded before this table is built.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'file_original',
    'Original detention-stint source file.',
    'Renamed from file_original_stint provenance field.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'sheet_original',
    'Original detention-stint source sheet.',
    'Renamed from sheet_original_stint provenance field.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'row_original',
    'Original detention-stint source row.',
    'Renamed from row_original_stint provenance field.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'file_original_arrest',
    'Original arrest source file for context.',
    'Joined from the arrest source provenance.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'sheet_original_arrest',
    'Original arrest source sheet for context.',
    'Joined from the arrest source provenance.',
))

cafe_handoff_table_specs['oakland_detention_stints'].add_column(Column(
    'row_original_arrest',
    'Original arrest source row for context.',
    'Joined from the arrest source provenance.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'] = Table(
    'oakland_arrest_detainer_matches',
    'One row per candidate arrest-detainer pair under the documented matching rule; this is not a causal link.',
)

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'include_in_analysis',
    'Whether the candidate pair passed the analysis rules.',
    'Set to True after the candidate match is formed.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'arrest_id',
    'Stable identifier for the arrest record.',
    'Joined from the arrest table.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'request_id',
    'Stable identifier for the detainer request.',
    'Derived from the detainer source coordinates.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'journey_id',
    'Canonical journey identifier for the arrest, when available.',
    'Joined from the arrest table.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'unique_identifier',
    'DeportationData person identifier shared by the candidate events.',
    'Join key; blank identifiers are excluded from matching.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'apprehension_date',
    'Date of the ICE arrest.',
    'Copied from the arrest event.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'apprehension_month',
    'Calendar month of the arrest.',
    'Derived from apprehension_date.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'detainer_prepare_date',
    'Date ICE prepared the detainer request.',
    'Copied from the detainer event.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'detainer_prepare_month',
    'Calendar month of detainer preparation.',
    'Derived from detainer_prepare_date.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'apprehension_city_common_case',
    'Normalized city of the arrest.',
    'Copied from the arrest event.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'event_landmark',
    'Original arrest landmark.',
    'Copied from the arrest event.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'apprehension_method',
    'Original ICE arrest method.',
    'Copied from the arrest event.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'arrest_setting',
    'Analysis classification of the arrest setting.',
    'Copied from the arrest table.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'detainer_lift_reason',
    'Exact disposition recorded for the detainer.',
    'Copied from the detainer event.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'detainer_prepared_criminality',
    'Criminality classification recorded at detainer preparation.',
    'Copied from the detainer event.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'detainer_type',
    'Type of detainer request.',
    'Copied from the detainer event.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'detention_facility',
    'Facility associated with the detainer.',
    'Copied from the detainer event.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'detention_facility_code',
    'Source facility code associated with the detainer.',
    'Copied from the detainer event.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'detainer_timing_category',
    'Whether the request was before, on, or after the arrest date.',
    'Derived by comparing detainer_prepare_date and apprehension_date; not a causal classification.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'detainer_days_from_arrest',
    'Signed number of days from arrest to detainer preparation.',
    'Derived as detainer_prepare_date minus apprehension_date.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'match_rule',
    'Plain-language description of the candidate matching rule.',
    'Set to the documented same-person, Oakland facility, known-date rule.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'arrest_duplicate_drop_row',
    'Duplicate flag from the arrest source.',
    'Renamed from the arrest event duplicate_drop_row field.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'detainer_duplicate_drop_row',
    'Duplicate flag from the detainer source.',
    'Renamed from the detainer event duplicate_drop_row field.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'file_original_arrest',
    'Original source provenance field for the arrest event.',
    'Copied from the file_original provenance field.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'sheet_original_arrest',
    'Original source provenance field for the arrest event.',
    'Copied from the sheet_original provenance field.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'row_original_arrest',
    'Original source provenance field for the arrest event.',
    'Copied from the row_original provenance field.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'file_original_detainer',
    'Original source provenance field for the detainer event.',
    'Copied from the file_original provenance field.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'sheet_original_detainer',
    'Original source provenance field for the detainer event.',
    'Copied from the sheet_original provenance field.',
))

cafe_handoff_table_specs['oakland_arrest_detainer_matches'].add_column(Column(
    'row_original_detainer',
    'Original source provenance field for the detainer event.',
    'Copied from the row_original provenance field.',
))

cafe_handoff_tables = OrderedDict()
(cafe_handoff_tables['oakland_detainer_requests'], cafe_handoff_table_specs['oakland_detainer_requests']) = build_detainer_requests(
    cafe_handoff_detainers, CAFE_START_DATE, CAFE_END_DATE, table=cafe_handoff_table_specs['oakland_detainer_requests'], return_table=True,
)
(cafe_handoff_tables['oakland_arrests'], cafe_handoff_table_specs['oakland_arrests']) = build_arrests(
    cafe_q5_source, cafe_q6_arrests, cafe_q6_stage_labels, cafe_q6_canonical_journeys, table=cafe_handoff_table_specs['oakland_arrests'], return_table=True,
)
(cafe_handoff_tables['oakland_detention_stints'], cafe_handoff_table_specs['oakland_detention_stints']) = build_stints(
    cafe_q6_canonical_journeys, cafe_handoff_tables['oakland_arrests'], table=cafe_handoff_table_specs['oakland_detention_stints'], return_table=True,
)
(cafe_handoff_tables['oakland_arrest_detainer_matches'], cafe_handoff_table_specs['oakland_arrest_detainer_matches']) = build_matches(
    cafe_handoff_tables['oakland_arrests'], cafe_handoff_detainers, table=cafe_handoff_table_specs['oakland_arrest_detainer_matches'], return_table=True,
)

# Reconcile the exported event rows to every primary report aggregation.
_handoff_requests = cafe_handoff_tables['oakland_detainer_requests']
_handoff_arrests = cafe_handoff_tables['oakland_arrests']
assert len(_handoff_requests) == cafe_q1_requests
assert len(_handoff_arrests) == len(cafe_q4_arrests)
assert _handoff_arrests.journey_status.eq('Included').sum() == len(cafe_q6_journeys)
_handoff_monthly = _handoff_requests.groupby('detainer_prepare_month').size()
assert _handoff_monthly.reindex(cafe_q1_monthly.month.dt.strftime('%Y-%m'), fill_value=0).tolist() == cafe_q1_monthly.request_count.tolist()
_handoff_groups = _handoff_requests.groupby('disposition_group').size()
assert _handoff_groups.reindex(cafe_q2_report_groups.report_group, fill_value=0).tolist() == cafe_q2_report_groups.request_count.tolist()
_handoff_criminality = _handoff_requests.loc[_handoff_requests.detainer_lift_reason.eq('Booked into Detention')].groupby(['detainer_prepare_month', 'criminality_group']).size()
_q3_index = pd.MultiIndex.from_arrays([cafe_q3_monthly.month.dt.strftime('%Y-%m'), cafe_q3_monthly.criminality])
assert _handoff_criminality.reindex(_q3_index, fill_value=0).tolist() == cafe_q3_monthly.request_count.tolist()
_handoff_arrest_monthly = _handoff_arrests.groupby('apprehension_month').size()
assert _handoff_arrest_monthly.reindex(pd.to_datetime(cafe_q4_monthly.month).dt.strftime('%Y-%m'), fill_value=0).tolist() == cafe_q4_monthly.arrest_records.tolist()
_handoff_settings = _handoff_arrests.groupby(['apprehension_month', 'arrest_setting']).size()
_q5_index = pd.MultiIndex.from_arrays([cafe_q5_long.month.dt.strftime('%Y-%m'), cafe_q5_long.q5_jail_group])
assert _handoff_settings.reindex(_q5_index, fill_value=0).tolist() == cafe_q5_long.arrest_records.tolist()

# Preview each data sheet before exporting. The full event rows are retained.
for _sheet_name, _sheet in cafe_handoff_tables.items():
    print(f'{_sheet_name}: {len(_sheet):,} rows; {len(_sheet.columns)} columns')
    display(_sheet.head(10))


# %% tags=["cafe_table_example"]
# Small example of the metadata-aware Table interface.
# The production builders will register each field beside its calculation.
from deportation.table_metadata import Column, Table

_example_table = Table(
    "cafe_table_example",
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

_example_frame = cafe_handoff_tables["oakland_detainer_requests"][[
    "include_in_analysis", "request_id"
]].head(2)
_example_tsv = _example_table.to_csv(_example_frame, sep="\t", index=False)
print(_example_table.docs_to_output())
print(_example_tsv.splitlines()[0])


# %%
# Export the validated, previewed sheets. Dates use ISO notation and source
# timestamp timezone offsets remain available in date-time columns.
for _sheet_name, _sheet in cafe_handoff_tables.items():
    if _sheet_name in cafe_handoff_table_specs:
        cafe_handoff_table_specs[_sheet_name].to_csv(_sheet, CAFE_HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    else:
        _sheet.to_csv(CAFE_HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    print(f'Wrote {CAFE_HANDOFF_PATHS[_sheet_name]}')


# The first production table owns separate definition and derivation documents.
import shutil
import subprocess

_pandoc = shutil.which("pandoc")
if _pandoc is None:
    raise RuntimeError("Pandoc is required to generate per-table DOCX documentation.")
for _table_name, _table_spec in cafe_handoff_table_specs.items():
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
        _table_md_path = CAFE_TABLE_DOCS_DIR / f"{_table_name}_{_variant_name}.md"
        _table_docx_path = CAFE_TABLE_DOCS_DIR / f"{_table_name}_{_variant_name}.docx"
        _table_markdown = (
            f"# {_table_spec.name}: {_variant_title}\n\n"
            f"{_table_spec.description}\n\n"
            + _table_spec.docs_to_output(template=_variant_template)
            + "\n"
        )
        _table_md_path.write_text(_table_markdown, encoding="utf-8")
        subprocess.run(
            [_pandoc, _table_md_path.name, "-o", _table_docx_path.name, "-f", "markdown-implicit_figures"],
            check=True, cwd=str(CAFE_TABLE_DOCS_DIR),
        )
        print(f"Wrote {_table_md_path}")
        print(f"Wrote {_table_docx_path}")


# %% [markdown] tags=["report_internal"]
# #### Generate CAFE handoff artifacts
#
# Assemble the CAFE report and convert it to DOCX after all nine question sections have run.

# %% [markdown] tags=["markdown-template:cafe-intro", "report_internal"]
# # Oakland County Jail detainer analysis
#
# This report examines ICE detainer requests recorded for Oakland County Jail from {CAFE_START_DATE:%B %-d, %Y} through {CAFE_END_DATE:%B %-d, %Y}, the latest complete month in the available detainer source. Request counts are the primary measure. The accompanying data sheets retain month, distinct-person, and identifier-audit fields so the trends and denominators can be checked. The field definitions and data structure are documented in the [ICE core data codebook](https://deportationdata.org/docs/ice/codebook). The four companion data sheets are `oakland_detainer_requests`, `oakland_arrests`, `oakland_detention_stints`, and `oakland_arrest_detainer_matches`; each is self-contained at its stated row grain.
#
# Questions 1 through 6 report the completed detainer-volume, recorded-disposition, criminality-composition, Oakland County arrest, local-jail arrest, and arrest-to-detention journey analyses. The arrest analysis compares detainers with arrests using observed person identifiers and dates. A recorded sequence or shared person identifier can establish association and timing, but not causation.

# %% [markdown] tags=["markdown-template:cafe-caveats", "report_internal"]
# ## Caveats and limitations
#
# `detainer_lift_reason` is ICE's recorded reason that a detainer ended and is described by the Deportation Data Project as information about the outcome of a detainer request. `Booked into Detention` is the analysis's operational measure of a request followed by ICE taking custody, but it does not independently document every action taken by Oakland County or whether a jail held someone beyond a scheduled release. Other lift reasons do not form a single category of requests that were not honored. Request totals count records; person totals count distinct non-missing person identifiers. People with missing identifiers cannot be included in person totals, and a person may appear in more than one month or disposition.
#
# The source duplicate rule is applied with `duplicate_drop_row`: 12 of 275 raw Oakland County Jail rows (4.4%) are excluded, leaving 263 retained requests. The retained cohort contains 229 identified people and 6 requests without a person identifier. Source-marked duplicates do not change the distinct-person count, and no exact duplicate rows remain after filtering. Repeated retained requests are still possible: 27 people have multiple requests, including 11 same-person, same-day pairs with different request types. A disposition literally labeled `Duplicate` is an ICE-recorded outcome and is separate from the source duplicate flag.
#
# The analysis describes recorded events and does not establish legal validity, intent, residence, or causation.

# %%
# All six CAFE questions have completed report entries by this point.
cafe_report_pending_sections = OrderedDict()
for key, section in cafe_report_pending_sections.items():
    cafe_report_sections.setdefault(key, section)

expected_cafe_report_keys = [f'question_{number}' for number in range(1, 7)]
missing_cafe_report_keys = [key for key in expected_cafe_report_keys if key not in cafe_report_sections]
if missing_cafe_report_keys:
    raise RuntimeError(f'Missing CAFE report sections: {missing_cafe_report_keys}')
for required_path in [*CAFE_HANDOFF_PATHS.values(), CAFE_Q1_FIGURE_PATH, CAFE_Q2_FIGURE_PATH, CAFE_Q3_FIGURE_PATH, CAFE_Q4_FIGURE_PATH, CAFE_Q5_FIGURE_PATH, CAFE_Q6_JOURNEY_FIGURE_PATH]:
    if not required_path.exists():
        raise FileNotFoundError(f'Missing CAFE handoff artifact: {required_path}')

cafe_report_intro = render_markdown_template('cafe-intro', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
cafe_report_caveats = render_markdown_template('cafe-caveats', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
cafe_report_data_tables = [
    '## Data Tables',
    '',
    'The analysis is accompanied by four data sheets. Each has one row per event or candidate match at the grain described below. The paired documentation files provide the meaning of every field and how the field was derived. Names are shown without file extensions so they can be used as spreadsheet or document names.',
    '',
]
for _table_name, _table_spec in cafe_handoff_table_specs.items():
    cafe_report_data_tables.extend([
        f'### {_table_name}',
        '',
        _table_spec.description,
        '',
        f'Data sheet: `{_table_name}`',
        f'Column definitions: `{_table_name}_definitions`',
        f'Column derivations: `{_table_name}_derivations`',
        '',
    ])
cafe_report_data_tables = '\n'.join(cafe_report_data_tables).rstrip()

cafe_report_text = (
    cafe_report_intro.rstrip() + '\n\n'
    + '\n\n'.join(cafe_report_sections[key].strip() for key in expected_cafe_report_keys)
    + '\n\n' + cafe_report_caveats.strip()
    + '\n\n' + cafe_report_data_tables + '\n'
)
CAFE_REPORT_PATH.write_text(cafe_report_text, encoding='utf-8')
print(f'Wrote {CAFE_REPORT_PATH}')

# %%
# Convert the current CAFE report to DOCX for handoff review.
import shutil
import subprocess

CAFE_REPORT_DOCX_PATH = CAFE_ANALYSIS_DIR / 'ANALYSIS-CAFE.docx'
pandoc_path = shutil.which('pandoc')
if pandoc_path is None:
    raise RuntimeError('Pandoc is required to create ANALYSIS-CAFE.docx; install it and rerun this cell.')
conversion = subprocess.run(
    [pandoc_path, str(CAFE_REPORT_PATH.name), '-o', str(CAFE_REPORT_DOCX_PATH.name), '-f', 'markdown-implicit_figures'],
    capture_output=True, text=True, cwd=str(CAFE_ANALYSIS_DIR)
)
if conversion.returncode:
    raise RuntimeError(f'Pandoc conversion failed: {conversion.stderr}')
print(f'Wrote {CAFE_REPORT_DOCX_PATH}')
