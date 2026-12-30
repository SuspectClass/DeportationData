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
# This notebook produces the combined Novi report and its supporting data sheets:
# first all ICE arrests in Novi, then people held by the Novi Police Department.

# %% [markdown]
# # Novi ICE Detentions


# %% tags=["parameters"]
# Papermill may override this with a temporary output directory during tests.
# Leave it as None for normal interactive runs, which write to ../exports.
OUTPUT_ROOT = None
# Papermill overrides this with the path to the input .ipynb it is executing.
TEMPLATE_NOTEBOOK_PATH = None


# %% [markdown] tags=["report_internal"]
# ## Internal: Notebook setup and data checks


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
    city_candidates = [
        os.path.join(NOTEBOOK_DIR, "code"),
        os.path.dirname(NOTEBOOK_DIR),
    ]
    NOTEBOOK_DIR = next((p for p in city_candidates if os.path.isdir(os.path.join(p, "deportation"))), NOTEBOOK_DIR)
if NOTEBOOK_DIR not in sys.path:
    sys.path.insert(0, NOTEBOOK_DIR)

# Read tagged templates from the exact .ipynb being executed (Papermill or VS Code).
REPORT_TEMPLATE_NOTEBOOK_PATH = (
    Path(TEMPLATE_NOTEBOOK_PATH) if TEMPLATE_NOTEBOOK_PATH
    else Path(NOTEBOOK_DIR) / "novi_report.ipynb"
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
CITY_NAME = LOCALITY_NAME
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
CITY_TABLE_PREFIX = 'novi_city'
CITY_ARRESTS_TABLE = f"{CITY_TABLE_PREFIX}_arrests"
CITY_DETENTION_STINTS_TABLE = f"{CITY_TABLE_PREFIX}_detention_stints"
CITY_ARREST_DETAINER_MATCHES_TABLE = f"{CITY_TABLE_PREFIX}_arrest_detainer_matches"

ANALYSIS_DIR = OUTPUT_BASE_DIR / 'analysis-novi'
TABLE_DOCS_DIR = ANALYSIS_DIR
CITY_REPORT_PATH = ANALYSIS_DIR / 'ANALYSIS-NOVI-CITY.md'
CITY_Q4_FIGURE_PATH = ANALYSIS_DIR / 'novi_city_arrests_by_month.png'
CITY_Q5_FIGURE_PATH = ANALYSIS_DIR / 'novi_city_arrests_by_landmark_type.png'
CITY_Q6_JOURNEY_FIGURE_PATH = ANALYSIS_DIR / 'novi_city_arrest_detention_journeys_sankey.png'
CITY_ARRESTS_PATH = ANALYSIS_DIR / f"{CITY_ARRESTS_TABLE}.tsv"
CITY_DETENTION_STINTS_PATH = ANALYSIS_DIR / f"{CITY_DETENTION_STINTS_TABLE}.tsv"
CITY_ARREST_DETAINER_MATCHES_PATH = ANALYSIS_DIR / f"{CITY_ARREST_DETAINER_MATCHES_TABLE}.tsv"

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
CITY_EXPORT_FILES = {
    "novi_arrest_journeys": "novi_arrest_journeys.tsv",
    "four_county_jail_admissions": "four_county_jail_admissions.tsv",
    "facility_daily_population": "facility_daily_population.tsv",
    "novi_detainers": "novi_detainers.tsv",
}
CITY_SANKEY_PNG_PATH = os.path.join(EXPORT_DIR, "novi_arrest_journeys_sankey.png")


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
#     has a Novi PD detainer on any date.
# NOVI-TODO: confirm both definitions (see plans/NOVI-TODO.md).
city_county_locality = Locality(
    county_fips="26125",  # Oakland County; only used for the shared Locality type
    state_abbreviation="MI",
    state_name="MICHIGAN",
    alias_view="mi_place_aliases",
)
novi_city_cohort = get_novi_city_arrests(con)
novi_pd_cohort = get_novi_pd_arrests(con)
city_cohort_counts = cohort_overlap(novi_city_cohort, novi_pd_cohort)
overlap_both_people = city_cohort_counts["both_people"]
overlap_city_people = city_cohort_counts["city_people"]
overlap_pd_people = city_cohort_counts["pd_people"]

city_county_candidates = novi_city_cohort
city_county_arrests = city_county_candidates  # helpers already exclude source-flagged duplicates
city_county_duplicate_arrests = city_county_arrests.iloc[0:0]
city_county_ambiguous_arrests = city_county_arrests.iloc[0:0]

print(f"Accepted {LOCALITY_NAME} {'PD' if False else 'city'} arrest records: {len(city_county_arrests):,}")
print(city_cohort_counts)
display(city_county_arrests.novi_match_basis.value_counts().to_frame('records'))
# Review table: rows where the recorded city and landmark disagree.
display(city_county_arrests.loc[
    city_county_arrests.novi_match_basis.ne("city and landmark"),
    ["apprehension_date", "apprehension_city_original", "event_landmark", "apprehension_method", "novi_match_basis"],
].sort_values("apprehension_date"))


# %% [markdown] tags=["report_internal"]
# ## Internal: Journey data
#
# Preview journey coverage and event ordering before report assembly.
#


# %%
from deportation import summarize_journey_flows
from deportation.journeys import JourneyFacilityKey
from deportation.locality_reports import get_locality_arrest_journeys

city_county_journeys, city_invalid_source_rows = get_locality_arrest_journeys(
    city_county_arrests, city_county_locality, con=con,
)
print(f"Accepted source arrests excluded from journeys for missing person/source identifiers: {city_invalid_source_rows:,}")

city_arrest_stops = city_county_journeys.loc[city_county_journeys.stop_order.eq(0)]
city_journey_quality = pd.Series({
    "Arrest-linked journeys": len(city_arrest_stops),
    "Distinct people": city_arrest_stops.person_id.nunique(),
    "Recorded detention stints": city_county_journeys.event_type.eq("detention").sum(),
    "Arrests without a linked detention stay": city_arrest_stops.has_detention_stay.eq(False).sum(),
    "Linked stays without matched stints": (city_arrest_stops.has_detention_stay & city_arrest_stops.recorded_stints.eq(0)).sum(),
    "Journeys with missing/tied stint entry times": city_arrest_stops.order_uncertain.sum(),
    "Journeys with booking before apprehension": city_arrest_stops.booking_before_apprehension.sum(),
    "Journeys with a stint count mismatch": city_arrest_stops.stint_count_mismatch.sum(),
}, name="Count")
display(city_journey_quality.to_frame())
city_preview_ids = city_arrest_stops.journey_id.head(3)
display(city_county_journeys.loc[city_county_journeys.journey_id.isin(city_preview_ids), [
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
city_report_sections = OrderedDict()
months = pd.date_range(START_DATE, END_DATE, freq='MS')

print(f'{REPORT_NAME} reporting window: {START_DATE:%Y-%m-%d} through {END_DATE:%Y-%m-%d}')
print(f'Latest detainer preparation date (all facilities): {latest_detainer_prepare_date:%Y-%m-%d}')
print(f'{REPORT_NAME} output directory: {ANALYSIS_DIR}')

# Question 5 groups arrests by the recorded landmark. Novi arrests are all in one
# city, so the useful distinction is the *kind* of location ICE recorded.
# NOVI-TODO: no Novi landmark names a jail or the police department. "NOVI, MI"
# is a city-level landmark that mostly pairs with CAP Local Incarceration /
# Custodial Arrest methods, which suggests local custody but does not prove it.
Q5_NOVI_LANDMARK = "NOVI, MI"
Q5_STREET_LANDMARK = "ERO STREET ARREST"
CITY_Q5_GROUP_NOVI = "Landmark names Novi"
CITY_Q5_GROUP_STREET = "ERO street arrest"
Q5_GROUP_OTHER = "Other or missing landmark"

CITY_HANDOFF_PATHS = OrderedDict([
    (CITY_ARRESTS_TABLE, CITY_ARRESTS_PATH),
    (CITY_DETENTION_STINTS_TABLE, CITY_DETENTION_STINTS_PATH),
    (CITY_ARREST_DETAINER_MATCHES_TABLE, CITY_ARREST_DETAINER_MATCHES_PATH),
])


# %% [markdown] tags=["markdown-template:novi-city-intro"]
# ## What happens to people detained in {CITY_NAME}?
#
# This part of the report follows ICE arrest records in {CITY_NAME}, then the detention paths and outcomes that followed. It covers {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}.
#
# This analysis is based on data from the [Deportation Data Project](https://deportationdata.org/); for a detailed description of the data and its definitions see [ICE core data codebook](https://deportationdata.org/docs/ice/codebook).  The second part of this report covers people held by the {JAIL_NAME}; {overlap_both_people:,} of the {overlap_city_people:,} people in this part also appear in that one. For how we identified arrests in {CITY_NAME}, along with caveats and limitations, see the frequently asked questions at the end of this document.


# %%
city_report_intro = render_markdown_template(
    'novi-city-intro', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH,
)
display(Markdown(city_report_intro))


# %% [markdown]
# ### 1. How many ICE arrests are recorded in Novi?


# %% [markdown] tags=["markdown-template:novi-city-question-1-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE data contains **{city_q4_records:,} arrest records assigned to {CITY_NAME} using the recorded apprehension city or landmark**. Question 2 shows the recorded landmarks for these arrests. **{city_q4_booked_match:,} records have at least one matched {JAIL_NAME} detainer whose recorded lift reason is `Booked into Detention`**; the Deportation Data Project describes that disposition as indicating ICE took custody of the person subject to the detainer.
#
# {overlap_both_people:,} of the {overlap_city_people:,} people were also identified as held by the {JAIL_NAME} in the second part of this report.


# %%
# Question 4: build the Novi arrest cohort and its Novi PD custody-evidence fields.
# The city-based cohort is the established Novi methodology. Local-jail evidence
# uses the separately recorded landmark and apprehension-method fields.
city_q4_arrests = city_county_arrests.loc[
    pd.to_datetime(city_county_arrests["apprehension_date"], errors="coerce").between(
        START_DATE, END_DATE, inclusive="both"
    )
].copy()
if city_q4_arrests.empty:
    raise RuntimeError(f"No accepted {CITY_NAME} arrest records are available in the {REPORT_NAME} reporting window.")

city_q4_arrests["arrest_date"] = pd.to_datetime(city_q4_arrests["apprehension_date"], errors="coerce")
city_q4_arrests["month"] = city_q4_arrests["arrest_date"].dt.to_period("M").dt.to_timestamp()
city_q4_arrests["arrest_landmark"] = city_q4_arrests["event_landmark"].fillna("").astype(str).str.strip()
city_q4_arrests["arrest_city"] = city_q4_arrests["apprehension_city_common_case"].fillna(
    city_q4_arrests["apprehension_city_original"]
).fillna("").astype(str).str.strip()
city_q4_arrests["arrest_method"] = city_q4_arrests["apprehension_method_simple"].fillna(
    city_q4_arrests["apprehension_method"]
).fillna("Missing / Unspecified").astype(str).str.strip()
# Custody evidence uses the same rule as the Novi PD cohort (deportation/novi_cohorts.py):
# a local-custody signature in Novi. An earlier copy of Macomb's landmark/method regex
# here disagreed with that rule, so the cohort itself is the single source of truth.
_pd_keys = set(zip(novi_pd_cohort.file_original, novi_pd_cohort.sheet_original, novi_pd_cohort.row_original))
city_q4_arrests["pd_custody_record"] = [
    key in _pd_keys
    for key in zip(city_q4_arrests.file_original, city_q4_arrests.sheet_original, city_q4_arrests.row_original)
]
city_q4_arrests["pd_custody_evidence"] = np.where(
    city_q4_arrests["pd_custody_record"], "local_custody_signature", "no_local_custody_signature")

print(f"{REPORT_NAME} Q4 accepted {CITY_NAME} arrest records: {len(city_q4_arrests):,}")
print(f"{REPORT_NAME} Q4 identified people: {city_q4_arrests.unique_identifier.nunique():,}")
print(f"Records with a Novi PD local-custody signature: {int(city_q4_arrests.pd_custody_record.sum()):,}")


# %%
# Link Novi Police Department detainer requests by person identifier and classify
# the recorded preparation date relative to each arrest date.
city_q4_detainers = query(f"""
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
city_q4_detainers["detainer_date"] = pd.to_datetime(city_q4_detainers["detainer_prepare_date"], errors="coerce")
city_q4_detainers = city_q4_detainers.loc[city_q4_detainers["detainer_date"].notna()].copy()

# Build one compact arrest-level row. Multiple detainers for one person are
# retained as candidate counts and summarized; they are not silently exploded.
_detainers_by_person = {pid: group.sort_values(["detainer_date", "detainer_row_original"], na_position="last")
                        for pid, group in city_q4_detainers.groupby("unique_identifier", dropna=True)}

def _q4_detainer_link(row):
    pid = row.get("unique_identifier")
    city_candidates = _detainers_by_person.get(pid, pd.DataFrame()) if pd.notna(pid) and str(pid).strip() else pd.DataFrame()
    if city_candidates.empty:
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
    dates = city_candidates["detainer_date"]
    relations = np.select([dates.lt(arrest_date), dates.eq(arrest_date), dates.gt(arrest_date)],
                           ["detainer before arrest", "detainer same date as arrest", "detainer after arrest"],
                           default="detainer date unavailable")
    relation = relations[0] if len(city_candidates) == 1 else "ambiguous"
    reasons = sorted({str(v).strip() for v in city_candidates["detainer_lift_reason"].dropna() if str(v).strip()})
    booked = any(v == "Booked into Detention" for v in reasons)
    first = city_candidates.iloc[0]
    return pd.Series({
        "detainer_match_status": "matched one detainer" if len(city_candidates) == 1 else "ambiguous multiple detainers",
        "detainer_date_relationship": relation,
        "detainer_candidate_count": int(len(city_candidates)),
        "detainer_prepare_date": first["detainer_date"],
        "detainer_lift_reason": str(first.get("detainer_lift_reason") or ""),
        "detainer_booked_into_detention": bool(booked),
        "detainer_lift_reasons": "; ".join(reasons),
        "detainer_first_date": dates.min(),
        "detainer_last_date": dates.max(),
    })

city_q4_arrests = pd.concat([city_q4_arrests, city_q4_arrests.apply(_q4_detainer_link, axis=1)], axis=1)
city_q4_arrests["detainer_booked_outcome"] = np.where(
    city_q4_arrests["detainer_booked_into_detention"], "Booked into Detention", "Not recorded as booked"
)
print(city_q4_arrests["detainer_date_relationship"].value_counts(dropna=False).to_string())


# %%
# Question 4 monthly and breakdown data sheets.
city_q4_monthly = (city_q4_arrests.groupby("month", as_index=False)
    .agg(
        arrest_records=("unique_identifier", "size"),
        identified_people=("unique_identifier", "nunique"),
        pd_custody_evidence_records=("pd_custody_record", "sum"),
    ))
# Distinct-person counts must be computed with the same row-level filter, not
# by summing monthly distinct values.
city_q4_monthly["pd_custody_evidence_people"] = [
    city_q4_arrests.loc[city_q4_arrests["month"].eq(month) & city_q4_arrests["pd_custody_record"], "unique_identifier"].nunique()
    for month in city_q4_monthly["month"]
]
for status, column in [
    ("matched one detainer", "detainer_matched_records"),
    ("ambiguous multiple detainers", "detainer_ambiguous_records"),
    ("no matching detainer", "detainer_no_match_records"),
]:
    city_q4_monthly[column] = [
        int((city_q4_arrests.loc[city_q4_arrests["month"].eq(month), "detainer_match_status"] == status).sum())
        for month in city_q4_monthly["month"]
    ]
for relation, column in [
    ("detainer before arrest", "detainer_before_arrest_records"),
    ("detainer same date as arrest", "detainer_same_date_records"),
    ("detainer after arrest", "detainer_after_arrest_records"),
    ("ambiguous", "detainer_ambiguous_date_records"),
    ("no matching detainer", "detainer_no_match_date_records"),
]:
    city_q4_monthly[column] = [
        int((city_q4_arrests.loc[city_q4_arrests["month"].eq(month), "detainer_date_relationship"] == relation).sum())
        for month in city_q4_monthly["month"]
    ]
city_q4_monthly["month"] = city_q4_monthly["month"].dt.strftime("%Y-%m-%d")

city_q4_locations = (city_q4_arrests.assign(location=city_q4_arrests["arrest_landmark"].replace("", "Missing / Unspecified"))
    .groupby(["location", "pd_custody_evidence"], as_index=False)
    .agg(arrest_records=("unique_identifier", "size"), identified_people=("unique_identifier", "nunique"))
    .sort_values("arrest_records", ascending=False))
city_q4_methods = (city_q4_arrests.assign(method=city_q4_arrests["arrest_method"].replace("", "Missing / Unspecified"))
    .groupby(["method", "pd_custody_record"], as_index=False)
    .agg(arrest_records=("unique_identifier", "size"), identified_people=("unique_identifier", "nunique"))
    .sort_values("arrest_records", ascending=False))

city_q4_detail_columns = [
    "unique_identifier", "arrest_date", "month", "arrest_city", "apprehension_state_filled_in",
    "arrest_landmark", "arrest_method", "apprehension_criminality", "pd_custody_evidence", "pd_custody_record",
    "detainer_match_status", "detainer_date_relationship", "detainer_candidate_count",
    "detainer_prepare_date", "detainer_first_date", "detainer_last_date", "detainer_lift_reason",
    "detainer_lift_reasons", "detainer_booked_into_detention", "detainer_booked_outcome",
    "file_original", "sheet_original", "row_original", "duplicate_drop_row",
]
city_q4_detail = city_q4_arrests[[c for c in city_q4_detail_columns if c in city_q4_arrests.columns]].copy()


# %%
# Record the completed Question 4 narrative.
city_q4_records = len(city_q4_arrests)
city_q4_people = city_q4_arrests["unique_identifier"].nunique()
city_q4_local_records = int(city_q4_arrests["pd_custody_record"].sum())
city_q4_local_people = city_q4_arrests.loc[city_q4_arrests["pd_custody_record"], "unique_identifier"].nunique()
city_q4_no_match = int(city_q4_arrests["detainer_match_status"].eq("no matching detainer").sum())
city_q4_booked_match = int(city_q4_arrests["detainer_booked_into_detention"].sum())
city_q4_2026 = city_q4_arrests.loc[city_q4_arrests["arrest_date"].dt.year.eq(2026)].copy()
city_q4_2026_records = len(city_q4_2026)
city_q4_2026_people = city_q4_2026["unique_identifier"].nunique()
city_q4_relation_table = (city_q4_arrests["detainer_date_relationship"].value_counts()
                          .rename_axis("Date relationship").rename("Arrest records").to_frame())
city_q4_location_preview = city_q4_locations.head(10).to_string(index=False)
city_q4_method_preview = city_q4_methods.to_string(index=False)


# %%
city_q4_summary = render_markdown_template('novi-city-question-1-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
city_report_sections["question_1"] = city_q4_summary
display(Markdown(city_q4_summary))


# %%
# Question 4 visualization: monthly Novi arrest-record count.
# The named-facility breakdown is summarized separately in Question 5.
_q4_plot = city_q4_monthly.copy()
_q4_plot["month"] = pd.to_datetime(_q4_plot["month"])
fig, ax = plt.subplots(figsize=(12, 5.5))
x = np.arange(len(_q4_plot))
ax.bar(x, _q4_plot["arrest_records"], color="#315A7D", width=0.72)
ax.set_title(f"{CITY_NAME} ICE arrest records by month")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.set_xticks(x[::3])
ax.set_xticklabels([month.strftime("%b\n%Y") for month in _q4_plot["month"]][::3], rotation=0, fontsize=8)
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
figman.render(fig, CITY_Q4_FIGURE_PATH.stem)


# %% [markdown] tags=["markdown-template:novi-city-question-1-data-sheet-note", "novi-city-data-guide:04-arrests", "report_internal"]
# #### Question 4 Arrests
#
# The `novi_city_arrests` data sheet preserves the arrest date, normalized city, original landmark, method, person identifier, source coordinates, duplicate flag, detainer candidate count, detainer dates, and recorded lift reasons.


# %%
city_q4_data_sheet_note = render_markdown_template('novi-city-question-1-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.


# %% [markdown]
# ### 2. Where in Novi is ICE arresting people?


# %% [markdown] tags=["markdown-template:novi-city-question-2-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE reported **{city_q5_records:,} arrest records identifying {city_q5_people:,} distinct people**; {city_q5_missing_person_ids:,} lack{city_q5_missing_s} a person identifier.
#
# **{q5_street_records:,} records ({q5_street_share:.1f}%) are labeled `ERO STREET ARREST`**, and **{q5_novi_records:,} ({q5_novi_share:.1f}%) have the city-level landmark `NOVI, MI`**. The remaining {q5_other_records:,} have another landmark or none. No landmark names {JAIL_NAME}, so this report cannot say how many arrests happened at its lockup.
#
# Because every record is in one city, the chart groups records by the kind of location ICE recorded rather than by city.


# %%
# Question 5: classify the Novi arrest cohort by recorded landmark type.
city_q5_source = city_q4_arrests.copy()
_landmark = city_q5_source["arrest_landmark"].fillna("").astype(str).str.upper()
_method = city_q5_source["arrest_method"].fillna("").astype(str).str.upper()
city_q5_source["q5_jail_group"] = np.select(
    [_landmark.eq(Q5_NOVI_LANDMARK), _landmark.eq(Q5_STREET_LANDMARK)],
    [CITY_Q5_GROUP_NOVI, CITY_Q5_GROUP_STREET],
    default=Q5_GROUP_OTHER,
)
city_q5_group_order = [CITY_Q5_GROUP_NOVI, CITY_Q5_GROUP_STREET, Q5_GROUP_OTHER]


# %%
city_q5_rows = []
for month in months:
    city_month_rows = city_q5_source.loc[city_q5_source["month"].eq(month)]
    for group in city_q5_group_order:
        city_group_rows = city_month_rows.loc[city_month_rows["q5_jail_group"].eq(group)]
        city_q5_rows.append({
            "month": month,
            "q5_jail_group": group,
            "arrest_records": int(len(city_group_rows)),
            "identified_people": int(city_group_rows["unique_identifier"].nunique()),
        })
city_q5_long = pd.DataFrame(city_q5_rows)
city_q5_monthly = city_q5_long.pivot(index="month", columns="q5_jail_group", values="arrest_records").reindex(columns=city_q5_group_order).fillna(0).astype(int)
city_q5_monthly["total_arrest_records"] = city_q5_monthly.sum(axis=1)
city_q5_monthly = city_q5_monthly.reset_index()
if int(city_q5_monthly["total_arrest_records"].sum()) != len(city_q5_source):
    raise RuntimeError("Question 5 landmark groups do not reconcile to the arrest cohort.")


# %%
# Record the completed Question 5 narrative.
city_q5_records = int(city_q5_monthly["total_arrest_records"].sum())
city_q5_people = city_q5_source["unique_identifier"].nunique()
city_q5_missing_person_ids = int(city_q5_source["unique_identifier"].isna().sum())
city_q5_missing_s = "s" if city_q5_missing_person_ids == 1 else ""
q5_street_records = int(city_q5_source["q5_jail_group"].eq(CITY_Q5_GROUP_STREET).sum())
q5_novi_records = int(city_q5_source["q5_jail_group"].eq(CITY_Q5_GROUP_NOVI).sum())
q5_other_records = int(city_q5_source["q5_jail_group"].eq(Q5_GROUP_OTHER).sum())
q5_street_share = 100 * q5_street_records / city_q5_records
q5_novi_share = 100 * q5_novi_records / city_q5_records


# %%
city_q5_summary = render_markdown_template('novi-city-question-2-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
city_report_sections["question_2"] = city_q5_summary
display(Markdown(city_q5_summary))


# %%
# Question 5 visualization: monthly arrest records stacked by landmark type.
city_q5_colors = {CITY_Q5_GROUP_NOVI: "#D89B4A", CITY_Q5_GROUP_STREET: "#315A7D", Q5_GROUP_OTHER: "#B8C4CE"}
city_q5_plot = city_q5_monthly.set_index("month")[city_q5_group_order]
fig, ax = plt.subplots(figsize=(12, 5.5))
city_q5_x = np.arange(len(city_q5_plot))
city_q5_bottom = np.zeros(len(city_q5_plot))
for group in city_q5_group_order:
    ax.bar(city_q5_x, city_q5_plot[group].to_numpy(), bottom=city_q5_bottom, label=group, color=city_q5_colors[group], width=0.8)
    city_q5_bottom += city_q5_plot[group].to_numpy()
_ticks = city_q5_x[::3]
ax.set_xticks(_ticks)
ax.set_xticklabels([city_q5_plot.index[i].strftime("%b\n%Y") for i in _ticks], fontsize=8)
ax.set_title(f"ICE arrest records in {CITY_NAME} by recorded landmark type")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.legend(title="Recorded landmark", loc="upper left")
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
figman.render(fig, CITY_Q5_FIGURE_PATH.stem)


# %% [markdown] tags=["markdown-template:novi-city-question-2-data-sheet-note", "novi-city-data-guide:05-locations", "report_internal"]
# #### Question 5 Arrest locations
#
# The data sheet `novi_city_arrests` contains the arrest date, city, underlying landmark, method, person identifier, and source fields.


# %%
city_q5_data_sheet_note = render_markdown_template('novi-city-question-2-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.


# %%
# Review each recorded landmark and its landmark-type group in the Section 5 chart.
city_q5_landmark_review = city_q5_source.assign(
    arrest_landmark=(city_q5_source["arrest_landmark"].fillna("").astype(str).str.strip().replace("", "Missing/Unspecified/Other")),
    arrest_method_review=(city_q5_source["arrest_method"].fillna("").astype(str).str.strip().replace("", "Missing/Unspecified/Other")),
).groupby("arrest_landmark", as_index=False).agg(
    arrest_records=("arrest_landmark", "size"),
    facility_classification=("q5_jail_group", "first"),
    apprehension_methods=("arrest_method_review", lambda values: "; ".join(f"{method}: {count:,}" for method, count in values.value_counts().items())),
).sort_values(["arrest_records", "arrest_landmark"], ascending=[False, True]).reset_index(drop=True)
display(city_q5_landmark_review)


# %% [markdown]
# ### 3. What happens to people detained by ICE in Novi?


# %% [markdown] tags=["markdown-template:novi-city-question-3-summary"]
# **{city_q6_people:,} individuals** enter the ICE deportation pipeline in this analysis, with {q6_street_starts:,} of their journeys beginning as a recorded ERO street arrest, and {city_q6_journeys_with_first_detention_stint:,} resulting in ICE detention.
#
# For most people in this group, the detention journey ended in removal: **ICE recorded removals in {city_q6_removed:,} of the {city_q6_journey_records:,} journeys ({city_q6_removed_pct:.1f}%)**. Another {city_q6_bonded:,} ended with release on bond. Other endings included voluntary departure, court orders, and transfers to another agency. For {city_q6_exit_unknown:,} journeys, the available records do not show how detention ended.
#
# {city_q6_outcome_table_markdown}
#
# The analysis period ends on {END_DATE:%B %-d, %Y}. The linked detention records contain events through **{city_q6_latest_detention_event:%B %-d, %Y}**, the latest event date observed in these records.
#
# The diagram shows the facilities people passed through. **{city_q6_north_lake_first:,} journeys have North Lake Correctional Facility as their first linked detention stint.** It displays up to three detention stints; {city_q6_truncated_paths:,} journeys continue into “Later stints (not shown).” Their paths are truncated in the diagram, but their final recorded outcomes are included in the totals above.
#
#


# %%
# Question 6: build one journey per accepted Novi arrest.
# Multiple arrests for the same person remain multiple journeys.
city_q6_arrests = city_q4_arrests.copy().reset_index(drop=True)
# Reuse the exact stable journey IDs created by get_arrest_journeys.
_q6_journey_id_by_source = (
    city_county_journeys[["journey_id", "person_id", "file_original_arrest", "sheet_original_arrest", "row_original_arrest"]]
    .drop_duplicates()
    .set_index(["person_id", "file_original_arrest", "sheet_original_arrest", "row_original_arrest"])["journey_id"]
    .to_dict()
)
city_q6_arrests["journey_id"] = [
    _q6_journey_id_by_source.get((r.unique_identifier, r.file_original, r.sheet_original, r.row_original))
    for r in city_q6_arrests.itertuples(index=False)
]
city_q6_arrests = city_q6_arrests.loc[city_q6_arrests["journey_id"].notna()].copy()
if city_q6_arrests.empty:
    raise RuntimeError(f"No {REPORT_NAME} Question 6 arrests matched the established {LOCALITY_NAME} journey IDs.")
# All Novi arrests share one city, so journeys start from the recorded landmark type
# (the same grouping as Question 5) instead of the Macomb city-based entry labels.
_landmark = city_q6_arrests["arrest_landmark"].fillna("").astype(str).str.upper()
city_q6_arrests["start_location"] = np.select(
    [_landmark.eq(Q5_NOVI_LANDMARK), _landmark.eq(Q5_STREET_LANDMARK)],
    [CITY_Q5_GROUP_NOVI, CITY_Q5_GROUP_STREET],
    default=Q5_GROUP_OTHER,
)
city_q6_arrests["start_location_display"] = city_q6_arrests["start_location"]

# The canonical linked-stint table is the only journey source for both the
# data sheets and the figure. Preserve ungrouped facility identities here.
_q6_ids = set(city_q6_arrests['journey_id'])
city_q6_canonical_journeys = city_county_journeys.loc[
    city_county_journeys['journey_id'].isin(_q6_ids)
].copy()
if city_q6_canonical_journeys.loc[city_q6_canonical_journeys.stop_order.eq(0), 'journey_id'].nunique() != len(city_q6_arrests):
    raise RuntimeError('Canonical journey cohort does not reconcile to the accepted journey arrests.')
city_q6_journeys = city_q6_arrests.copy()
print(f'Question 6 canonical arrest journeys: {len(city_q6_journeys):,}')


# %%
# Question 6 Sankey: use the canonical linked-stint journey structure.

# Restrict the established long-form journey table to the Novi arrest cohort.
# This retains every linked detention stint and the shared endpoint logic.
_q6_ids = set(city_q6_arrests["journey_id"].dropna())
city_q6_chart_journeys = city_q6_canonical_journeys.copy()
if city_q6_chart_journeys.empty:
    raise RuntimeError(f"No established {LOCALITY_NAME} journeys matched the {REPORT_NAME} Question 6 arrest cohort.")

# Replace the apprehension labels and explicitly group the long tail before
# summarizing. Keep Novi Police Department visible independently of the city cutoff.
_q6_start_by_journey = city_q6_arrests.set_index("journey_id")["start_location_display"].to_dict()
_q6_apprehensions = city_q6_chart_journeys["event_type"].eq("apprehension")
city_q6_chart_journeys.loc[_q6_apprehensions, "location"] = city_q6_chart_journeys.loc[_q6_apprehensions, "journey_id"].map(_q6_start_by_journey)
city_q6_chart_journeys.loc[_q6_apprehensions, "facility_code"] = None

# Entry labels are the three landmark-type groups; no city grouping is needed.
for idx in city_q6_chart_journeys.index[_q6_apprehensions]:
    city_q6_chart_journeys.at[idx, "location"] = f"{city_q6_chart_journeys.at[idx, 'location']} ({CITY_NAME})"

_q6_detentions = city_q6_chart_journeys["event_type"].eq("detention")
_q6_detention_rows = city_q6_chart_journeys.loc[_q6_detentions].copy()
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
        city_q6_chart_journeys.at[idx, "location"] = f"{row.location} ({state_label})"
    else:
        city_q6_chart_journeys.at[idx, "location"] = f"Other ({state_label})"
        city_q6_chart_journeys.at[idx, "facility_code"] = None

# The labels above already perform the desired grouping; a high helper cutoff
# prevents it from replacing those explicit Other (MI)/(Out-of-State) labels.
city_q6_flows = summarize_journey_flows(city_q6_chart_journeys, max_stops=3, top_n=100)

from deportation.cafe_tables import canonical_journey_labels
city_q6_stage_labels = canonical_journey_labels(city_q6_chart_journeys, city_q6_flows)


# %%
# Add the completed Question 6 journey narrative.
city_q6_people = city_q6_journeys["unique_identifier"].dropna().nunique()
city_q6_journeys_with_first_detention_stint = city_q6_chart_journeys.loc[
    city_q6_chart_journeys["event_type"].eq("detention") & city_q6_chart_journeys["stop_order"].eq(1), "journey_id"
].nunique()
q6_street_starts = int(city_q6_journeys["start_location"].eq(CITY_Q5_GROUP_STREET).sum())
city_q6_journey_records = len(city_q6_journeys)
city_q6_excluded_arrests = len(city_q4_arrests) - city_q6_journey_records
if city_q6_excluded_arrests != int(city_q4_arrests["unique_identifier"].isna().sum()):
    raise RuntimeError("Excluded journey arrests are not explained by missing person identifiers.")
# Summarize complete journeys, including outcomes beyond the displayed stints.
city_q6_outcome_counts = city_q6_stage_labels['journey_outcome'].value_counts()
if int(city_q6_outcome_counts.sum()) != city_q6_journey_records:
    raise RuntimeError('Journey outcomes do not reconcile to the journey cohort.')
city_q6_removed = int(city_q6_outcome_counts.get('Recorded exit: Removed', 0))
city_q6_removed_pct = 100 * city_q6_removed / city_q6_journey_records
city_q6_bonded = int(city_q6_outcome_counts.get('Recorded exit: Bonded Out - IJ', 0))
city_q6_exit_unknown = int(city_q6_outcome_counts.get('End of available records (exit unknown)', 0))
city_q6_outcome_table_lines = ['| Recorded outcome | Journeys |', '| --- | ---: |']
for outcome, count in city_q6_outcome_counts.items():
    city_outcome_label = str(outcome).removeprefix('Recorded exit: ')
    city_outcome_label = {
        'Bonded Out - IJ': 'Released on bond — immigration judge',
        'Relief Granted by IJ': 'Relief granted by immigration judge',
        'U.S. Marshals or other agency (explain in Detention Comments)': 'U.S. Marshals or other agency',
    }.get(city_outcome_label, city_outcome_label)
    city_q6_outcome_table_lines.append(f'| {city_outcome_label} | {count:,} |')
city_q6_outcome_table_lines.append(f'| **Total** | **{city_q6_journey_records:,}** |')
city_q6_outcome_table_markdown = '\n'.join(city_q6_outcome_table_lines)
city_q6_truncated_paths = int(city_q6_stage_labels['remaining_location'].eq('Later stints (not shown)').sum())
city_q6_north_lake_first = city_q6_canonical_journeys.loc[
    city_q6_canonical_journeys['event_type'].eq('detention')
    & city_q6_canonical_journeys['stop_order'].eq(1)
    & city_q6_canonical_journeys['location'].eq('NORTH LAKE CORRECTIONAL FACILITY'),
    'journey_id',
].nunique()
city_q6_event_dates = pd.concat([
    pd.to_datetime(city_q6_canonical_journeys.loc[city_q6_canonical_journeys['event_type'].eq('detention'), column], utc=True)
    for column in ['entered_at', 'left_at', 'stay_book_out_date_time']
])
city_q6_latest_detention_event = city_q6_event_dates.max().tz_convert('America/Detroit')


# %%
city_q6_summary = render_markdown_template('novi-city-question-3-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
city_report_sections["question_3"] = city_q6_summary
display(Markdown(city_q6_summary))


# %%
total = city_q6_chart_journeys.loc[city_q6_chart_journeys.stop_order.eq(0), "journey_id"].nunique()
city_q6_fig = create_journey_sankey(
    city_q6_flows, total,
    title=f"{CITY_NAME} arrest-to-ICE-detention journeys",
    footnote="Width = arrest journeys. Starts use the recorded arrest landmark type. Gray nodes are recorded outcomes.",
    first_stage_label="Entry location",
)
if city_q6_fig is None:
    raise RuntimeError(f"No flows were available to draw the {LOCALITY_NAME} journey Sankey.")
figman.render(city_q6_fig, CITY_Q6_JOURNEY_FIGURE_PATH.stem)


# %% [markdown] tags=["markdown-template:novi-city-question-3-data-sheet-note", "novi-city-data-guide:06-journeys", "report_internal"]
# #### Question 6 Detention journeys and outcomes
#
# The arrest data sheet `novi_city_arrests` contains one row per arrest record and includes journey information where a journey could be constructed: the starting location, detainer relationship, intermediate locations, and final outcome. The data sheet `novi_city_detention_stints` contains the linked facility stints and transfers.


# %%
city_q6_data_sheet_note = render_markdown_template('novi-city-question-3-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.


# %%
# Four self-contained event tables support the complete Novi report.
from deportation.cafe_tables import (
    build_arrests, build_stints, build_matches,
)
# Keep all available dates for candidate matching; restrict requests only when
# building the reporting-window request sheet. Missing person IDs remain there.
city_handoff_detainers = query(f"""
    SELECT * FROM detainers
    WHERE detention_facility_code = '{DETAINER_FACILITY_CODE}'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
""", con=con)
# Shared field contracts document the common source data and export structure.
from deportation.locality_tables import build_locality_table_specs

city_handoff_tables = {}
city_handoff_table_specs = build_locality_table_specs(
    table_prefix=CITY_TABLE_PREFIX,
    locality_name=LOCALITY_NAME,
    county_name=CITY_NAME,
    jail_name=JAIL_NAME,
)

# This report has no detainer-request sheet or section; the detainer requests are in the Novi PD report.
city_handoff_table_specs.pop("novi_city_detainer_requests")
(city_handoff_tables[CITY_ARRESTS_TABLE], city_handoff_table_specs[CITY_ARRESTS_TABLE]) = build_arrests(
    city_q5_source, city_q6_arrests, city_q6_stage_labels, city_q6_canonical_journeys, table=city_handoff_table_specs[CITY_ARRESTS_TABLE], return_table=True,
)
(city_handoff_tables[CITY_DETENTION_STINTS_TABLE], city_handoff_table_specs[CITY_DETENTION_STINTS_TABLE]) = build_stints(
    city_q6_canonical_journeys, city_handoff_tables[CITY_ARRESTS_TABLE], table=city_handoff_table_specs[CITY_DETENTION_STINTS_TABLE], return_table=True,
)
(city_handoff_tables[CITY_ARREST_DETAINER_MATCHES_TABLE], city_handoff_table_specs[CITY_ARREST_DETAINER_MATCHES_TABLE]) = build_matches(
    city_handoff_tables[CITY_ARRESTS_TABLE], city_handoff_detainers,
    facility_label=JAIL_NAME,
    table=city_handoff_table_specs[CITY_ARREST_DETAINER_MATCHES_TABLE], return_table=True,
)

# Reconcile the exported event rows to every primary report aggregation.
_handoff_arrests = city_handoff_tables[CITY_ARRESTS_TABLE]
assert len(_handoff_arrests) == len(city_q4_arrests)
assert _handoff_arrests.journey_status.eq('Included').sum() == len(city_q6_journeys)
_handoff_arrest_monthly = _handoff_arrests.groupby('apprehension_month').size()
assert _handoff_arrest_monthly.reindex(pd.to_datetime(city_q4_monthly.month).dt.strftime('%Y-%m'), fill_value=0).tolist() == city_q4_monthly.arrest_records.tolist()
_handoff_settings = _handoff_arrests.groupby(['apprehension_month', 'arrest_setting']).size()
_q5_index = pd.MultiIndex.from_arrays([city_q5_long.month.dt.strftime('%Y-%m'), city_q5_long.q5_jail_group])
assert _handoff_settings.reindex(_q5_index, fill_value=0).tolist() == city_q5_long.arrest_records.tolist()

# Preview each data sheet before exporting. The full event rows are retained.
for _sheet_name, _sheet in city_handoff_tables.items():
    print(f'{_sheet_name}: {len(_sheet):,} rows; {len(_sheet.columns)} columns')
    display(_sheet.head(10))


# %%


# %% [markdown] tags=["report_internal"]
# **Generate report and handoff files**
#
# Assemble the report after all three questions have run.


# %% [markdown] tags=["markdown-template:novi-city-faq", "report_internal"]
# ## What happens to people detained in {CITY_NAME}?
#
# **What period does the report cover?** The report covers {REPORTING_PERIOD}. The end date is the last day of the latest complete month in the ICE detainer data; requests are selected by detainer preparation date and arrests by arrest date within that same period. Linked detention records are followed beyond the arrest cutoff and contain events through {city_q6_latest_detention_event:%B %-d, %Y}.
#
#
# **How were {CITY_NAME} arrest incidents identified?** An arrest is included when the recorded apprehension city is Novi, or when the arrest landmark is exactly `NOVI, MI`, among Michigan records not flagged as source duplicates. Records where the two fields disagree (for example a city of Ypsilanti with a Novi landmark) are included and flagged in the data sheet. A city name or landmark alone does not establish where an individual arrest occurred, and this approach does not use the Census place-to-county crosswalk.
#
#
#
#
#
#
#
#
#
# **What does “Other or missing landmark” mean in the arrest-landmark chart?** It groups records whose landmark is blank or names somewhere other than `ERO STREET ARREST` or `NOVI, MI` (for example another city).
#
# **How were landmark types assigned in the arrest chart?** Records are grouped by the exact `event_landmark` text: `NOVI, MI`, `ERO STREET ARREST`, or anything else. No landmark in these records names the Novi Police Department or a jail, so the chart does not claim any arrests took place at a specific facility.
#
# **How were arrest-to-detention journeys identified, and what do they show?** Starting locations use the recorded landmark type described above (`NOVI, MI`, ERO street arrest, or other/missing). A matched detainer does not determine the starting location. Landmark-type starts do not identify a specific facility. Arrests are linked to stays within the source matching window described in the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays). A stay is a continuous detention episode that may contain multiple facility stints; a journey follows one accepted Novi arrest into its linked stay and stints. Journey IDs require a person identifier and source-row coordinates, so arrests missing those fields are excluded from journey construction. Of the {city_q4_records:,} arrest records, {city_q6_excluded_arrests:,} could not be included because the person identifier was missing; excluded records remain included in the arrest totals. A journey may end at apprehension when no stay is linked, and some stays have no successfully matched arrest. Booking can precede the recorded apprehension. Ties or missing event times make event order uncertain; the journey records retain quality flags and the chart uses the constructed event order; source-flagged duplicates are excluded but repeated visits to a facility remain. Later facilities are generally outside {CITY_NAME}. Journey outcomes use a hierarchy of recorded departure, open detention record, recorded release or transfer, and `Unknown` when the fields do not support a clearer label. The charts show recorded administrative sequences, not proof that a detainer or local agency caused an arrest, detention, transfer, release, or departure.


# %% [markdown] tags=["markdown-template:novi-city-guide-methods", "novi-city-data-guide:07-methods", "report_internal"]
# ### Methods and source records
#
# **What period does the report cover?** The report covers {REPORTING_PERIOD}. The end date is the last day of the latest complete month in the ICE detainer data; requests are selected by detainer preparation date and arrests by arrest date within that same period. Linked detention records are followed beyond the arrest cutoff and contain events through {city_q6_latest_detention_event:%B %-d, %Y}.
#
#
# **How were {CITY_NAME} arrest incidents identified?** An arrest is included when the recorded apprehension city is Novi, or when the arrest landmark is exactly `NOVI, MI`, among Michigan records not flagged as source duplicates. Records where the two fields disagree (for example a city of Ypsilanti with a Novi landmark) are included and flagged in the data sheet. A city name or landmark alone does not establish where an individual arrest occurred, and this approach does not use the Census place-to-county crosswalk.
#
#
#
#
#
#
#
#
#
# **What does “Other or missing landmark” mean in the arrest-landmark chart?** It groups records whose landmark is blank or names somewhere other than `ERO STREET ARREST` or `NOVI, MI` (for example another city).
#
# **How were landmark types assigned in the arrest chart?** Records are grouped by the exact `event_landmark` text: `NOVI, MI`, `ERO STREET ARREST`, or anything else. No landmark in these records names the Novi Police Department or a jail, so the chart does not claim any arrests took place at a specific facility.
#
# **How were arrest-to-detention journeys identified, and what do they show?** Starting locations use the recorded landmark type described above (`NOVI, MI`, ERO street arrest, or other/missing). A matched detainer does not determine the starting location. Landmark-type starts do not identify a specific facility. Arrests are linked to stays within the source matching window described in the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays). A stay is a continuous detention episode that may contain multiple facility stints; a journey follows one accepted Novi arrest into its linked stay and stints. Journey IDs require a person identifier and source-row coordinates, so arrests missing those fields are excluded from journey construction. Of the {city_q4_records:,} arrest records, {city_q6_excluded_arrests:,} could not be included because the person identifier was missing; excluded records remain included in the arrest totals. A journey may end at apprehension when no stay is linked, and some stays have no successfully matched arrest. Booking can precede the recorded apprehension. Ties or missing event times make event order uncertain; the journey records retain quality flags and the chart uses the constructed event order; source-flagged duplicates are excluded but repeated visits to a facility remain. Later facilities are generally outside {CITY_NAME}. Journey outcomes use a hierarchy of recorded departure, open detention record, recorded release or transfer, and `Unknown` when the fields do not support a clearer label. The charts show recorded administrative sequences, not proof that a detainer or local agency caused an arrest, detention, transfer, release, or departure. Review `novi_city_arrests` and `novi_city_detention_stints`, including source coordinates, facility codes, and timestamps.
#
# **How can I check the source records behind a classification?** The companion data sheets retain relevant original fields and source file, sheet, and row coordinates. Use `novi_city_detainer_requests` for facility selection and dispositions, `novi_city_arrests` for county and jail classification, and `novi_city_arrest_detainer_matches` for candidate arrest-detainer comparisons. The notebook records the facility and geographic references used for these choices.


# %%
# All three Novi questions have completed report entries by this point.
city_expected_report_keys = [f'question_{number}' for number in range(1, 4)]
city_missing_report_keys = [key for key in city_expected_report_keys if key not in city_report_sections]
if city_missing_report_keys:
    raise RuntimeError(f'Missing {REPORT_NAME} report sections: {city_missing_report_keys}')
city_report_faq = render_markdown_template('novi-city-faq', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
city_report_data_table_lines = [
    '### Data tables',
    '',
    'The analysis is accompanied by three data sheets. Each has one row per event or candidate match at the grain described below. The paired documentation files provide the meaning of every field and how the field was derived. Names are shown without file extensions so they can be used as spreadsheet or document names.',
    '',
]
for _table_name, _table_spec in city_handoff_table_specs.items():
    city_report_data_table_lines.extend([
        f'#### {_table_name}',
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
        '##### Column derivations',
        '',
        _table_spec.docs_to_output(template='* **{{column_name}}**: {{column_derivation}}'),
        '',
    ])
city_report_data_tables = '\n'.join(city_report_data_table_lines).rstrip()


# %% [markdown] tags=["novi-city-data-guide:02-supporting-data", "report_internal"]
# ### Supporting data by report question


# %% [markdown] tags=["novi-city-data-guide:08-data-tables", "report_internal"]
# {city_report_data_tables}


# %%
# Copy the project-maintained Michigan aliases alongside the report outputs so
# readers can review the exact local reference data used for place matching.
ALIAS_EXPORT_PATH = ANALYSIS_DIR / Path(REFERENCE_FILES['michigan_place_aliases']).name
shutil.copy2(REFERENCE_FILES['michigan_place_aliases'], ALIAS_EXPORT_PATH)
print(f'Copied Michigan place aliases to {ALIAS_EXPORT_PATH}')

# Export the validated, previewed sheets. Dates use ISO notation and source
# timestamp timezone offsets remain available in date-time columns.
for _sheet_name, _sheet in city_handoff_tables.items():
    if _sheet_name in city_handoff_table_specs:
        city_handoff_table_specs[_sheet_name].to_csv(_sheet, CITY_HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    else:
        _sheet.to_csv(CITY_HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    print(f'Wrote {CITY_HANDOFF_PATHS[_sheet_name]}')

# Validate handoff outputs after creating the tables in this cell. Figure files
# are produced earlier in the notebook; table files are produced here.
for city_required_path in [*CITY_HANDOFF_PATHS.values(), ALIAS_EXPORT_PATH, CITY_Q4_FIGURE_PATH, CITY_Q5_FIGURE_PATH, CITY_Q6_JOURNEY_FIGURE_PATH]:
    if not city_required_path.is_file():
        raise FileNotFoundError(f'Missing {REPORT_NAME} handoff artifact: {city_required_path}')


# The first production table owns separate definition and derivation documents.
import subprocess

_pandoc = shutil.which("pandoc")
if _pandoc is None:
    raise RuntimeError("Pandoc is required to generate per-table DOCX documentation.")
for _table_name, _table_spec in city_handoff_table_specs.items():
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
    pd_candidates = [
        os.path.join(NOTEBOOK_DIR, "code"),
        os.path.dirname(NOTEBOOK_DIR),
    ]
    NOTEBOOK_DIR = next((p for p in pd_candidates if os.path.isdir(os.path.join(p, "deportation"))), NOTEBOOK_DIR)
if NOTEBOOK_DIR not in sys.path:
    sys.path.insert(0, NOTEBOOK_DIR)

# Read tagged templates from the exact .ipynb being executed (Papermill or VS Code).
REPORT_TEMPLATE_NOTEBOOK_PATH = (
    Path(TEMPLATE_NOTEBOOK_PATH) if TEMPLATE_NOTEBOOK_PATH
    else Path(NOTEBOOK_DIR) / "novi_report.ipynb"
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
PD_TABLE_PREFIX = 'novi_pd'
DETAINER_REQUESTS_TABLE = f"{PD_TABLE_PREFIX}_detainer_requests"
PD_ARRESTS_TABLE = f"{PD_TABLE_PREFIX}_arrests"
PD_DETENTION_STINTS_TABLE = f"{PD_TABLE_PREFIX}_detention_stints"
PD_ARREST_DETAINER_MATCHES_TABLE = f"{PD_TABLE_PREFIX}_arrest_detainer_matches"

ANALYSIS_DIR = OUTPUT_BASE_DIR / 'analysis-novi'
TABLE_DOCS_DIR = ANALYSIS_DIR
PD_REPORT_PATH = ANALYSIS_DIR / 'ANALYSIS-NOVI-PD.md'
Q1_FIGURE_PATH = ANALYSIS_DIR / 'novi_pd_detainer_requests_by_month.png'
Q2_FIGURE_PATH = ANALYSIS_DIR / 'novi_pd_detainer_disposition_groups.png'
Q3_FIGURE_PATH = ANALYSIS_DIR / 'novi_pd_honored_detainers_criminality_by_month.png'
PD_Q4_FIGURE_PATH = ANALYSIS_DIR / 'novi_pd_arrests_by_month.png'
PD_Q5_FIGURE_PATH = ANALYSIS_DIR / 'novi_pd_arrests_by_evidence.png'
PD_Q6_JOURNEY_FIGURE_PATH = ANALYSIS_DIR / 'novi_pd_arrest_detention_journeys_sankey.png'
DETAINER_REQUESTS_PATH = ANALYSIS_DIR / f"{DETAINER_REQUESTS_TABLE}.tsv"
PD_ARRESTS_PATH = ANALYSIS_DIR / f"{PD_ARRESTS_TABLE}.tsv"
PD_DETENTION_STINTS_PATH = ANALYSIS_DIR / f"{PD_DETENTION_STINTS_TABLE}.tsv"
PD_ARREST_DETAINER_MATCHES_PATH = ANALYSIS_DIR / f"{PD_ARREST_DETAINER_MATCHES_TABLE}.tsv"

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
PD_EXPORT_FILES = {
    "novi_arrest_journeys": "novi_arrest_journeys.tsv",
    "four_county_jail_admissions": "four_county_jail_admissions.tsv",
    "facility_daily_population": "facility_daily_population.tsv",
    "novi_detainers": "novi_detainers.tsv",
}
PD_SANKEY_PNG_PATH = os.path.join(EXPORT_DIR, "novi_arrest_journeys_sankey.png")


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
pd_county_locality = Locality(
    county_fips="26125",  # Oakland County; only used for the shared Locality type
    state_abbreviation="MI",
    state_name="MICHIGAN",
    alias_view="mi_place_aliases",
)
novi_city_cohort = get_novi_city_arrests(con)
novi_pd_cohort = get_novi_pd_arrests(con)
pd_cohort_counts = cohort_overlap(novi_city_cohort, novi_pd_cohort)
overlap_both_people = pd_cohort_counts["both_people"]
overlap_city_people = pd_cohort_counts["city_people"]
overlap_pd_people = pd_cohort_counts["pd_people"]

pd_county_candidates = novi_pd_cohort
pd_county_arrests = pd_county_candidates  # helpers already exclude source-flagged duplicates
pd_county_duplicate_arrests = pd_county_arrests.iloc[0:0]
pd_county_ambiguous_arrests = pd_county_arrests.iloc[0:0]

print(f"Accepted {LOCALITY_NAME} {'PD' if True else 'city'} arrest records: {len(pd_county_arrests):,}")
print(pd_cohort_counts)
display(pd_county_arrests.pd_evidence.value_counts().to_frame('records'))
display(pd_county_arrests[["apprehension_date", "apprehension_city_original", "event_landmark", "apprehension_method", "pd_evidence"]].sort_values("apprehension_date"))


# %%
from deportation import summarize_journey_flows
from deportation.journeys import JourneyFacilityKey
from deportation.locality_reports import get_locality_arrest_journeys

pd_county_journeys, pd_invalid_source_rows = get_locality_arrest_journeys(
    pd_county_arrests, pd_county_locality, con=con,
)
print(f"Accepted source arrests excluded from journeys for missing person/source identifiers: {pd_invalid_source_rows:,}")

pd_arrest_stops = pd_county_journeys.loc[pd_county_journeys.stop_order.eq(0)]
pd_journey_quality = pd.Series({
    "Arrest-linked journeys": len(pd_arrest_stops),
    "Distinct people": pd_arrest_stops.person_id.nunique(),
    "Recorded detention stints": pd_county_journeys.event_type.eq("detention").sum(),
    "Arrests without a linked detention stay": pd_arrest_stops.has_detention_stay.eq(False).sum(),
    "Linked stays without matched stints": (pd_arrest_stops.has_detention_stay & pd_arrest_stops.recorded_stints.eq(0)).sum(),
    "Journeys with missing/tied stint entry times": pd_arrest_stops.order_uncertain.sum(),
    "Journeys with booking before apprehension": pd_arrest_stops.booking_before_apprehension.sum(),
    "Journeys with a stint count mismatch": pd_arrest_stops.stint_count_mismatch.sum(),
}, name="Count")
display(pd_journey_quality.to_frame())
pd_preview_ids = pd_arrest_stops.journey_id.head(3)
display(pd_county_journeys.loc[pd_county_journeys.journey_id.isin(pd_preview_ids), [
    "person_id", "journey_id", "stay_id", "stop_order", "event_type", "location",
    "facility_code", "entered_at", "left_at",
]])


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
pd_report_sections = OrderedDict()
months = pd.date_range(START_DATE, END_DATE, freq='MS')

print(f'{REPORT_NAME} reporting window: {START_DATE:%Y-%m-%d} through {END_DATE:%Y-%m-%d}')
print(f'Latest detainer preparation date (all facilities): {latest_detainer_prepare_date:%Y-%m-%d}')
print(f'{REPORT_NAME} output directory: {ANALYSIS_DIR}')

# Question 5 groups arrests by the recorded landmark. Novi arrests are all in one
# city, so the useful distinction is the *kind* of location ICE recorded.
# NOVI-TODO: no Novi landmark names a jail or the police department. "NOVI, MI"
# is a city-level landmark that mostly pairs with CAP Local Incarceration /
# Custodial Arrest methods, which suggests local custody but does not prove it.
PD_Q5_GROUP_NOVI = "local-custody arrest with Novi PD detainer"
PD_Q5_GROUP_STREET = "local-custody arrest, no Novi PD detainer"

PD_HANDOFF_PATHS = OrderedDict([
    (DETAINER_REQUESTS_TABLE, DETAINER_REQUESTS_PATH),
    (PD_ARRESTS_TABLE, PD_ARRESTS_PATH),
    (PD_DETENTION_STINTS_TABLE, PD_DETENTION_STINTS_PATH),
    (PD_ARREST_DETAINER_MATCHES_TABLE, PD_ARREST_DETAINER_MATCHES_PATH),
])


# %% [markdown] tags=["markdown-template:novi-pd-intro"]
# ## What happens to people held by the {JAIL_NAME}?
#
# This part of the report follows ICE detainer requests sent to the {JAIL_NAME} and the ICE arrest records that show Novi Police Department custody, then the detention paths and outcomes that followed. It covers {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}. A detainer request is when ICE asks a jail to continue detaining somebody they would otherwise release, typically so that ICE can pick them up and detain them elsewhere.
#
# This analysis is based on data from the [Deportation Data Project](https://deportationdata.org/); for a detailed description of the data and its definitions see [ICE core data codebook](https://deportationdata.org/docs/ice/codebook).  The first part of this report covers people arrested anywhere in {CITY_NAME}; {overlap_both_people:,} of the {overlap_pd_people:,} people in this part also appear there. For how we identified {JAIL_NAME} custody, along with caveats and limitations, see the frequently asked questions at the end of this document.


# %%
pd_report_intro = render_markdown_template(
    'novi-pd-intro', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH,
)
display(Markdown(pd_report_intro))


# %% [markdown] tags=["report_internal"]
# ### Internal: Prepare detainer request totals
#
# The primary measure is the number of deduplicated detainer requests prepared each month. The monthly data sheet retains distinct identified people, requests without a person identifier, and additional within-month requests as audit fields, but those measures are not mixed into the request-volume chart.
#
#


# %% [markdown]
# ### 1. How many Novi Police Department detainer requests did ICE issue?


# %% [markdown] tags=["markdown-template:novi-pd-question-1-summary"]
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
q1_summary = render_markdown_template('novi-pd-question-1-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
pd_report_sections['question_1'] = q1_summary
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
# ### 2. What dispositions were recorded for the requests?


# %% [markdown] tags=["markdown-template:novi-pd-question-2-summary"]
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
q2_summary = render_markdown_template('novi-pd-question-2-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
pd_report_sections['question_2'] = q2_summary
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


# %% [markdown] tags=["markdown-template:novi-pd-question-2-data-sheet-note", "novi-pd-data-guide:03-detainers", "report_internal"]
# For more details see the data sheet `novi_pd_detainer_requests`, in particular the `detainer_lift_reason` field.
#
# The data sheet `novi_pd_detainer_requests` contains the preparation date and month, exact source criminality label, `criminality_group`, and lift reason for every request.


# %%
q2_data_sheet_note = render_markdown_template('novi-pd-question-2-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.


# %% [markdown]
# ### 3. What criminality classifications were recorded for requests that resulted in ICE custody?


# %% [markdown] tags=["markdown-template:novi-pd-question-3-summary"]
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
q3_summary = render_markdown_template('novi-pd-question-3-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
pd_report_sections['question_3'] = q3_summary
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
# ### 4. How many ICE arrests show Novi Police Department custody?


# %% [markdown] tags=["markdown-template:novi-pd-question-4-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE data contains **{pd_q4_records:,} arrest records ({pd_q4_people:,} people) that show {JAIL_NAME} custody**: local-custody arrests recorded in Novi. Question 5 shows how many of these people also have a {JAIL_NAME} detainer. **{pd_q4_booked_match:,} records have at least one matched {JAIL_NAME} detainer whose recorded lift reason is `Booked into Detention`**; the Deportation Data Project describes that disposition as indicating ICE took custody of the person subject to the detainer.
#
# {overlap_both_people:,} of these people were also arrested in Novi under the city definition used in the first part of this report.
#
# #### How we decided which arrests show {JAIL_NAME} custody
#
# ICE's arrest data does not say where a person was held before ICE took them, and no record names the {JAIL_NAME}. We therefore infer local custody from two recorded fields, and only for arrests in Novi (city or `NOVI, MI` landmark). An arrest counts as **local custody in Novi** when the apprehension method is `CAP Local Incarceration` (ICE's label for taking someone from local custody), or when the method is `Custodial Arrest` and the landmark is exactly `NOVI, MI`. Whether the person also has a {JAIL_NAME} detainer, on any date, is reported separately and is not needed to be counted. Arrests with other landmarks or methods, such as street arrests, are not included. The table shows every Novi arrest record (city or landmark) and whether it was counted here.
#
# {q4_definition_table_markdown}
#
# #### What became of everyone with a {JAIL_NAME} detainer?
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
pd_q4_arrests = pd_county_arrests.loc[
    pd.to_datetime(pd_county_arrests["apprehension_date"], errors="coerce").between(
        START_DATE, END_DATE, inclusive="both"
    )
].copy()
if pd_q4_arrests.empty:
    raise RuntimeError(f"No accepted {CITY_NAME} arrest records are available in the {REPORT_NAME} reporting window.")

pd_q4_arrests["arrest_date"] = pd.to_datetime(pd_q4_arrests["apprehension_date"], errors="coerce")
pd_q4_arrests["month"] = pd_q4_arrests["arrest_date"].dt.to_period("M").dt.to_timestamp()
pd_q4_arrests["arrest_landmark"] = pd_q4_arrests["event_landmark"].fillna("").astype(str).str.strip()
pd_q4_arrests["arrest_city"] = pd_q4_arrests["apprehension_city_common_case"].fillna(
    pd_q4_arrests["apprehension_city_original"]
).fillna("").astype(str).str.strip()
pd_q4_arrests["arrest_method"] = pd_q4_arrests["apprehension_method_simple"].fillna(
    pd_q4_arrests["apprehension_method"]
).fillna("Missing / Unspecified").astype(str).str.strip()
# Custody evidence uses the same rule as the Novi PD cohort (deportation/novi_cohorts.py):
# a local-custody signature in Novi. An earlier copy of Macomb's landmark/method regex
# here disagreed with that rule, so the cohort itself is the single source of truth.
_pd_keys = set(zip(novi_pd_cohort.file_original, novi_pd_cohort.sheet_original, novi_pd_cohort.row_original))
pd_q4_arrests["pd_custody_record"] = [
    key in _pd_keys
    for key in zip(pd_q4_arrests.file_original, pd_q4_arrests.sheet_original, pd_q4_arrests.row_original)
]
pd_q4_arrests["pd_custody_evidence"] = np.where(
    pd_q4_arrests["pd_custody_record"], "local_custody_signature", "no_local_custody_signature")

print(f"{REPORT_NAME} Q4 accepted {CITY_NAME} arrest records: {len(pd_q4_arrests):,}")
print(f"{REPORT_NAME} Q4 identified people: {pd_q4_arrests.unique_identifier.nunique():,}")
print(f"Records with a Novi PD local-custody signature: {int(pd_q4_arrests.pd_custody_record.sum()):,}")


# %%
# Link Novi Police Department detainer requests by person identifier and classify
# the recorded preparation date relative to each arrest date.
pd_q4_detainers = query(f"""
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
pd_q4_detainers["detainer_date"] = pd.to_datetime(pd_q4_detainers["detainer_prepare_date"], errors="coerce")
pd_q4_detainers = pd_q4_detainers.loc[pd_q4_detainers["detainer_date"].notna()].copy()

# Build one compact arrest-level row. Multiple detainers for one person are
# retained as candidate counts and summarized; they are not silently exploded.
_detainers_by_person = {pid: group.sort_values(["detainer_date", "detainer_row_original"], na_position="last")
                        for pid, group in pd_q4_detainers.groupby("unique_identifier", dropna=True)}

def _q4_detainer_link(row):
    pid = row.get("unique_identifier")
    pd_candidates = _detainers_by_person.get(pid, pd.DataFrame()) if pd.notna(pid) and str(pid).strip() else pd.DataFrame()
    if pd_candidates.empty:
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
    dates = pd_candidates["detainer_date"]
    relations = np.select([dates.lt(arrest_date), dates.eq(arrest_date), dates.gt(arrest_date)],
                           ["detainer before arrest", "detainer same date as arrest", "detainer after arrest"],
                           default="detainer date unavailable")
    relation = relations[0] if len(pd_candidates) == 1 else "ambiguous"
    reasons = sorted({str(v).strip() for v in pd_candidates["detainer_lift_reason"].dropna() if str(v).strip()})
    booked = any(v == "Booked into Detention" for v in reasons)
    first = pd_candidates.iloc[0]
    return pd.Series({
        "detainer_match_status": "matched one detainer" if len(pd_candidates) == 1 else "ambiguous multiple detainers",
        "detainer_date_relationship": relation,
        "detainer_candidate_count": int(len(pd_candidates)),
        "detainer_prepare_date": first["detainer_date"],
        "detainer_lift_reason": str(first.get("detainer_lift_reason") or ""),
        "detainer_booked_into_detention": bool(booked),
        "detainer_lift_reasons": "; ".join(reasons),
        "detainer_first_date": dates.min(),
        "detainer_last_date": dates.max(),
    })

pd_q4_arrests = pd.concat([pd_q4_arrests, pd_q4_arrests.apply(_q4_detainer_link, axis=1)], axis=1)
pd_q4_arrests["detainer_booked_outcome"] = np.where(
    pd_q4_arrests["detainer_booked_into_detention"], "Booked into Detention", "Not recorded as booked"
)
print(pd_q4_arrests["detainer_date_relationship"].value_counts(dropna=False).to_string())


# %%
# Question 4 monthly and breakdown data sheets.
pd_q4_monthly = (pd_q4_arrests.groupby("month", as_index=False)
    .agg(
        arrest_records=("unique_identifier", "size"),
        identified_people=("unique_identifier", "nunique"),
        pd_custody_evidence_records=("pd_custody_record", "sum"),
    ))
# Distinct-person counts must be computed with the same row-level filter, not
# by summing monthly distinct values.
pd_q4_monthly["pd_custody_evidence_people"] = [
    pd_q4_arrests.loc[pd_q4_arrests["month"].eq(month) & pd_q4_arrests["pd_custody_record"], "unique_identifier"].nunique()
    for month in pd_q4_monthly["month"]
]
for status, column in [
    ("matched one detainer", "detainer_matched_records"),
    ("ambiguous multiple detainers", "detainer_ambiguous_records"),
    ("no matching detainer", "detainer_no_match_records"),
]:
    pd_q4_monthly[column] = [
        int((pd_q4_arrests.loc[pd_q4_arrests["month"].eq(month), "detainer_match_status"] == status).sum())
        for month in pd_q4_monthly["month"]
    ]
for relation, column in [
    ("detainer before arrest", "detainer_before_arrest_records"),
    ("detainer same date as arrest", "detainer_same_date_records"),
    ("detainer after arrest", "detainer_after_arrest_records"),
    ("ambiguous", "detainer_ambiguous_date_records"),
    ("no matching detainer", "detainer_no_match_date_records"),
]:
    pd_q4_monthly[column] = [
        int((pd_q4_arrests.loc[pd_q4_arrests["month"].eq(month), "detainer_date_relationship"] == relation).sum())
        for month in pd_q4_monthly["month"]
    ]
pd_q4_monthly["month"] = pd_q4_monthly["month"].dt.strftime("%Y-%m-%d")

pd_q4_locations = (pd_q4_arrests.assign(location=pd_q4_arrests["arrest_landmark"].replace("", "Missing / Unspecified"))
    .groupby(["location", "pd_custody_evidence"], as_index=False)
    .agg(arrest_records=("unique_identifier", "size"), identified_people=("unique_identifier", "nunique"))
    .sort_values("arrest_records", ascending=False))
pd_q4_methods = (pd_q4_arrests.assign(method=pd_q4_arrests["arrest_method"].replace("", "Missing / Unspecified"))
    .groupby(["method", "pd_custody_record"], as_index=False)
    .agg(arrest_records=("unique_identifier", "size"), identified_people=("unique_identifier", "nunique"))
    .sort_values("arrest_records", ascending=False))

pd_q4_detail_columns = [
    "unique_identifier", "arrest_date", "month", "arrest_city", "apprehension_state_filled_in",
    "arrest_landmark", "arrest_method", "apprehension_criminality", "pd_custody_evidence", "pd_custody_record",
    "detainer_match_status", "detainer_date_relationship", "detainer_candidate_count",
    "detainer_prepare_date", "detainer_first_date", "detainer_last_date", "detainer_lift_reason",
    "detainer_lift_reasons", "detainer_booked_into_detention", "detainer_booked_outcome",
    "file_original", "sheet_original", "row_original", "duplicate_drop_row",
]
pd_q4_detail = pd_q4_arrests[[c for c in pd_q4_detail_columns if c in pd_q4_arrests.columns]].copy()


# %%
# Record the completed Question 4 narrative.
pd_q4_records = len(pd_q4_arrests)
pd_q4_people = pd_q4_arrests["unique_identifier"].nunique()
pd_q4_local_records = int(pd_q4_arrests["pd_custody_record"].sum())
pd_q4_local_people = pd_q4_arrests.loc[pd_q4_arrests["pd_custody_record"], "unique_identifier"].nunique()
pd_q4_no_match = int(pd_q4_arrests["detainer_match_status"].eq("no matching detainer").sum())
pd_q4_booked_match = int(pd_q4_arrests["detainer_booked_into_detention"].sum())
pd_q4_2026 = pd_q4_arrests.loc[pd_q4_arrests["arrest_date"].dt.year.eq(2026)].copy()
pd_q4_2026_records = len(pd_q4_2026)
pd_q4_2026_people = pd_q4_2026["unique_identifier"].nunique()
pd_q4_relation_table = (pd_q4_arrests["detainer_date_relationship"].value_counts()
                          .rename_axis("Date relationship").rename("Arrest records").to_frame())
pd_q4_location_preview = pd_q4_locations.head(10).to_string(index=False)
pd_q4_method_preview = pd_q4_methods.to_string(index=False)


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
pd_q4_summary = render_markdown_template('novi-pd-question-4-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
pd_report_sections["question_4"] = pd_q4_summary
display(Markdown(pd_q4_summary))


# %%
# Question 4 visualization: monthly Novi arrest-record count.
# The named-facility breakdown is summarized separately in Question 5.
_q4_plot = pd_q4_monthly.copy()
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
figman.render(fig, PD_Q4_FIGURE_PATH.stem)


# %% [markdown] tags=["markdown-template:novi-pd-question-4-data-sheet-note", "novi-pd-data-guide:04-arrests", "report_internal"]
# #### Question 4 Arrests
#
# The `novi_pd_arrests` data sheet preserves the arrest date, normalized city, original landmark, method, person identifier, source coordinates, duplicate flag, detainer candidate count, detainer dates, and recorded lift reasons.


# %%
pd_q4_data_sheet_note = render_markdown_template('novi-pd-question-4-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.


# %% [markdown]
# ### 5. What is the evidence of Novi Police Department custody?


# %% [markdown] tags=["markdown-template:novi-pd-question-5-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE reported **{pd_q5_records:,} arrest records identifying {pd_q5_people:,} distinct people**; {pd_q5_missing_person_ids:,} lack{pd_q5_missing_s} a person identifier.
#
# **{q5_with_detainer_records:,} records ({q5_with_detainer_share:.1f}%) are local-custody arrests that also have a {JAIL_NAME} detainer**, and {q5_no_detainer_records:,} are local-custody arrests with no {JAIL_NAME} detainer. Local custody is inferred from the arrest method and landmark, not stated outright, so this is the least certain part of the cohort.


# %%
# Question 5: classify the Novi arrest cohort by recorded landmark type.
pd_q5_source = pd_q4_arrests.copy()
_landmark = pd_q5_source["arrest_landmark"].fillna("").astype(str).str.upper()
_method = pd_q5_source["arrest_method"].fillna("").astype(str).str.upper()
pd_q5_source["q5_jail_group"] = pd_q5_source["pd_evidence"]
pd_q5_group_order = [PD_Q5_GROUP_NOVI, PD_Q5_GROUP_STREET]


# %%
pd_q5_rows = []
for month in months:
    pd_month_rows = pd_q5_source.loc[pd_q5_source["month"].eq(month)]
    for group in pd_q5_group_order:
        pd_group_rows = pd_month_rows.loc[pd_month_rows["q5_jail_group"].eq(group)]
        pd_q5_rows.append({
            "month": month,
            "q5_jail_group": group,
            "arrest_records": int(len(pd_group_rows)),
            "identified_people": int(pd_group_rows["unique_identifier"].nunique()),
        })
pd_q5_long = pd.DataFrame(pd_q5_rows)
pd_q5_monthly = pd_q5_long.pivot(index="month", columns="q5_jail_group", values="arrest_records").reindex(columns=pd_q5_group_order).fillna(0).astype(int)
pd_q5_monthly["total_arrest_records"] = pd_q5_monthly.sum(axis=1)
pd_q5_monthly = pd_q5_monthly.reset_index()
if int(pd_q5_monthly["total_arrest_records"].sum()) != len(pd_q5_source):
    raise RuntimeError("Question 5 landmark groups do not reconcile to the arrest cohort.")


# %%
# Record the completed Question 5 narrative.
pd_q5_records = int(pd_q5_monthly["total_arrest_records"].sum())
pd_q5_people = pd_q5_source["unique_identifier"].nunique()
pd_q5_missing_person_ids = int(pd_q5_source["unique_identifier"].isna().sum())
pd_q5_missing_s = "s" if pd_q5_missing_person_ids == 1 else ""
q5_with_detainer_records = int(pd_q5_source["q5_jail_group"].eq(PD_Q5_GROUP_NOVI).sum())
q5_no_detainer_records = int(pd_q5_source["q5_jail_group"].eq(PD_Q5_GROUP_STREET).sum())
q5_with_detainer_share = 100 * q5_with_detainer_records / pd_q5_records


# %%
pd_q5_summary = render_markdown_template('novi-pd-question-5-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
pd_report_sections["question_5"] = pd_q5_summary
display(Markdown(pd_q5_summary))


# %%
# Question 5 visualization: monthly arrest records stacked by landmark type.
pd_q5_colors = {PD_Q5_GROUP_NOVI: "#315A7D", PD_Q5_GROUP_STREET: "#D89B4A"}
pd_q5_plot = pd_q5_monthly.set_index("month")[pd_q5_group_order]
fig, ax = plt.subplots(figsize=(12, 5.5))
pd_q5_x = np.arange(len(pd_q5_plot))
pd_q5_bottom = np.zeros(len(pd_q5_plot))
for group in pd_q5_group_order:
    ax.bar(pd_q5_x, pd_q5_plot[group].to_numpy(), bottom=pd_q5_bottom, label=group, color=pd_q5_colors[group], width=0.8)
    pd_q5_bottom += pd_q5_plot[group].to_numpy()
_ticks = pd_q5_x[::3]
ax.set_xticks(_ticks)
ax.set_xticklabels([pd_q5_plot.index[i].strftime("%b\n%Y") for i in _ticks], fontsize=8)
ax.set_title(f"ICE arrest records showing {JAIL_NAME} custody, by type of evidence")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.legend(title="Evidence", loc="upper left")
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
figman.render(fig, PD_Q5_FIGURE_PATH.stem)


# %% [markdown] tags=["markdown-template:novi-pd-question-5-data-sheet-note", "novi-pd-data-guide:05-locations", "report_internal"]
# #### Question 5 Arrest locations
#
# The data sheet `novi_pd_arrests` contains the arrest date, city, underlying landmark, method, person identifier, and source fields.


# %%
pd_q5_data_sheet_note = render_markdown_template('novi-pd-question-5-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.


# %%
# Review each recorded landmark and its landmark-type group in the Section 5 chart.
pd_q5_landmark_review = pd_q5_source.assign(
    arrest_landmark=(pd_q5_source["arrest_landmark"].fillna("").astype(str).str.strip().replace("", "Missing/Unspecified/Other")),
    arrest_method_review=(pd_q5_source["arrest_method"].fillna("").astype(str).str.strip().replace("", "Missing/Unspecified/Other")),
).groupby("arrest_landmark", as_index=False).agg(
    arrest_records=("arrest_landmark", "size"),
    facility_classification=("q5_jail_group", "first"),
    apprehension_methods=("arrest_method_review", lambda values: "; ".join(f"{method}: {count:,}" for method, count in values.value_counts().items())),
).sort_values(["arrest_records", "arrest_landmark"], ascending=[False, True]).reset_index(drop=True)
display(pd_q5_landmark_review)


# %% [markdown]
# ### 6. What happens to people held by the Novi Police Department?


# %% [markdown] tags=["markdown-template:novi-pd-question-6-summary"]
# **{pd_q6_people:,} individuals** enter the ICE deportation pipeline in this analysis, with {q6_with_detainer_starts:,} of their journeys having a Novi PD detainer on record, and {pd_q6_journeys_with_first_detention_stint:,} resulting in ICE detention.
#
# For most people in this group, the detention journey ended in removal: **ICE recorded removals in {pd_q6_removed:,} of the {pd_q6_journey_records:,} journeys ({pd_q6_removed_pct:.1f}%)**. Another {pd_q6_bonded:,} ended with release on bond. Other endings included voluntary departure, court orders, and transfers to another agency. For {pd_q6_exit_unknown:,} journeys, the available records do not show how detention ended.
#
# {pd_q6_outcome_table_markdown}
#
# The analysis period ends on {END_DATE:%B %-d, %Y}. The linked detention records contain events through **{pd_q6_latest_detention_event:%B %-d, %Y}**, the latest event date observed in these records.
#
# The diagram shows the facilities people passed through. **{pd_q6_north_lake_first:,} journeys have North Lake Correctional Facility as their first linked detention stint.** It displays up to three detention stints; {pd_q6_truncated_paths:,} journeys continue into “Later stints (not shown).” Their paths are truncated in the diagram, but their final recorded outcomes are included in the totals above.
#
#


# %%
# Question 6: build one journey per accepted Novi arrest.
# Multiple arrests for the same person remain multiple journeys.
pd_q6_arrests = pd_q4_arrests.copy().reset_index(drop=True)
# Reuse the exact stable journey IDs created by get_arrest_journeys.
_q6_journey_id_by_source = (
    pd_county_journeys[["journey_id", "person_id", "file_original_arrest", "sheet_original_arrest", "row_original_arrest"]]
    .drop_duplicates()
    .set_index(["person_id", "file_original_arrest", "sheet_original_arrest", "row_original_arrest"])["journey_id"]
    .to_dict()
)
pd_q6_arrests["journey_id"] = [
    _q6_journey_id_by_source.get((r.unique_identifier, r.file_original, r.sheet_original, r.row_original))
    for r in pd_q6_arrests.itertuples(index=False)
]
pd_q6_arrests = pd_q6_arrests.loc[pd_q6_arrests["journey_id"].notna()].copy()
if pd_q6_arrests.empty:
    raise RuntimeError(f"No {REPORT_NAME} Question 6 arrests matched the established {LOCALITY_NAME} journey IDs.")
# Journeys start from the type of Novi PD evidence (same grouping as Question 5).
pd_q6_arrests["start_location"] = pd_q6_arrests["pd_evidence"]
pd_q6_arrests["start_location_display"] = pd_q6_arrests["start_location"]

# The canonical linked-stint table is the only journey source for both the
# data sheets and the figure. Preserve ungrouped facility identities here.
_q6_ids = set(pd_q6_arrests['journey_id'])
pd_q6_canonical_journeys = pd_county_journeys.loc[
    pd_county_journeys['journey_id'].isin(_q6_ids)
].copy()
if pd_q6_canonical_journeys.loc[pd_q6_canonical_journeys.stop_order.eq(0), 'journey_id'].nunique() != len(pd_q6_arrests):
    raise RuntimeError('Canonical journey cohort does not reconcile to the accepted journey arrests.')
pd_q6_journeys = pd_q6_arrests.copy()
print(f'Question 6 canonical arrest journeys: {len(pd_q6_journeys):,}')


# %%
# Question 6 Sankey: use the canonical linked-stint journey structure.

# Restrict the established long-form journey table to the Novi arrest cohort.
# This retains every linked detention stint and the shared endpoint logic.
_q6_ids = set(pd_q6_arrests["journey_id"].dropna())
pd_q6_chart_journeys = pd_q6_canonical_journeys.copy()
if pd_q6_chart_journeys.empty:
    raise RuntimeError(f"No established {LOCALITY_NAME} journeys matched the {REPORT_NAME} Question 6 arrest cohort.")

# Replace the apprehension labels and explicitly group the long tail before
# summarizing. Keep Novi Police Department visible independently of the city cutoff.
_q6_start_by_journey = pd_q6_arrests.set_index("journey_id")["start_location_display"].to_dict()
_q6_apprehensions = pd_q6_chart_journeys["event_type"].eq("apprehension")
pd_q6_chart_journeys.loc[_q6_apprehensions, "location"] = pd_q6_chart_journeys.loc[_q6_apprehensions, "journey_id"].map(_q6_start_by_journey)
pd_q6_chart_journeys.loc[_q6_apprehensions, "facility_code"] = None

# Entry labels are the three landmark-type groups; no city grouping is needed.
for idx in pd_q6_chart_journeys.index[_q6_apprehensions]:
    pd_q6_chart_journeys.at[idx, "location"] = f"{pd_q6_chart_journeys.at[idx, 'location']} ({CITY_NAME})"

_q6_detentions = pd_q6_chart_journeys["event_type"].eq("detention")
_q6_detention_rows = pd_q6_chart_journeys.loc[_q6_detentions].copy()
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
        pd_q6_chart_journeys.at[idx, "location"] = f"{row.location} ({state_label})"
    else:
        pd_q6_chart_journeys.at[idx, "location"] = f"Other ({state_label})"
        pd_q6_chart_journeys.at[idx, "facility_code"] = None

# The labels above already perform the desired grouping; a high helper cutoff
# prevents it from replacing those explicit Other (MI)/(Out-of-State) labels.
pd_q6_flows = summarize_journey_flows(pd_q6_chart_journeys, max_stops=3, top_n=100)

from deportation.cafe_tables import canonical_journey_labels
pd_q6_stage_labels = canonical_journey_labels(pd_q6_chart_journeys, pd_q6_flows)


# %%
# Add the completed Question 6 journey narrative.
pd_q6_people = pd_q6_journeys["unique_identifier"].dropna().nunique()
pd_q6_journeys_with_first_detention_stint = pd_q6_chart_journeys.loc[
    pd_q6_chart_journeys["event_type"].eq("detention") & pd_q6_chart_journeys["stop_order"].eq(1), "journey_id"
].nunique()
q6_with_detainer_starts = int(pd_q6_journeys["start_location"].eq(PD_Q5_GROUP_NOVI).sum())
pd_q6_journey_records = len(pd_q6_journeys)
pd_q6_excluded_arrests = len(pd_q4_arrests) - pd_q6_journey_records
if pd_q6_excluded_arrests != int(pd_q4_arrests["unique_identifier"].isna().sum()):
    raise RuntimeError("Excluded journey arrests are not explained by missing person identifiers.")
# Summarize complete journeys, including outcomes beyond the displayed stints.
pd_q6_outcome_counts = pd_q6_stage_labels['journey_outcome'].value_counts()
if int(pd_q6_outcome_counts.sum()) != pd_q6_journey_records:
    raise RuntimeError('Journey outcomes do not reconcile to the journey cohort.')
pd_q6_removed = int(pd_q6_outcome_counts.get('Recorded exit: Removed', 0))
pd_q6_removed_pct = 100 * pd_q6_removed / pd_q6_journey_records
pd_q6_bonded = int(pd_q6_outcome_counts.get('Recorded exit: Bonded Out - IJ', 0))
pd_q6_exit_unknown = int(pd_q6_outcome_counts.get('End of available records (exit unknown)', 0))
pd_q6_outcome_table_lines = ['| Recorded outcome | Journeys |', '| --- | ---: |']
for outcome, count in pd_q6_outcome_counts.items():
    pd_outcome_label = str(outcome).removeprefix('Recorded exit: ')
    pd_outcome_label = {
        'Bonded Out - IJ': 'Released on bond — immigration judge',
        'Relief Granted by IJ': 'Relief granted by immigration judge',
        'U.S. Marshals or other agency (explain in Detention Comments)': 'U.S. Marshals or other agency',
    }.get(pd_outcome_label, pd_outcome_label)
    pd_q6_outcome_table_lines.append(f'| {pd_outcome_label} | {count:,} |')
pd_q6_outcome_table_lines.append(f'| **Total** | **{pd_q6_journey_records:,}** |')
pd_q6_outcome_table_markdown = '\n'.join(pd_q6_outcome_table_lines)
pd_q6_truncated_paths = int(pd_q6_stage_labels['remaining_location'].eq('Later stints (not shown)').sum())
pd_q6_north_lake_first = pd_q6_canonical_journeys.loc[
    pd_q6_canonical_journeys['event_type'].eq('detention')
    & pd_q6_canonical_journeys['stop_order'].eq(1)
    & pd_q6_canonical_journeys['location'].eq('NORTH LAKE CORRECTIONAL FACILITY'),
    'journey_id',
].nunique()
pd_q6_event_dates = pd.concat([
    pd.to_datetime(pd_q6_canonical_journeys.loc[pd_q6_canonical_journeys['event_type'].eq('detention'), column], utc=True)
    for column in ['entered_at', 'left_at', 'stay_book_out_date_time']
])
pd_q6_latest_detention_event = pd_q6_event_dates.max().tz_convert('America/Detroit')


# %%
pd_q6_summary = render_markdown_template('novi-pd-question-6-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
pd_report_sections["question_6"] = pd_q6_summary
display(Markdown(pd_q6_summary))


# %%
total = pd_q6_chart_journeys.loc[pd_q6_chart_journeys.stop_order.eq(0), "journey_id"].nunique()
pd_q6_fig = create_journey_sankey(
    pd_q6_flows, total,
    title=f"{CITY_NAME} arrest-to-ICE-detention journeys",
    footnote="Width = arrest journeys. Starts use the type of Novi PD custody evidence. Gray nodes are recorded outcomes.",
    first_stage_label="Entry location",
)
if pd_q6_fig is None:
    raise RuntimeError(f"No flows were available to draw the {LOCALITY_NAME} journey Sankey.")
figman.render(pd_q6_fig, PD_Q6_JOURNEY_FIGURE_PATH.stem)


# %% [markdown] tags=["markdown-template:novi-pd-question-6-data-sheet-note", "novi-pd-data-guide:06-journeys", "report_internal"]
# #### Question 6 Detention journeys and outcomes
#
# The arrest data sheet `novi_pd_arrests` contains one row per arrest record and includes journey information where a journey could be constructed: the starting location, detainer relationship, intermediate locations, and final outcome. The data sheet `novi_pd_detention_stints` contains the linked facility stints and transfers.


# %%
pd_q6_data_sheet_note = render_markdown_template('novi-pd-question-6-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.


# %%
# Four self-contained event tables support the complete Novi report.
from deportation.cafe_tables import (
    build_detainer_requests, build_arrests, build_stints, build_matches,
)
# Keep all available dates for candidate matching; restrict requests only when
# building the reporting-window request sheet. Missing person IDs remain there.
pd_handoff_detainers = query(f"""
    SELECT * FROM detainers
    WHERE detention_facility_code = '{DETAINER_FACILITY_CODE}'
      AND NOT COALESCE(TRY_CAST(duplicate_drop_row AS BOOLEAN), FALSE)
""", con=con)
# Shared field contracts document the common source data and export structure.
from deportation.locality_tables import build_locality_table_specs

pd_handoff_tables = {}
pd_handoff_table_specs = build_locality_table_specs(
    table_prefix=PD_TABLE_PREFIX,
    locality_name=LOCALITY_NAME,
    county_name=CITY_NAME,
    jail_name=JAIL_NAME,
)

(pd_handoff_tables[DETAINER_REQUESTS_TABLE], pd_handoff_table_specs[DETAINER_REQUESTS_TABLE]) = build_detainer_requests(
    pd_handoff_detainers, START_DATE, END_DATE, table=pd_handoff_table_specs[DETAINER_REQUESTS_TABLE], return_table=True,
)
(pd_handoff_tables[PD_ARRESTS_TABLE], pd_handoff_table_specs[PD_ARRESTS_TABLE]) = build_arrests(
    pd_q5_source, pd_q6_arrests, pd_q6_stage_labels, pd_q6_canonical_journeys, table=pd_handoff_table_specs[PD_ARRESTS_TABLE], return_table=True,
)
(pd_handoff_tables[PD_DETENTION_STINTS_TABLE], pd_handoff_table_specs[PD_DETENTION_STINTS_TABLE]) = build_stints(
    pd_q6_canonical_journeys, pd_handoff_tables[PD_ARRESTS_TABLE], table=pd_handoff_table_specs[PD_DETENTION_STINTS_TABLE], return_table=True,
)
(pd_handoff_tables[PD_ARREST_DETAINER_MATCHES_TABLE], pd_handoff_table_specs[PD_ARREST_DETAINER_MATCHES_TABLE]) = build_matches(
    pd_handoff_tables[PD_ARRESTS_TABLE], pd_handoff_detainers,
    facility_label=JAIL_NAME,
    table=pd_handoff_table_specs[PD_ARREST_DETAINER_MATCHES_TABLE], return_table=True,
)

# Reconcile the exported event rows to every primary report aggregation.
_handoff_requests = pd_handoff_tables[DETAINER_REQUESTS_TABLE]
_handoff_arrests = pd_handoff_tables[PD_ARRESTS_TABLE]
assert len(_handoff_requests) == q1_requests
assert len(_handoff_arrests) == len(pd_q4_arrests)
assert _handoff_arrests.journey_status.eq('Included').sum() == len(pd_q6_journeys)
_handoff_monthly = _handoff_requests.groupby('detainer_prepare_month').size()
assert _handoff_monthly.reindex(q1_monthly.month.dt.strftime('%Y-%m'), fill_value=0).tolist() == q1_monthly.request_count.tolist()
_handoff_groups = _handoff_requests.groupby('disposition_group').size()
assert _handoff_groups.reindex(q2_report_groups.report_group, fill_value=0).tolist() == q2_report_groups.request_count.tolist()
_handoff_criminality = _handoff_requests.loc[_handoff_requests.detainer_lift_reason.eq('Booked into Detention')].groupby(['detainer_prepare_month', 'criminality_group']).size()
_q3_index = pd.MultiIndex.from_arrays([q3_monthly.month.dt.strftime('%Y-%m'), q3_monthly.criminality])
assert _handoff_criminality.reindex(_q3_index, fill_value=0).tolist() == q3_monthly.request_count.tolist()
_handoff_arrest_monthly = _handoff_arrests.groupby('apprehension_month').size()
assert _handoff_arrest_monthly.reindex(pd.to_datetime(pd_q4_monthly.month).dt.strftime('%Y-%m'), fill_value=0).tolist() == pd_q4_monthly.arrest_records.tolist()
_handoff_settings = _handoff_arrests.groupby(['apprehension_month', 'arrest_setting']).size()
_q5_index = pd.MultiIndex.from_arrays([pd_q5_long.month.dt.strftime('%Y-%m'), pd_q5_long.q5_jail_group])
assert _handoff_settings.reindex(_q5_index, fill_value=0).tolist() == pd_q5_long.arrest_records.tolist()

# Preview each data sheet before exporting. The full event rows are retained.
for _sheet_name, _sheet in pd_handoff_tables.items():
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

_example_frame = pd_handoff_tables[DETAINER_REQUESTS_TABLE][[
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


# %% [markdown] tags=["markdown-template:novi-pd-faq", "report_internal"]
# ## What happens to people held by the {JAIL_NAME}?
#
# **What period does the report cover?** The report covers {REPORTING_PERIOD}. The end date is the last day of the latest complete month in the ICE detainer data; requests are selected by detainer preparation date and arrests by arrest date within that same period. Linked detention records are followed beyond the arrest cutoff and contain events through {pd_q6_latest_detention_event:%B %-d, %Y}.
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
# **How were arrest-to-detention journeys identified, and what do they show?** Starting locations use the type of {JAIL_NAME} custody evidence described above. A matched detainer does not determine the starting location. Evidence-type starts do not identify a specific facility. Arrests are linked to stays within the source matching window described in the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays). A stay is a continuous detention episode that may contain multiple facility stints; a journey follows one accepted arrest record into its linked stay and stints. Journey IDs require a person identifier and source-row coordinates, so arrests missing those fields are excluded from journey construction. Of the {pd_q4_records:,} arrest records, {pd_q6_excluded_arrests:,} could not be included because the person identifier was missing; excluded records remain included in the arrest totals. A journey may end at apprehension when no stay is linked, and some stays have no successfully matched arrest. Booking can precede the recorded apprehension. Ties or missing event times make event order uncertain; the journey records retain quality flags and the chart uses the constructed event order; source-flagged duplicates are excluded but repeated visits to a facility remain. Later facilities are generally outside {CITY_NAME}. Journey outcomes use a hierarchy of recorded departure, open detention record, recorded release or transfer, and `Unknown` when the fields do not support a clearer label. The charts show recorded administrative sequences, not proof that a detainer or local agency caused an arrest, detention, transfer, release, or departure.


# %% [markdown] tags=["markdown-template:novi-pd-guide-methods", "novi-pd-data-guide:07-methods", "report_internal"]
# ### Methods and source records
#
# **What period does the report cover?** The report covers {REPORTING_PERIOD}. The end date is the last day of the latest complete month in the ICE detainer data; requests are selected by detainer preparation date and arrests by arrest date within that same period. Linked detention records are followed beyond the arrest cutoff and contain events through {pd_q6_latest_detention_event:%B %-d, %Y}.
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
# **How were arrest-to-detention journeys identified, and what do they show?** Starting locations use the type of {JAIL_NAME} custody evidence described above. A matched detainer does not determine the starting location. Evidence-type starts do not identify a specific facility. Arrests are linked to stays within the source matching window described in the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays). A stay is a continuous detention episode that may contain multiple facility stints; a journey follows one accepted arrest record into its linked stay and stints. Journey IDs require a person identifier and source-row coordinates, so arrests missing those fields are excluded from journey construction. Of the {pd_q4_records:,} arrest records, {pd_q6_excluded_arrests:,} could not be included because the person identifier was missing; excluded records remain included in the arrest totals. A journey may end at apprehension when no stay is linked, and some stays have no successfully matched arrest. Booking can precede the recorded apprehension. Ties or missing event times make event order uncertain; the journey records retain quality flags and the chart uses the constructed event order; source-flagged duplicates are excluded but repeated visits to a facility remain. Later facilities are generally outside {CITY_NAME}. Journey outcomes use a hierarchy of recorded departure, open detention record, recorded release or transfer, and `Unknown` when the fields do not support a clearer label. The charts show recorded administrative sequences, not proof that a detainer or local agency caused an arrest, detention, transfer, release, or departure. Review `novi_pd_arrests` and `novi_pd_detention_stints`, including source coordinates, facility codes, and timestamps.
#
# **How can I check the source records behind a classification?** The companion data sheets retain relevant original fields and source file, sheet, and row coordinates. Use `novi_pd_detainer_requests` for facility selection and dispositions, `novi_pd_arrests` for county and jail classification, and `novi_pd_arrest_detainer_matches` for candidate arrest-detainer comparisons. The notebook records the facility and geographic references used for these choices.


# %%
# All six Novi questions have completed report entries by this point.
pd_expected_report_keys = [f'question_{number}' for number in range(1, 7)]
pd_missing_report_keys = [key for key in pd_expected_report_keys if key not in pd_report_sections]
if pd_missing_report_keys:
    raise RuntimeError(f'Missing {REPORT_NAME} report sections: {pd_missing_report_keys}')
pd_report_faq = render_markdown_template('novi-pd-faq', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
pd_report_data_table_lines = [
    '### Data tables',
    '',
    'The analysis is accompanied by four data sheets. Each has one row per event or candidate match at the grain described below. The paired documentation files provide the meaning of every field and how the field was derived. Names are shown without file extensions so they can be used as spreadsheet or document names.',
    '',
]
for _table_name, _table_spec in pd_handoff_table_specs.items():
    pd_report_data_table_lines.extend([
        f'#### {_table_name}',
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
        '##### Column derivations',
        '',
        _table_spec.docs_to_output(template='* **{{column_name}}**: {{column_derivation}}'),
        '',
    ])
pd_report_data_tables = '\n'.join(pd_report_data_table_lines).rstrip()


# %% [markdown] tags=["novi-pd-data-guide:02-supporting-data", "report_internal"]
# ### Supporting data by report question
#
# #### Questions 1 through 3 Detainer requests and classifications


# %% [markdown] tags=["novi-pd-data-guide:08-data-tables", "report_internal"]
# {pd_report_data_tables}


# %%
# Copy the project-maintained Michigan aliases alongside the report outputs so
# readers can review the exact local reference data used for place matching.
ALIAS_EXPORT_PATH = ANALYSIS_DIR / Path(REFERENCE_FILES['michigan_place_aliases']).name
shutil.copy2(REFERENCE_FILES['michigan_place_aliases'], ALIAS_EXPORT_PATH)
print(f'Copied Michigan place aliases to {ALIAS_EXPORT_PATH}')

# Export the validated, previewed sheets. Dates use ISO notation and source
# timestamp timezone offsets remain available in date-time columns.
for _sheet_name, _sheet in pd_handoff_tables.items():
    if _sheet_name in pd_handoff_table_specs:
        pd_handoff_table_specs[_sheet_name].to_csv(_sheet, PD_HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    else:
        _sheet.to_csv(PD_HANDOFF_PATHS[_sheet_name], sep='\t', index=False)
    print(f'Wrote {PD_HANDOFF_PATHS[_sheet_name]}')

# Validate handoff outputs after creating the tables in this cell. Figure files
# are produced earlier in the notebook; table files are produced here.
for pd_required_path in [*PD_HANDOFF_PATHS.values(), ALIAS_EXPORT_PATH, Q1_FIGURE_PATH, Q2_FIGURE_PATH, Q3_FIGURE_PATH, PD_Q4_FIGURE_PATH, PD_Q5_FIGURE_PATH, PD_Q6_JOURNEY_FIGURE_PATH]:
    if not pd_required_path.is_file():
        raise FileNotFoundError(f'Missing {REPORT_NAME} handoff artifact: {pd_required_path}')


# The first production table owns separate definition and derivation documents.
import subprocess

_pandoc = shutil.which("pandoc")
if _pandoc is None:
    raise RuntimeError("Pandoc is required to generate per-table DOCX documentation.")
for _table_name, _table_spec in pd_handoff_table_specs.items():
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
# # Internal: Combined guide and report output

# %%
display(Markdown('\n\n'.join(['# Frequently asked questions', city_report_faq, pd_report_faq])))

# %%
from deportation.data_methods_export import write_data_and_methods_guide
from deportation.report_templates import render_tagged_markdown_cells

city_guide, pd_guide = (
    '\n\n'.join(text for _, text in sorted(render_tagged_markdown_cells(
        tag, globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH,
    )))
    for tag in ('novi-city-data-guide', 'novi-pd-data-guide')
)
guide_introduction = (
    "# Novi ICE Detentions Data and Methods Guide\n\n"
    f"This guide accompanies “Novi ICE Detentions.” It documents the supporting data for {REPORTING_PERIOD}, "
    "including source selection, field definitions, and derivations. The main report presents the findings and their limitations."
)
GUIDE_PATH, GUIDE_DOCX_PATH = write_data_and_methods_guide(
    '\n\n'.join([guide_introduction, '## What happens to people detained in Novi?', city_guide, f'## What happens to people held by the {JAIL_NAME}?', pd_guide]), ANALYSIS_DIR,
    title='Novi ICE Detentions Data and Methods Guide',
    stem='Novi_ICE_Detentions_Data_and_Methods_Guide',
)
print(f'Wrote {GUIDE_PATH}')
print(f'Wrote {GUIDE_DOCX_PATH}')

# %%
from deportation.novi_report_export import NOVI_CITY_FIGURE_ALT, NOVI_PD_FIGURE_ALT, write_novi_report

REPORT_PATH, REPORT_DOCX_PATH = write_novi_report(
    REPORT_TEMPLATE_NOTEBOOK_PATH, ANALYSIS_DIR,
    report_stem="Novi_ICE_Detentions",
    figure_alt={**NOVI_CITY_FIGURE_ALT, **NOVI_PD_FIGURE_ALT},
)
print(f'Wrote {REPORT_PATH}')
print(f'Wrote {REPORT_DOCX_PATH}')
