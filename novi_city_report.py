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
# # Novi City ICE Data Report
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
    else Path(NOTEBOOK_DIR) / "novi_city_report.ipynb"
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
TABLE_PREFIX = 'novi_city'
ARRESTS_TABLE = f"{TABLE_PREFIX}_arrests"
DETENTION_STINTS_TABLE = f"{TABLE_PREFIX}_detention_stints"
ARREST_DETAINER_MATCHES_TABLE = f"{TABLE_PREFIX}_arrest_detainer_matches"

ANALYSIS_DIR = OUTPUT_BASE_DIR / 'analysis-novi-city'
TABLE_DOCS_DIR = ANALYSIS_DIR
REPORT_PATH = ANALYSIS_DIR / 'ANALYSIS-NOVI-CITY.md'
Q4_FIGURE_PATH = ANALYSIS_DIR / 'novi_city_arrests_by_month.png'
Q5_FIGURE_PATH = ANALYSIS_DIR / 'novi_city_arrests_by_landmark_type.png'
Q6_JOURNEY_FIGURE_PATH = ANALYSIS_DIR / 'novi_city_arrest_detention_journeys_sankey.png'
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
#     has a Novi PD detainer on any date.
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

county_candidates = novi_city_cohort
county_arrests = county_candidates  # helpers already exclude source-flagged duplicates
county_duplicate_arrests = county_arrests.iloc[0:0]
county_ambiguous_arrests = county_arrests.iloc[0:0]

print(f"Accepted {LOCALITY_NAME} {'PD' if False else 'city'} arrest records: {len(county_arrests):,}")
print(cohort_counts)
display(county_arrests.novi_match_basis.value_counts().to_frame('records'))
# Review table: rows where the recorded city and landmark disagree.
display(county_arrests.loc[
    county_arrests.novi_match_basis.ne("city and landmark"),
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
Q5_NOVI_LANDMARK = "NOVI, MI"
Q5_STREET_LANDMARK = "ERO STREET ARREST"
Q5_GROUP_NOVI = "Landmark names Novi"
Q5_GROUP_STREET = "ERO street arrest"
Q5_GROUP_OTHER = "Other or missing landmark"

HANDOFF_PATHS = OrderedDict([
    (ARRESTS_TABLE, ARRESTS_PATH),
    (DETENTION_STINTS_TABLE, DETENTION_STINTS_PATH),
    (ARREST_DETAINER_MATCHES_TABLE, ARREST_DETAINER_MATCHES_PATH),
])

# %% [markdown] tags=["markdown-template:novi-intro"]
# # What happens to people detained in {CITY_NAME}?
#
# This report follows ICE arrest records in {CITY_NAME}, then the detention paths and outcomes that followed. It covers {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}.
#
# This analysis is based on data from the [Deportation Data Project](https://deportationdata.org/); for a detailed description of the data and its definitions see [ICE core data codebook](https://deportationdata.org/docs/ice/codebook).  A companion report covers people held by the {JAIL_NAME}; {overlap_both_people:,} of the {overlap_city_people:,} people in this report also appear in that one. For how we identified arrests in {CITY_NAME}, along with caveats and limitations, see the frequently asked questions at the end of this document.

# %%
report_intro = render_markdown_template(
    'novi-intro', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH,
)
display(Markdown(report_intro))


# %% [markdown]
# ## 1. How many ICE arrests are recorded in Novi?

# %% [markdown] tags=["markdown-template:novi-question-1-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE data contains **{q4_records:,} arrest records assigned to {CITY_NAME} using the recorded apprehension city or landmark**. Question 2 shows the recorded landmarks for these arrests. **{q4_booked_match:,} records have at least one matched {JAIL_NAME} detainer whose recorded lift reason is `Booked into Detention`**; the Deportation Data Project describes that disposition as indicating ICE took custody of the person subject to the detainer.
#
# {overlap_both_people:,} of the {overlap_city_people:,} people were also identified as held by the {JAIL_NAME} in the companion report.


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
q4_summary = render_markdown_template('novi-question-1-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections["question_1"] = q4_summary
display(Markdown(q4_summary))

# %%
# Question 4 visualization: monthly Novi arrest-record count.
# The named-facility breakdown is summarized separately in Question 5.
_q4_plot = q4_monthly.copy()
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
figman.render(fig, Q4_FIGURE_PATH.stem)

# %% [markdown] tags=["markdown-template:novi-question-1-data-sheet-note", "novi-data-guide:04-arrests", "report_internal"]
# ### Question 4 Arrests
#
# The `novi_city_arrests` data sheet preserves the arrest date, normalized city, original landmark, method, person identifier, source coordinates, duplicate flag, detainer candidate count, detainer dates, and recorded lift reasons.

# %%
q4_data_sheet_note = render_markdown_template('novi-question-1-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.




# %% [markdown]
# ## 2. Where in Novi is ICE arresting people?

# %% [markdown] tags=["markdown-template:novi-question-2-summary"]
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE reported **{q5_records:,} arrest records identifying {q5_people:,} distinct people**; {q5_missing_person_ids:,} lack{q5_missing_s} a person identifier.
#
# **{q5_street_records:,} records ({q5_street_share:.1f}%) are labeled `ERO STREET ARREST`**, and **{q5_novi_records:,} ({q5_novi_share:.1f}%) have the city-level landmark `NOVI, MI`**. The remaining {q5_other_records:,} have another landmark or none. No landmark names {JAIL_NAME}, so this report cannot say how many arrests happened at its lockup.
#
# Because every record is in one city, the chart groups records by the kind of location ICE recorded rather than by city.


# %%
# Question 5: classify the Novi arrest cohort by recorded landmark type.
q5_source = q4_arrests.copy()
_landmark = q5_source["arrest_landmark"].fillna("").astype(str).str.upper()
_method = q5_source["arrest_method"].fillna("").astype(str).str.upper()
q5_source["q5_jail_group"] = np.select(
    [_landmark.eq(Q5_NOVI_LANDMARK), _landmark.eq(Q5_STREET_LANDMARK)],
    [Q5_GROUP_NOVI, Q5_GROUP_STREET],
    default=Q5_GROUP_OTHER,
)
q5_group_order = [Q5_GROUP_NOVI, Q5_GROUP_STREET, Q5_GROUP_OTHER]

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
q5_street_records = int(q5_source["q5_jail_group"].eq(Q5_GROUP_STREET).sum())
q5_novi_records = int(q5_source["q5_jail_group"].eq(Q5_GROUP_NOVI).sum())
q5_other_records = int(q5_source["q5_jail_group"].eq(Q5_GROUP_OTHER).sum())
q5_street_share = 100 * q5_street_records / q5_records
q5_novi_share = 100 * q5_novi_records / q5_records
# %%
q5_summary = render_markdown_template('novi-question-2-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections["question_2"] = q5_summary
display(Markdown(q5_summary))

# %%
# Question 5 visualization: monthly arrest records stacked by landmark type.
q5_colors = {Q5_GROUP_NOVI: "#D89B4A", Q5_GROUP_STREET: "#315A7D", Q5_GROUP_OTHER: "#B8C4CE"}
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
ax.set_title(f"ICE arrest records in {CITY_NAME} by recorded landmark type")
ax.set_xlabel("Arrest month")
ax.set_ylabel("Arrest records")
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.legend(title="Recorded landmark", loc="upper left")
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
figman.render(fig, Q5_FIGURE_PATH.stem)

# %% [markdown] tags=["markdown-template:novi-question-2-data-sheet-note", "novi-data-guide:05-locations", "report_internal"]
# ### Question 5 Arrest locations
#
# The data sheet `novi_city_arrests` contains the arrest date, city, underlying landmark, method, person identifier, and source fields.

# %%
q5_data_sheet_note = render_markdown_template('novi-question-2-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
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
# ## 3. What happens to people detained by ICE in Novi?

# %% [markdown] tags=["markdown-template:novi-question-3-summary"]
# **{q6_people:,} individuals** enter the ICE deportation pipeline in this analysis, with {q6_street_starts:,} of their journeys beginning as a recorded ERO street arrest, and {q6_journeys_with_first_detention_stint:,} resulting in ICE detention.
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
# All Novi arrests share one city, so journeys start from the recorded landmark type
# (the same grouping as Question 5) instead of the Macomb city-based entry labels.
_landmark = q6_arrests["arrest_landmark"].fillna("").astype(str).str.upper()
q6_arrests["start_location"] = np.select(
    [_landmark.eq(Q5_NOVI_LANDMARK), _landmark.eq(Q5_STREET_LANDMARK)],
    [Q5_GROUP_NOVI, Q5_GROUP_STREET],
    default=Q5_GROUP_OTHER,
)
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
q6_street_starts = int(q6_journeys["start_location"].eq(Q5_GROUP_STREET).sum())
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
q6_summary = render_markdown_template('novi-question-3-summary', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_sections["question_3"] = q6_summary
display(Markdown(q6_summary))

# %%
total = q6_chart_journeys.loc[q6_chart_journeys.stop_order.eq(0), "journey_id"].nunique()
q6_fig = create_journey_sankey(
    q6_flows, total,
    title=f"{CITY_NAME} arrest-to-ICE-detention journeys",
    footnote="Width = arrest journeys. Starts use the recorded arrest landmark type. Gray nodes are recorded outcomes.",
    first_stage_label="Entry location",
)
if q6_fig is None:
    raise RuntimeError(f"No flows were available to draw the {LOCALITY_NAME} journey Sankey.")
figman.render(q6_fig, Q6_JOURNEY_FIGURE_PATH.stem)

# %% [markdown] tags=["markdown-template:novi-question-3-data-sheet-note", "novi-data-guide:06-journeys", "report_internal"]
# ### Question 6 Detention journeys and outcomes
#
# The arrest data sheet `novi_city_arrests` contains one row per arrest record and includes journey information where a journey could be constructed: the starting location, detainer relationship, intermediate locations, and final outcome. The data sheet `novi_city_detention_stints` contains the linked facility stints and transfers.

# %%
q6_data_sheet_note = render_markdown_template('novi-question-3-data-sheet-note', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
# Included in the companion guide below.

# %%
# Four self-contained event tables support the complete Novi report.
from deportation.cafe_tables import (
    build_arrests, build_stints, build_matches,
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

# This report has no detainer-request sheet or section; the detainer requests are in the Novi PD report.
handoff_table_specs.pop("novi_city_detainer_requests")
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
_handoff_arrests = handoff_tables[ARRESTS_TABLE]
assert len(_handoff_arrests) == len(q4_arrests)
assert _handoff_arrests.journey_status.eq('Included').sum() == len(q6_journeys)
_handoff_arrest_monthly = _handoff_arrests.groupby('apprehension_month').size()
assert _handoff_arrest_monthly.reindex(pd.to_datetime(q4_monthly.month).dt.strftime('%Y-%m'), fill_value=0).tolist() == q4_monthly.arrest_records.tolist()
_handoff_settings = _handoff_arrests.groupby(['apprehension_month', 'arrest_setting']).size()
_q5_index = pd.MultiIndex.from_arrays([q5_long.month.dt.strftime('%Y-%m'), q5_long.q5_jail_group])
assert _handoff_settings.reindex(_q5_index, fill_value=0).tolist() == q5_long.arrest_records.tolist()

# Preview each data sheet before exporting. The full event rows are retained.
for _sheet_name, _sheet in handoff_tables.items():
    print(f'{_sheet_name}: {len(_sheet):,} rows; {len(_sheet.columns)} columns')
    display(_sheet.head(10))


# %%


# %% [markdown] tags=["report_internal"]
# **Generate report and handoff files**
#
# Assemble the report after all three questions have run.

# %% [markdown] tags=["markdown-template:novi-faq", "report_internal"]
# # Frequently asked questions
#
# **What period does the report cover?** The report covers {REPORTING_PERIOD}. The end date is the last day of the latest complete month in the ICE detainer data; requests are selected by detainer preparation date and arrests by arrest date within that same period. Linked detention records are followed beyond the arrest cutoff and contain events through {q6_latest_detention_event:%B %-d, %Y}.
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
# **How were arrest-to-detention journeys identified, and what do they show?** Starting locations use the recorded landmark type described above (`NOVI, MI`, ERO street arrest, or other/missing). A matched detainer does not determine the starting location. Landmark-type starts do not identify a specific facility. Arrests are linked to stays within the source matching window described in the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays). A stay is a continuous detention episode that may contain multiple facility stints; a journey follows one accepted Novi arrest into its linked stay and stints. Journey IDs require a person identifier and source-row coordinates, so arrests missing those fields are excluded from journey construction. Of the {q4_records:,} arrest records, {q6_excluded_arrests:,} could not be included because the person identifier was missing; excluded records remain included in the arrest totals. A journey may end at apprehension when no stay is linked, and some stays have no successfully matched arrest. Booking can precede the recorded apprehension. Ties or missing event times make event order uncertain; the journey records retain quality flags and the chart uses the constructed event order; source-flagged duplicates are excluded but repeated visits to a facility remain. Later facilities are generally outside {CITY_NAME}. Journey outcomes use a hierarchy of recorded departure, open detention record, recorded release or transfer, and `Unknown` when the fields do not support a clearer label. The charts show recorded administrative sequences, not proof that a detainer or local agency caused an arrest, detention, transfer, release, or departure.

# %% [markdown] tags=["markdown-template:novi-guide-methods", "novi-data-guide:07-methods", "report_internal"]
# ## Methods and source records
#
# **What period does the report cover?** The report covers {REPORTING_PERIOD}. The end date is the last day of the latest complete month in the ICE detainer data; requests are selected by detainer preparation date and arrests by arrest date within that same period. Linked detention records are followed beyond the arrest cutoff and contain events through {q6_latest_detention_event:%B %-d, %Y}.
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
# **How were arrest-to-detention journeys identified, and what do they show?** Starting locations use the recorded landmark type described above (`NOVI, MI`, ERO street arrest, or other/missing). A matched detainer does not determine the starting location. Landmark-type starts do not identify a specific facility. Arrests are linked to stays within the source matching window described in the [Deportation Data Project codebook](https://deportationdata.org/docs/ice/codebook.html#arrests-joined-with-detention-stays). A stay is a continuous detention episode that may contain multiple facility stints; a journey follows one accepted Novi arrest into its linked stay and stints. Journey IDs require a person identifier and source-row coordinates, so arrests missing those fields are excluded from journey construction. Of the {q4_records:,} arrest records, {q6_excluded_arrests:,} could not be included because the person identifier was missing; excluded records remain included in the arrest totals. A journey may end at apprehension when no stay is linked, and some stays have no successfully matched arrest. Booking can precede the recorded apprehension. Ties or missing event times make event order uncertain; the journey records retain quality flags and the chart uses the constructed event order; source-flagged duplicates are excluded but repeated visits to a facility remain. Later facilities are generally outside {CITY_NAME}. Journey outcomes use a hierarchy of recorded departure, open detention record, recorded release or transfer, and `Unknown` when the fields do not support a clearer label. The charts show recorded administrative sequences, not proof that a detainer or local agency caused an arrest, detention, transfer, release, or departure. Review `novi_city_arrests` and `novi_city_detention_stints`, including source coordinates, facility codes, and timestamps.
#
# **How can I check the source records behind a classification?** The companion data sheets retain relevant original fields and source file, sheet, and row coordinates. Use `novi_city_detainer_requests` for facility selection and dispositions, `novi_city_arrests` for county and jail classification, and `novi_city_arrest_detainer_matches` for candidate arrest-detainer comparisons. The notebook records the facility and geographic references used for these choices.

# %%
# All three Novi questions have completed report entries by this point.
expected_report_keys = [f'question_{number}' for number in range(1, 4)]
missing_report_keys = [key for key in expected_report_keys if key not in report_sections]
if missing_report_keys:
    raise RuntimeError(f'Missing {REPORT_NAME} report sections: {missing_report_keys}')
report_faq = render_markdown_template('novi-faq', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH)
report_data_table_lines = [
    '## Data tables',
    '',
    'The analysis is accompanied by three data sheets. Each has one row per event or candidate match at the grain described below. The paired documentation files provide the meaning of every field and how the field was derived. Names are shown without file extensions so they can be used as spreadsheet or document names.',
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
for required_path in [*HANDOFF_PATHS.values(), ALIAS_EXPORT_PATH, Q4_FIGURE_PATH, Q5_FIGURE_PATH, Q6_JOURNEY_FIGURE_PATH]:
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
    stem='Novi_City_Data_and_Methods_Guide',
)
print(f'Wrote {GUIDE_PATH}')
print(f'Wrote {GUIDE_DOCX_PATH}')

# %% [markdown] tags=["report_internal"]
# # Internal: Report final output

# %%
from deportation.novi_report_export import NOVI_CITY_FIGURE_ALT, write_novi_report

REPORT_PATH, REPORT_DOCX_PATH = write_novi_report(
    REPORT_TEMPLATE_NOTEBOOK_PATH, ANALYSIS_DIR,
    report_stem="ANALYSIS-NOVI-CITY",
    figure_alt=NOVI_CITY_FIGURE_ALT,
)
print(f'Wrote {REPORT_PATH}')
print(f'Wrote {REPORT_DOCX_PATH}')

# %%
