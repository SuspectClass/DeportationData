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
# # Michigan ICE Detainer Responses
#
# This notebook compares how often Michigan agencies decline ICE detainer requests, using the Oakland County Sheriff's Office (OCSO) as the reference. The focus is the exact ICE-recorded disposition **Detainer Declined by LEA**; every other lift reason is also reported so broader definitions can be checked. Results are inputs to separate research on consequences.
#
# Requests are counted from January 1, 2025 through the latest complete month in the detainer source.

# %% [markdown] tags=["report_internal"]
# ## Internal: Setup

# %% tags=["parameters"]
# A snapshot or automated run injects every value here. Interactively the defaults apply:
# inputs come from the registry's input_root, the report goes to ../exports/analysis-michigan-responses.
PROJECT_ROOT = ".."
INPUT_ROOT = None
OUTPUT_ROOT = None  # the report's own folder, used when AUTOMATED_RUN is True
TEMPLATE_NOTEBOOK_PATH = None  # the .ipynb being executed
REPORT_CONFIG = "config/reports.toml"
REPORT_ID = "analysis-michigan-responses"
AUTOMATED_RUN = False  # True when executed by a snapshot, False in an interactive session
REPRODUCE_PUBLICATION = ""  # the published run the guide tells readers to reproduce; the runner sets it from [storage] guide_location

# %%
import os
import sys
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NOTEBOOK_DIR = os.getcwd()
if not os.path.isdir(os.path.join(NOTEBOOK_DIR, "deportation")):
    candidates = [os.path.join(NOTEBOOK_DIR, "code"), os.path.dirname(NOTEBOOK_DIR)]
    NOTEBOOK_DIR = next((p for p in candidates if os.path.isdir(os.path.join(p, "deportation"))), NOTEBOOK_DIR)
if NOTEBOOK_DIR not in sys.path:
    sys.path.insert(0, NOTEBOOK_DIR)

REPORT_TEMPLATE_NOTEBOOK_PATH = (
    Path(TEMPLATE_NOTEBOOK_PATH) if TEMPLATE_NOTEBOOK_PATH
    else Path(NOTEBOOK_DIR) / "michigan_ice_detainer_responses_report.ipynb"
)

from deportation.config import (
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
from deportation.report_display import emit, markdown
from deportation.report_templates import render_markdown_template, render_tagged_markdown_cells
from deportation.table_metadata import Column, Table
from deportation.analysis import fmt_table
from deportation.refusals import (
    NO_OUTCOME, OUTCOME_GROUP_ORDER,
    lift_reason_bullets, load_michigan_requests, load_post_request_outcomes, register_agency_view,
    summarize_agencies, wilson_interval,
)

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["figure.figsize"] = (11, 6)
plt.rcParams["font.size"] = 11

REPORT_NAME = "Michigan ICE detainer responses"
REFERENCE_AGENCY = "Oakland County"          # OCSO: facility code OAKLAMI
REFERENCE_LABEL = "Oakland County Sheriff's Office (OCSO)"
START_DATE = pd.Timestamp("2025-01-01")
MIN_REQUESTS = 20            # agencies below this are grouped as "Other (<20 requests)" in charts
OUTCOME_HORIZONS_DAYS = (30, 90, 180)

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
    ANALYSIS_DIR = Path(OUTPUT_ROOT)
else:
    ANALYSIS_DIR = output_directory(project_root, report)
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

# Read every input through ReadInputs (an InputFiles that also remembers what was read, for the guide): an automated run records the files named here in the
# manifest (and only these). A missing file fails with its name and the folder searched.
inputs = ReadInputs(input_root, OUTPUT_ROOT if AUTOMATED_RUN else None)
try:
    dataset_paths = {view: str(inputs.file(name)) for view, name in DATASET_INPUTS.items()}
    agency_reference_path = inputs.file(REFERENCE_INPUTS["michigan_detainer_agencies"])
except FileNotFoundError as error:
    raise FileNotFoundError(
        f"{error}\nDownload the Deportation Data Project ICE files from {SOURCE_DATA_URL} "
        "and place the five core Parquet files in parquet/ beside this repository; the reference "
        "files go under data/ (see the README), then rerun the notebook."
    ) from error

figman = FigureManager(number_figures=False)
# Record what each cell displays, so the last cell can write the report.
session = ProjectInteractiveReport(REPORT_TEMPLATE_NOTEBOOK_PATH)

con = get_default_con(dataset_paths)
register_agency_view(con, str(agency_reference_path))

# %% [markdown] tags=["data-guide:introduction", "report_internal"]
# # Michigan ICE Detainer Responses Data and Methods Guide

# %% [markdown] tags=["data-guide:methods", "report_internal"]
# ## Reporting window and request set
#
# The window ends on the last day of the latest complete month in the detainer source (the final month is partial). Duplicate-flagged rows are dropped, as in the Oakland and Macomb reports. Requests carry the reviewed agency assignment from `data/geography/mi_detainer_agencies.csv`.
#
# ### Where the input data came from
#
# The report read only the files listed below. The run's `manifest.json` records each file's SHA-256 and where it came from.
#
# {INPUT_SOURCES}{GUIDE_REPRODUCE_SECTION}

# %%
source_max_date = pd.Timestamp(query("""
    SELECT MAX(CAST(detainer_prepare_date AS DATE)) AS d FROM detainers WHERE facility_state = 'MICHIGAN'
""", con=con)["d"].iloc[0])
END_DATE = (source_max_date.replace(day=1) - pd.Timedelta(days=1))
if END_DATE < START_DATE:
    raise RuntimeError("No complete month of Michigan detainer data on or after the start date.")
ICE_DATA_END = pd.Timestamp(query("SELECT MAX(CAST(apprehension_date AS DATE)) AS d FROM arrests", con=con)["d"].iloc[0])
months = pd.date_range(START_DATE, END_DATE, freq="MS")

all_requests = load_michigan_requests(con, START_DATE, END_DATE)
unreviewed = all_requests.loc[all_requests["facility_not_in_reference"], "detention_facility_code"].unique()
if len(unreviewed):
    raise RuntimeError(f"Facility codes missing from the agency reference file: {sorted(unreviewed)}")

# Local agencies are compared; federal facilities, state prisons, and unresolved codes are reported separately.
requests = all_requests[all_requests["include_in_comparison"]].copy()
excluded_summary = (
    all_requests[~all_requests["include_in_comparison"]]
    .groupby("agency_type").agg(requests=("request_id", "size"), declined=("is_declined", "sum")).reset_index()
)
agency_summary = summarize_agencies(requests, REFERENCE_AGENCY)
ref_row = agency_summary.loc[agency_summary["agency_name"] == REFERENCE_AGENCY].iloc[0]
requests["agency_chart_label"] = np.where(
    requests["agency_name"].map(requests["agency_name"].value_counts()) >= MIN_REQUESTS,
    requests["agency_name"], f"Other (<{MIN_REQUESTS} requests)",
)

REQUESTS_TABLE = "michigan_detainer_requests"
AGENCY_SUMMARY_TABLE = "michigan_agency_refusal_summary"
AGENCY_OUTCOMES_TABLE = "michigan_agency_outcome_groups"
AGENCY_MONTH_TABLE = "michigan_agency_refusals_by_month"
POST_REQUEST_TABLE = "michigan_post_request_outcomes"
CRIMINALITY_TABLE = "michigan_declined_vs_booked_criminality"
SENSITIVITY_TABLE = "michigan_refusal_rate_sensitivity"
OUTPUT_TABLES = {}

print(f"Window: {START_DATE:%Y-%m-%d} through {END_DATE:%Y-%m-%d} (latest request {source_max_date:%Y-%m-%d}; ICE arrests through {ICE_DATA_END:%Y-%m-%d})")
print(f"{len(all_requests):,} Michigan requests; {len(requests):,} to local agencies in {requests['agency_name'].nunique()} agencies")
fmt_table(excluded_summary, title="Requests excluded from agency comparison (not local agencies)")

# %% [markdown] tags=["markdown-template:refusals-intro"]
# # How Michigan agencies respond to ICE detainer requests
#
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE data records **{n_requests:,} detainer requests** to {n_agencies} Michigan local agencies. {REFERENCE_LABEL} received {ref_requests:,} and declined {ref_declined:,} ({ref_share:.1f}%). Across all other local agencies, {other_declined:,} of {other_requests:,} requests were declined ({other_share:.1f}%).
#
# An [immigration detainer](https://www.americanimmigrationcouncil.org/fact-sheet/immigration-detainers-overview/) is a request from ICE that a jail hold someone past their release time, or notify ICE before releasing them, so that ICE can take them into custody.
#
# This analysis is based on data from the [Deportation Data Project](https://deportationdata.org/); for a detailed description of the data and its definitions see [ICE core data codebook](https://deportationdata.org/docs/ice/codebook). Supporting data sheets and field definitions are described in the companion Michigan ICE Detainer Responses Data and Methods Guide. For how requests were counted, along with caveats and limitations, see the frequently asked questions at the end of this document.

# %%
other = agency_summary[agency_summary["agency_name"] != REFERENCE_AGENCY]
intro_values = dict(
    START_DATE=START_DATE, END_DATE=END_DATE, REFERENCE_LABEL=REFERENCE_LABEL,
    n_requests=len(requests), n_agencies=len(agency_summary),
    ref_requests=int(ref_row["requests"]), ref_declined=int(ref_row["declined"]), ref_share=ref_row["declined_share_all"],
    other_requests=int(other["requests"].sum()), other_declined=int(other["declined"].sum()),
    other_share=100 * other["declined"].sum() / other["requests"].sum(),
)
markdown(render_markdown_template("refusals-intro", intro_values, notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "refusals-intro")

# %% [markdown]
# ## What is a Detainer?
#
# An immigration detainer, sometimes called an "immigration hold," is a request from a federal immigration agency, usually U.S. Immigration and Customs Enforcement (ICE), to a jail or other law enforcement agency about a person that the jail or agency is holding and whom the federal agency believes can be deported. It asks the jail or agency to notify ICE before releasing the person, or to hold them for up to 48 hours past the time they would otherwise go free, so that ICE can take them into custody. A detainer is not a judge's order: ICE officers sign it, and although ICE policy requires probable cause and an accompanying administrative warrant, neither is reviewed by a neutral judge. Federal law does not require local agencies to comply, many limit when they will, and courts have found that holding people on detainers can in some circumstances violate state law or the Constitution. A detainer does not mean that a person has been convicted of a crime, is undocumented, or will be deported, and ICE has sometimes issued detainers in error, including against U.S. citizens. (Summarized from the American Immigration Council, [Immigration Detainers: An Overview](https://www.americanimmigrationcouncil.org/fact-sheet/immigration-detainers-overview/).)

# %% [markdown]
# ## 1. How are detainer requests resolved at each agency?

# %%
q1_counts = (
    requests.groupby(["agency_chart_label", "outcome_group"]).size().unstack(fill_value=0)
    .reindex(columns=OUTCOME_GROUP_ORDER, fill_value=0)
)
q1_counts["total"] = q1_counts.sum(axis=1)
q1_counts = q1_counts.sort_values("total", ascending=False)
q1_shares = q1_counts[OUTCOME_GROUP_ORDER].div(q1_counts["total"], axis=0) * 100

q1_all_counts = (
    requests.groupby(["agency_name", "agency_type", "county_name", "outcome_group"]).size().unstack(fill_value=0)
    .reindex(columns=OUTCOME_GROUP_ORDER, fill_value=0).reset_index()
)
q1_all_counts.insert(3, "requests", q1_all_counts[OUTCOME_GROUP_ORDER].sum(axis=1))
q1_all_counts = q1_all_counts.sort_values("requests", ascending=False)
OUTPUT_TABLES[AGENCY_OUTCOMES_TABLE] = q1_all_counts
fmt_table(q1_counts.reset_index(), title="Outcome groups by agency (requests)")

# %% [markdown] tags=["markdown-template:refusals-question-1-summary"]
# The most common recorded result at most agencies is **booked into ICE custody**. At {ref_label}, {ref_booked:,} of {ref_requests:,} requests ({ref_booked_share:.0f}%) were booked into custody. The share with no recorded outcome varies by agency ({min_no:.0f}% to {max_no:.0f}% among agencies with at least {min_requests} requests), so rates are shown with and without those requests.

# %%
big = q1_counts.drop(index=[i for i in q1_counts.index if str(i).startswith("Other")], errors="ignore")
no_share = q1_shares.loc[big.index, NO_OUTCOME]
ref_booked = int(q1_all_counts.loc[q1_all_counts["agency_name"] == REFERENCE_AGENCY, "Booked into ICE custody"].iloc[0])
markdown(render_markdown_template("refusals-question-1-summary", dict(
    ref_label=REFERENCE_LABEL, ref_booked=ref_booked, ref_requests=int(ref_row["requests"]),
    ref_booked_share=100 * ref_booked / ref_row["requests"], min_no=no_share.min(), max_no=no_share.max(),
    min_requests=MIN_REQUESTS), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "refusals-question-1-summary")

# %%
palette = {
    "Booked into ICE custody": "#4c4c4c", "Declined by agency": "#d1495b", "Insufficient notice to ICE": "#edae49",
    "Released or no longer in custody": "#66a182", "Withdrawn by ICE": "#00798c", "Superseded or duplicate": "#b8b8b8",
    "Other lift reason": "#8d6a9f", NO_OUTCOME: "#e6e6e6",
}
plot_shares = q1_shares.head(25).iloc[::-1]
fig, ax = plt.subplots(figsize=(11, max(5, 0.32 * len(plot_shares) + 1.5)))
left = np.zeros(len(plot_shares))
for group in OUTCOME_GROUP_ORDER:
    ax.barh(plot_shares.index, plot_shares[group], left=left, color=palette[group], label=group, edgecolor="white", linewidth=0.5)
    left += plot_shares[group].to_numpy()
ax.set_xlim(0, 100)
ax.set_xlabel("Share of requests (%)")
ax.set_title(f"How Michigan agencies resolved ICE detainer requests, {START_DATE:%b %Y}–{END_DATE:%b %Y}")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False, fontsize=9)
for tick in ax.get_yticklabels():
    if tick.get_text() == REFERENCE_AGENCY:
        tick.set_fontweight("bold")
figman.render(fig, "michigan_detainer_outcomes_by_agency",
               alt_text="How Michigan agencies resolved ICE detainer requests, as a share of each agency's requests")

# %% [markdown]
# ## 2. Which agencies decline detainers more often than OCSO?

# %%
q2 = agency_summary.copy()
q2["meets_min_requests"] = q2["requests"] >= MIN_REQUESTS
q2["significantly_higher_than_reference"] = (
    (q2["declined_share_all"] > ref_row["declined_share_all"]) & (q2["fisher_p_vs_reference"] < 0.05)
)
OUTPUT_TABLES[AGENCY_SUMMARY_TABLE] = q2
fmt_table(
    q2[["agency_name", "requests", "declined", "declined_share_all", "ci_low_all", "ci_high_all",
        "declined_share_resolved", "declined_share_decided", "fisher_p_vs_reference", "significantly_higher_than_reference"]].head(15).round(3),
    title="Agencies ranked by share of requests declined (95% Wilson interval; Fisher exact test vs OCSO)",
)

# %% [markdown] tags=["markdown-template:refusals-question-2-summary"]
# **{n_sig} agencies decline a significantly larger share of requests than {REFERENCE_LABEL}** (Fisher exact p < 0.05): {sig_list}. OCSO declined {ref_declined:,} of {ref_requests:,} requests ({ref_share:.1f}%, 95% interval {ref_lo:.1f}%–{ref_hi:.1f}%). Agencies with only a few requests have wide intervals; rates for agencies below {min_requests} requests should be read as anecdotes.

# %%
sig = q2[q2["significantly_higher_than_reference"]]
sig_list = "; ".join(
    f"{r.agency_name} ({int(r.declined)} of {int(r.requests)}, {r.declined_share_all:.0f}%)" for r in sig.itertuples()
) or "none"
markdown(render_markdown_template("refusals-question-2-summary", dict(
    n_sig=len(sig), REFERENCE_LABEL=REFERENCE_LABEL, sig_list=sig_list, ref_declined=int(ref_row["declined"]),
    ref_requests=int(ref_row["requests"]), ref_share=ref_row["declined_share_all"], ref_lo=ref_row["ci_low_all"],
    ref_hi=ref_row["ci_high_all"], min_requests=MIN_REQUESTS), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "refusals-question-2-summary")

# %%
plot = q2[q2["declined"] > 0].sort_values("declined_share_all").tail(20)
if REFERENCE_AGENCY not in set(plot["agency_name"]):
    plot = pd.concat([q2[q2["agency_name"] == REFERENCE_AGENCY], plot])
fig, ax = plt.subplots(figsize=(11, max(4, 0.4 * len(plot) + 1.5)))
y = np.arange(len(plot))
colors = np.where(plot["agency_name"] == REFERENCE_AGENCY, "#d1495b", np.where(plot["meets_min_requests"], "#00798c", "#9bbec6"))
ax.hlines(y, plot["ci_low_all"], plot["ci_high_all"], color=colors, linewidth=2)
ax.scatter(plot["declined_share_all"], y, color=colors, zorder=3, s=45)
ax.set_yticks(y)
ax.set_yticklabels([f"{n} ({int(d)}/{int(r)})" for n, d, r in zip(plot["agency_name"], plot["declined"], plot["requests"])])
ax.axvline(ref_row["declined_share_all"], color="#d1495b", linestyle=":", linewidth=1)
ax.set_xlabel("Requests declined (% of all requests, 95% interval)")
ax.set_title(f"Michigan agencies that declined ICE detainers, {START_DATE:%b %Y}–{END_DATE:%b %Y}")
ax.text(0.99, 0.02, f"Light blue = fewer than {MIN_REQUESTS} requests. Red = OCSO.", transform=ax.transAxes, ha="right", fontsize=9)
figman.render(fig, "michigan_decline_rates_by_agency",
               alt_text="Share of detainer requests declined by Michigan agencies, with 95% intervals")

# %% [markdown]
# ## 3. Is the pattern consistent over time?

# %%
focus = q2.loc[q2["declined"] >= 5, "agency_name"].tolist()
if REFERENCE_AGENCY not in focus:
    focus.append(REFERENCE_AGENCY)
requests["month_group"] = np.where(requests["agency_name"].isin(focus), requests["agency_name"], "All other agencies")
q3 = (
    requests.groupby(["agency_name", "detainer_prepare_month"])
    .agg(requests=("request_id", "size"), declined=("is_declined", "sum")).reset_index()
    .rename(columns={"detainer_prepare_month": "month"})
)
q3_grid = pd.MultiIndex.from_product([sorted(requests["agency_name"].unique()), months], names=["agency_name", "month"]).to_frame(index=False)
q3 = q3_grid.merge(q3, on=["agency_name", "month"], how="left").fillna({"requests": 0, "declined": 0})
q3[["requests", "declined"]] = q3[["requests", "declined"]].astype(int)
q3["declined_share_all"] = (100 * q3["declined"] / q3["requests"].where(q3["requests"] > 0)).round(1)
OUTPUT_TABLES[AGENCY_MONTH_TABLE] = q3

q3_focus = (
    requests.groupby(["month_group", "detainer_prepare_month"]).agg(requests=("request_id", "size"), declined=("is_declined", "sum"))
    .reset_index()
)
fmt_table(q3_focus.pivot(index="detainer_prepare_month", columns="month_group", values="declined").reindex(months, fill_value=0).reset_index(),
          title="Declined requests by month (focus agencies)")

# %% [markdown] tags=["markdown-template:refusals-question-3-summary"]
# Monthly counts are small, so the chart shows declined requests (not rates) for agencies with at least five declines, plus OCSO. The full agency-by-month table, including requests and rates, is in `{table}`.

# %%
markdown(render_markdown_template("refusals-question-3-summary", dict(table=AGENCY_MONTH_TABLE), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "refusals-question-3-summary")
fig, ax = plt.subplots()
pivot = q3_focus.pivot(index="detainer_prepare_month", columns="month_group", values="declined").reindex(months, fill_value=0).fillna(0)
for column in [c for c in pivot.columns if c != "All other agencies"]:
    ax.plot(pivot.index, pivot[column], marker="o", linewidth=2.5 if column == REFERENCE_AGENCY else 1.5,
            color="#d1495b" if column == REFERENCE_AGENCY else None, label=column)
if "All other agencies" in pivot:
    ax.plot(pivot.index, pivot["All other agencies"], color="#999999", linestyle="--", label="All other agencies")
ax.set_ylabel("Declined detainer requests")
ax.set_xlabel("Detainer preparation month")
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax.set_title("Declined detainer requests by month, Michigan agencies")
ax.legend(frameon=False, fontsize=9)
figman.render(fig, "michigan_declined_requests_by_month",
               alt_text="Declined detainer requests by month for Michigan agencies")

# %% [markdown]
# ## 4. What does ICE data record for people after a declined request?

# %%
post = load_post_request_outcomes(con, requests)
q4 = requests.merge(post, on="request_id", how="left")
q4["identified"] = q4["unique_identifier"].notna()
q4["days_to_first_arrest"] = (q4["first_arrest_date"] - q4["detainer_prepare_date"]).dt.days
q4["days_to_first_stay"] = (q4["first_stay_book_in_date"] - q4["detainer_prepare_date"]).dt.days
for h in OUTCOME_HORIZONS_DAYS:
    q4[f"arrest_within_{h}d"] = q4["days_to_first_arrest"].le(h) & q4["days_to_first_arrest"].notna()
    q4[f"stay_within_{h}d"] = q4["days_to_first_stay"].le(h) & q4["days_to_first_stay"].notna()
max_h = max(OUTCOME_HORIZONS_DAYS)
# Only requests old enough to observe the longest horizon can be compared fairly.
q4["observable_full_horizon"] = q4["detainer_prepare_date"] <= ICE_DATA_END - pd.Timedelta(days=max_h)
q4["later_arrest_recorded"] = q4["arrests_on_or_after"].fillna(0) > 0
q4["later_stay_recorded"] = q4["stays_on_or_after"].fillna(0) > 0
q4["arrest_before_request"] = q4["arrests_before"].fillna(0) > 0

cohort = q4[q4["identified"] & q4["observable_full_horizon"] & q4["outcome_group"].isin(
    ["Declined by agency", "Booked into ICE custody", NO_OUTCOME])]
q4_summary = cohort.groupby("outcome_group").agg(
    requests=("request_id", "size"),
    **{f"arrest_within_{h}d": (f"arrest_within_{h}d", "mean") for h in OUTCOME_HORIZONS_DAYS},
    **{f"stay_within_{h}d": (f"stay_within_{h}d", "mean") for h in OUTCOME_HORIZONS_DAYS},
    median_days_to_arrest=("days_to_first_arrest", "median"),
    arrest_before_request=("arrest_before_request", "mean"),
).reset_index()
for column in q4_summary.columns:
    if column.startswith(("arrest_within", "stay_within", "arrest_before")):
        q4_summary[column] = (100 * q4_summary[column]).round(1)

declined_detail = q4[q4["is_declined"]][[
    "request_id", "agency_name", "detainer_prepare_date", "identified", "observable_full_horizon", "later_arrest_recorded",
    "days_to_first_arrest", "first_arrest_method", "first_arrest_state", "later_stay_recorded", "days_to_first_stay",
    "first_stay_release_reason", "first_stay_final_order", "arrest_before_request",
]].sort_values(["agency_name", "detainer_prepare_date"])
fmt_table(q4_summary, title=f"After the request: share with a later ICE arrest or detention stay (requests at least {max_h} days before {ICE_DATA_END:%Y-%m-%d}; % of requests)")

# %% [markdown] tags=["markdown-template:refusals-question-4-summary"]
# Among {n_dec} identified, fully observable declined requests statewide, **{arr90:.0f}% have a later ICE arrest recorded within 90 days** and {arr180:.0f}% within {max_h} days. For requests booked into ICE custody the corresponding figure is {b_arr180:.0f}% (the booked figure is high by construction because booking usually appears as an arrest). These are descriptive links on a shared person identifier, not evidence that declining caused or prevented any outcome. The request-level table `{table}` lists every request with its later arrests and stays.

# %%
def _pct(group, column):
    row = q4_summary.loc[q4_summary["outcome_group"] == group]
    return float(row[column].iloc[0]) if len(row) else float("nan")

markdown(render_markdown_template("refusals-question-4-summary", dict(
    n_dec=int(q4_summary.loc[q4_summary["outcome_group"] == "Declined by agency", "requests"].sum()),
    arr90=_pct("Declined by agency", "arrest_within_90d"), arr180=_pct("Declined by agency", f"arrest_within_{max_h}d"),
    b_arr180=_pct("Booked into ICE custody", f"arrest_within_{max_h}d"), max_h=max_h, table=POST_REQUEST_TABLE),
    notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "refusals-question-4-summary")
OUTPUT_TABLES[POST_REQUEST_TABLE] = q4[[
    "request_id", "unique_identifier", "agency_name", "detainer_prepare_date", "detainer_lift_reason", "outcome_group",
    "identified", "observable_full_horizon", "arrests_before", "arrests_on_or_after", "first_arrest_date", "days_to_first_arrest",
    "first_arrest_method", "first_arrest_state", "stays_on_or_after", "first_stay_book_in_date", "days_to_first_stay",
    "first_stay_release_reason", "first_stay_final_order", "first_stay_departed_date",
]]

# %%
plot = q4_summary.set_index("outcome_group")[[f"arrest_within_{h}d" for h in OUTCOME_HORIZONS_DAYS]]
plot.columns = [f"within {h} days" for h in OUTCOME_HORIZONS_DAYS]
fig, ax = plt.subplots(figsize=(9, 5))
plot.plot.bar(ax=ax, rot=0, color=["#9bbec6", "#4a8c9b", "#00526a"])
ax.set_ylabel("Requests with a later ICE arrest (%)")
ax.set_xlabel("")
ax.set_title("Later ICE arrest of the same person, by how the detainer request was resolved")
ax.legend(frameon=False)
figman.render(fig, "michigan_post_request_arrests",
               alt_text="Share of requests followed by an ICE arrest within 30, 90 and 180 days, by how the request was resolved")

# %% [markdown]
# ## 5. Do the people differ between declined and honored requests?

# %%
crim_base = requests[requests["outcome_group"].isin(["Declined by agency", "Booked into ICE custody"])].copy()
crim_base["detainer_prepared_criminality"] = crim_base["detainer_prepared_criminality"].fillna("Missing")
crim_base["comparison_group"] = np.where(
    crim_base["outcome_group"] == "Declined by agency", "Declined (all Michigan local agencies)",
    np.where(crim_base["agency_name"] == REFERENCE_AGENCY, "Booked at OCSO", "Booked at other agencies"))
q5 = (
    crim_base.groupby(["comparison_group", "detainer_prepared_criminality"]).size().rename("requests").reset_index()
)
q5["share_of_group"] = (100 * q5["requests"] / q5.groupby("comparison_group")["requests"].transform("sum")).round(1)
OUTPUT_TABLES[CRIMINALITY_TABLE] = q5
fmt_table(q5.pivot(index="detainer_prepared_criminality", columns="comparison_group", values="share_of_group").reset_index(),
          title="Criminality recorded on the detainer at preparation (% of requests in each group)")

# %% [markdown] tags=["markdown-template:refusals-question-5-summary"]
# Criminality is the classification ICE recorded when it prepared the request. Of {ocso_n:,} OCSO requests booked into custody, {ocso_no_conv:.0f}% involved a person with no conviction recorded at preparation (pending charges or immigration violation only). Among {dec_n:,} declined requests, the figure is {dec_no_conv:.0f}%.

# %%
def _share_not_convicted(group):
    sub = crim_base[crim_base["comparison_group"] == group]
    return len(sub), 100 * (sub["detainer_prepared_criminality"] != "1 Convicted Criminal").mean() if len(sub) else float("nan")

ocso_n, ocso_nc = _share_not_convicted("Booked at OCSO")
dec_n, dec_nc = _share_not_convicted("Declined (all Michigan local agencies)")
markdown(render_markdown_template("refusals-question-5-summary", dict(
    ocso_n=ocso_n, ocso_no_conv=ocso_nc, dec_n=dec_n, dec_no_conv=dec_nc), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "refusals-question-5-summary")

# %% [markdown]
# ## 6. How sensitive are the rankings to the definition of "refusal"?

# %%
definitions = {
    "narrow_declined_over_all": ("Declined / all requests", lambda d: d["is_declined"], lambda d: d.index == d.index),
    "declined_over_resolved": ("Declined / requests with a recorded outcome", lambda d: d["is_declined"], lambda d: d["outcome_group"] != NO_OUTCOME),
    "declined_over_decided": ("Declined / (declined + booked)", lambda d: d["is_declined"], lambda d: d["outcome_group"].isin(["Declined by agency", "Booked into ICE custody"])),
    "broad_declined_or_insufficient_notice": ("Declined or insufficient notice / all requests", lambda d: d["outcome_group"].isin(["Declined by agency", "Insufficient notice to ICE"]), lambda d: d.index == d.index),
    "not_booked_among_resolved": ("Not booked / requests with recorded outcome excluding superseded", lambda d: d["outcome_group"].isin(
        ["Declined by agency", "Insufficient notice to ICE", "Released or no longer in custody", "Withdrawn by ICE", "Other lift reason"]),
        lambda d: ~d["outcome_group"].isin([NO_OUTCOME, "Superseded or duplicate"])),
    "hold_requests_only_declined_over_all": ("Declined / all requests, hold requests only (excludes notification-only)", lambda d: d["is_declined"],
        lambda d: d["detainer_type"] == "Detainer request"),
}
rows = []
for key, (label, numerator, universe) in definitions.items():
    for agency, sub in requests.groupby("agency_name"):
        sub_u = sub[universe(sub)]
        n, k = len(sub_u), int(numerator(sub_u).sum())
        lo, hi = wilson_interval(k, n)
        rows.append(dict(definition=key, definition_label=label, agency_name=agency, numerator=k, denominator=n,
                         share=round(100 * k / n, 1) if n else np.nan, ci_low=round(100 * lo, 1), ci_high=round(100 * hi, 1)))
q6 = pd.DataFrame(rows)
q6["rank_among_agencies_min_requests"] = np.nan
eligible = q6["agency_name"].isin(q2.loc[q2["meets_min_requests"], "agency_name"])
q6.loc[eligible, "rank_among_agencies_min_requests"] = q6[eligible].groupby("definition")["share"].rank(ascending=False, method="min")
OUTPUT_TABLES[SENSITIVITY_TABLE] = q6
fmt_table(
    q6[q6["agency_name"].isin(focus)].pivot(index="agency_name", columns="definition", values="share").reset_index(),
    title="Refusal share (%) under each definition, focus agencies",
)

# %% [markdown] tags=["markdown-template:refusals-question-6-summary"]
# Is Washtenaw County the highest-ranked agency (among agencies with at least the minimum request count) under every definition? **{top_consistent}.** The broader "not booked" definition mixes in ICE-side withdrawals and releases, so it should be read as an upper bound rather than as agency refusals. OCSO's share under the broadest definition is {ocso_broad:.1f}%.

# %%
tops = q6[q6["rank_among_agencies_min_requests"] == 1].groupby("definition")["agency_name"].first()
top_consistent = "Yes" if tops.nunique() == 1 and tops.iloc[0] == "Washtenaw County" else "No — top agency by definition: " + "; ".join(f"{d}: {a}" for d, a in tops.items())
ocso_broad = float(q6[(q6["agency_name"] == REFERENCE_AGENCY) & (q6["definition"] == "not_booked_among_resolved")]["share"].iloc[0])
markdown(render_markdown_template("refusals-question-6-summary", dict(
    top_consistent=top_consistent, ocso_broad=ocso_broad), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "refusals-question-6-summary")

# %% [markdown] tags=["markdown-template:refusals-faq"]
# ## Frequently asked questions
#
# **Which requests are counted?** Detainer requests to Michigan facilities that ICE prepared from {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, without the records the source marks as duplicates. The {n_requests:,} requests compared went to local agencies. Another {n_excluded:,} went to federal facilities, state prisons and other places that are not compared.
#
# **What do the recorded outcomes mean?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes `Detainer Lift Reason` as the “reason detainer lifted.” The field records ICE's disposition; DDP cautions that it does not by itself establish local agency policy or action. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say `Booked into Detention` indicates ICE took custody of the person, and `Detainer Declined by LEA` indicates the local agency did not comply with the detainer. The [DDP FAQ](https://deportationdata.org/docs/ice.html) notes that a blank may mean the person remains in criminal custody, the detainer was not honored, or ICE has not yet updated the record. This report groups the reasons as follows:
#
# {outcome_bullets}
#
# **How are requests and people counted?** Each request counts once, so a person with several requests is counted several times. {n_no_id:,} of the compared requests have no person identifier and cannot be linked to later records.
#
# **How is a request assigned to an agency?** By the facility code on the request, using a file this project maintains that names the agency, agency type and county for each code.
#
# **Do later arrests show the effect of declining?** No. Records are linked by person identifier, so they show what ICE recorded later for the same person, not that declining or honoring a request caused it. The comparison uses requests at least {max_h} days before {ICE_DATA_END:%B %-d, %Y}, the last arrest date in the data.
#
# **How should the agency comparison be read?** Many agencies have very few requests, so their rates can change a lot with one request. The significance test compares each agency with {REFERENCE_LABEL} and is not corrected for testing many agencies, so some differences may be due to chance. Requests with no recorded outcome count in the total, which lowers the share declined.
#
# **What does the criminality classification show?** Criminality is the classification ICE recorded when it prepared the request, not an independent finding of this report.

# %%
markdown(render_markdown_template("refusals-faq", dict(
    START_DATE=START_DATE, END_DATE=END_DATE, n_requests=len(requests), n_excluded=len(all_requests) - len(requests),
    n_no_id=int(requests["unique_identifier"].isna().sum()), outcome_bullets=lift_reason_bullets(requests),
    max_h=max_h, ICE_DATA_END=ICE_DATA_END, REFERENCE_LABEL=REFERENCE_LABEL,
), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "refusals-faq")

# %% [markdown] tags=["data-guide:supporting-data", "report_internal"]
# ## Supporting data by report question
#
# `michigan_detainer_requests` has every request and is the base for the other sheets.
#
# - **1. How requests are resolved:** `michigan_agency_outcome_groups`
# - **2. Which agencies decline more often:** `michigan_agency_refusal_summary`
# - **3. Pattern over time:** `michigan_agency_refusals_by_month`
# - **4. What ICE records after a request:** `michigan_post_request_outcomes`
# - **5. Differences between declined and honored requests:** `michigan_declined_vs_booked_criminality`
# - **6. Definitions of refusal:** `michigan_refusal_rate_sensitivity`

# %% [markdown] tags=["data-guide:data-tables", "report_internal"]
# ## Data sheets
#
# Data sheets are written as tab-separated files next to the figures. `michigan_detainer_requests` has one row per retained request and is the base for every other sheet.
#
# {DATA_SHEET_DEFINITIONS}

# %%
request_columns = [
    "request_id", "unique_identifier", "detainer_prepare_date", "detainer_prepare_month", "detainer_lift_reason", "outcome_group",
    "is_declined", "detainer_type", "detainer_prepared_criminality", "detainer_prep_threat_level", "detention_facility_code",
    "detention_facility", "agency_name", "agency_type", "county_fips", "county_name", "include_in_comparison",
    "file_original", "sheet_original", "row_original",
]
OUTPUT_TABLES[REQUESTS_TABLE] = all_requests[request_columns].sort_values(["detainer_prepare_date", "request_id"])
for name, frame in OUTPUT_TABLES.items():
    path = ANALYSIS_DIR / f"{name}.tsv"
    frame.to_csv(path, sep="\t", index=False)
    print(f"{path.name}: {len(frame):,} rows")

# %%
INPUT_SOURCES = inputs.sources_markdown()  # where each input this report read came from, for the guide above
GUIDE_REPRODUCE_REF = "reproduce-v2"  # the tag of this repository that holds the hosted script
GUIDE_REPRODUCE_SECTION = reproduce_section(REPRODUCE_PUBLICATION, GUIDE_REPRODUCE_REF)  # "" unless the run was given a publication

# %%
# Column definitions for the guide. Each sheet is checked against its definition, so a column
# cannot be added, renamed or reordered without documenting it.
def _table(name, grain, columns):
    table = Table(name, grain, artifact=f"{name}.tsv")
    for column, description in columns:
        table.add_column(Column(column, description))
    table.validate(OUTPUT_TABLES[name])
    return table


AGENCY_COLUMNS = {
    "agency_name": "Agency assigned to the facility code in the Michigan agency file.",
    "agency_type": "Kind of agency in that file, such as county jail or municipal police.",
    "county_name": "County of the agency in that file.",
    "requests": "Number of detainer requests.",
}
DATE_NOTE = "Blank when there is none."

table_specs = [
    _table(REQUESTS_TABLE, "One row per retained Michigan detainer request in the window, including facilities left out of the agency comparison.", [
        ("request_id", "Identifier built from the source file, sheet and row."),
        ("unique_identifier", "Anonymized person identifier in the source data. Blank when ICE data gives none."),
        ("detainer_prepare_date", "Date ICE prepared the request."),
        ("detainer_prepare_month", "First day of that month."),
        ("detainer_lift_reason", "Lift reason as ICE recorded it. Blank when none is recorded."),
        ("outcome_group", "The report's grouping of the lift reason."),
        ("is_declined", "True when the lift reason is exactly `Detainer Declined by LEA`."),
        ("detainer_type", "Request type as ICE recorded it."),
        ("detainer_prepared_criminality", "Criminality ICE recorded when it prepared the request."),
        ("detainer_prep_threat_level", "Threat level ICE recorded when it prepared the request."),
        ("detention_facility_code", "Facility code the request was sent to."),
        ("detention_facility", "Facility name the request was sent to."),
        ("agency_name", AGENCY_COLUMNS["agency_name"]),
        ("agency_type", AGENCY_COLUMNS["agency_type"]),
        ("county_fips", "County FIPS code of the agency."),
        ("county_name", AGENCY_COLUMNS["county_name"]),
        ("include_in_comparison", "True when the agency is compared with other local agencies."),
        ("file_original", "Source file of the record."),
        ("sheet_original", "Sheet within that file."),
        ("row_original", "Row within that sheet."),
    ]),
    _table(AGENCY_SUMMARY_TABLE, "One row per compared local agency.", [
        ("agency_name", AGENCY_COLUMNS["agency_name"]),
        ("requests", AGENCY_COLUMNS["requests"]),
        ("declined", "Requests declined."),
        ("booked", "Requests booked into ICE custody."),
        ("no_outcome", "Requests with no recorded lift reason."),
        ("insufficient_notice", "Requests lifted for insufficient notice to ICE."),
        ("identified_people", "Distinct person identifiers."),
        ("resolved", "`requests` minus `no_outcome`."),
        ("decided", "`declined` plus `booked`."),
        ("declined_share_all", "`declined` as a percent of `requests`."),
        ("declined_share_resolved", "`declined` as a percent of `resolved`. Blank when `resolved` is zero."),
        ("declined_share_decided", "`declined` as a percent of `decided`. Blank when `decided` is zero."),
        ("ci_low_all", "Low end of the 95% Wilson interval for `declined_share_all`, in percent."),
        ("ci_high_all", "High end of that interval, in percent."),
        ("fisher_p_vs_reference", f"Two-sided Fisher exact p-value against {REFERENCE_LABEL}, not corrected for testing many agencies. Blank for {REFERENCE_AGENCY}."),
        ("meets_min_requests", f"True when the agency has at least {MIN_REQUESTS} requests."),
        ("significantly_higher_than_reference", f"True when `declined_share_all` is above that of {REFERENCE_LABEL} and the p-value is below 0.05."),
    ]),
    _table(AGENCY_OUTCOMES_TABLE, "One row per compared local agency, with requests counted by outcome group.", [
        *AGENCY_COLUMNS.items(),
        *[(group, f"Requests in the outcome group {group}.") for group in OUTCOME_GROUP_ORDER],
    ]),
    _table(AGENCY_MONTH_TABLE, "One row per compared local agency and month, including months with no requests.", [
        ("agency_name", AGENCY_COLUMNS["agency_name"]),
        ("month", "First day of the month the requests were prepared."),
        ("requests", AGENCY_COLUMNS["requests"]),
        ("declined", "Requests declined."),
        ("declined_share_all", "`declined` as a percent of `requests`. Blank when there are no requests."),
    ]),
    _table(POST_REQUEST_TABLE, "One row per request to a compared local agency, with later ICE records for the same person identifier.", [
        ("request_id", "Same identifier as in the request sheet."),
        ("unique_identifier", "Anonymized person identifier. Blank when ICE data gives none."),
        ("agency_name", AGENCY_COLUMNS["agency_name"]),
        ("detainer_prepare_date", "Date ICE prepared the request."),
        ("detainer_lift_reason", "Lift reason as ICE recorded it."),
        ("outcome_group", "The report's grouping of the lift reason."),
        ("identified", "True when the request has a person identifier."),
        ("observable_full_horizon", f"True when the request is at least {max_h} days before the last arrest date in the data."),
        ("arrests_before", "ICE arrests of the person dated before the request."),
        ("arrests_on_or_after", "ICE arrests of the person dated on or after the request."),
        ("first_arrest_date", f"Date of the first such arrest on or after the request. {DATE_NOTE}"),
        ("days_to_first_arrest", f"Days from the request to that arrest. {DATE_NOTE}"),
        ("first_arrest_method", f"Apprehension method of that arrest. {DATE_NOTE}"),
        ("first_arrest_state", f"State of that arrest. {DATE_NOTE}"),
        ("stays_on_or_after", "Detention stays of the person booked in on or after the request."),
        ("first_stay_book_in_date", f"Book-in date of the first such stay. {DATE_NOTE}"),
        ("days_to_first_stay", f"Days from the request to that book-in. {DATE_NOTE}"),
        ("first_stay_release_reason", f"Release reason of that stay. {DATE_NOTE}"),
        ("first_stay_final_order", f"Whether ICE records a final order for that stay. {DATE_NOTE}"),
        ("first_stay_departed_date", f"Departure date recorded for that stay. {DATE_NOTE}"),
    ]),
    _table(CRIMINALITY_TABLE, "One row per comparison group and recorded criminality, for requests declined or booked into ICE custody.", [
        ("comparison_group", f"Declined by any compared agency, booked at {REFERENCE_LABEL}, or booked at another compared agency."),
        ("detainer_prepared_criminality", "Criminality ICE recorded when it prepared the request."),
        ("requests", AGENCY_COLUMNS["requests"]),
        ("share_of_group", "`requests` as a percent of the comparison group."),
    ]),
    _table(SENSITIVITY_TABLE, "One row per definition of refusal and compared local agency.", [
        ("definition", "Short name of the definition."),
        ("definition_label", "What is divided by what."),
        ("agency_name", AGENCY_COLUMNS["agency_name"]),
        ("numerator", "Requests counted as refusals under the definition."),
        ("denominator", "Requests the definition is measured against."),
        ("share", "`numerator` as a percent of `denominator`. Blank when `denominator` is zero."),
        ("ci_low", "Low end of the 95% Wilson interval, in percent."),
        ("ci_high", "High end of that interval, in percent."),
        ("rank_among_agencies_min_requests", f"Rank of `share` among agencies with at least {MIN_REQUESTS} requests, highest first. Blank for the others."),
    ]),
]
DATA_SHEET_DEFINITIONS = "\n\n".join(f"### {table.name}\n\n{table.guide_markdown()}" for table in table_specs)

# %%
# Render after all calculations; the exporter writes the companion guide from these sections.
for section_name, section_text in render_tagged_markdown_cells(
    'data-guide', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH,
):
    emit({"kind": "guide", "name": section_name, "text": section_text}, **{"text/markdown": section_text})

# %% [markdown] tags=["report_internal"]
# # Internal: Report final output

# %% tags=["report_internal"]
session.write(report, ANALYSIS_DIR, guide_stem='Michigan_ICE_Detainer_Responses_Data_and_Methods_Guide')
