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
# # ICE Detainer Responses: Oakland vs. Washtenaw
#
# This notebook compares how Washtenaw and Oakland counties respond to ICE detainer requests and what happens to the people those requests name. It asks three questions: (1) how often each county *accepted* detainers month by month, (2) how often individuals who were the subject of a detainer request were later detained by ICE, and (3) how many fewer of Oakland's detainered individuals would have been detained had Oakland's detainers ended in detention at Washtenaw's rate.
#
# Requests are counted from January 1, 2025 through the latest complete month in the detainer source.

# %% [markdown] tags=["report_internal"]
# ## Internal: Setup

# %% tags=["parameters"]
# A snapshot or automated run injects every value here. Interactively the defaults apply:
# inputs come from the registry's input_root, the report goes to ../exports/analysis-oakland-vs-washtenaw-responses.
PROJECT_ROOT = ".."
INPUT_ROOT = None
OUTPUT_ROOT = None  # the report's own folder, used when AUTOMATED_RUN is True
TEMPLATE_NOTEBOOK_PATH = None  # the .ipynb being executed
REPORT_CONFIG = "config/reports.toml"
REPORT_ID = "analysis-oakland-vs-washtenaw-responses"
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
    else Path(NOTEBOOK_DIR) / "ice_detainer_responses_oakland_vs_washtenaw_report.ipynb"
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
from deportation.table_metadata import Column, Table
from deportation.guide_reproduce import reproduce_section
from deportation.report_adapter import ProjectInteractiveReport
from deportation.report_display import emit, markdown
from deportation.report_templates import render_markdown_template, render_tagged_markdown_cells
from deportation.analysis import fmt_table
from deportation.refusals import (
    NO_OUTCOME,
    fisher_p_vs_reference, lift_reason_bullets, load_michigan_requests, load_post_request_outcomes,
    register_agency_view, wilson_interval,
)

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["figure.figsize"] = (11, 6)
plt.rcParams["font.size"] = 11

REPORT_NAME = "ICE detainer responses, Oakland vs. Washtenaw"
WASHTENAW = "Washtenaw County"
OAKLAND = "Oakland County"
COUNTY_FIPS = {WASHTENAW: "26161", OAKLAND: "26125"}
COUNTY_COLORS = {WASHTENAW: "#00798c", OAKLAND: "#d1495b"}
COUNTY_ORDER = [WASHTENAW, OAKLAND]
BOOKED_GROUP = "Booked into ICE custody"
START_DATE = pd.Timestamp("2025-01-01")
DETENTION_HORIZON_DAYS = 30          # primary follow-up window for "was detained": keeps the cohort current (90 and 180 days are sensitivity checks)
SENSITIVITY_HORIZONS_DAYS = (30, 90, 180)
BLANK_OUTCOME_RECENT_FROM = pd.Timestamp("2025-12-01")   # Washtenaw blank outcomes cluster from this month on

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

OUTPUT_TABLES = {}

# %% [markdown] tags=["data-guide:introduction", "report_internal"]
# # ICE Detainer Responses: Oakland vs. Washtenaw Data and Methods Guide

# %% [markdown] tags=["data-guide:methods", "report_internal"]
# ## Reporting window and request set
#
# The window ends on the last day of the latest complete month in the detainer source (the final month is partial). Duplicate-flagged rows are dropped, as in the other Michigan reports. Each request carries the reviewed agency assignment from `data/geography/mi_detainer_agencies.csv`. A county's requests are all requests to **local agencies in that county** that the reference file marks for comparison (sheriff, municipal police, state police); federal facilities such as the Milan correctional institution and state prisons are excluded and listed below.
#
# {EXCLUDED_REQUESTS}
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
STAY_DATA_END = pd.Timestamp(query("SELECT MAX(CAST(stay_book_in_date_time AS DATE)) AS d FROM detention_stays", con=con)["d"].iloc[0])
months = pd.date_range(START_DATE, END_DATE, freq="MS")

all_requests = load_michigan_requests(con, START_DATE, END_DATE)
unreviewed = all_requests.loc[all_requests["facility_not_in_reference"], "detention_facility_code"].unique()
if len(unreviewed):
    raise RuntimeError(f"Facility codes missing from the agency reference file: {sorted(unreviewed)}")

in_counties = all_requests["county_fips"].isin(COUNTY_FIPS.values())
excluded_summary = (
    all_requests[in_counties & ~all_requests["include_in_comparison"]]
    .groupby(["county_name", "agency_type"]).agg(requests=("request_id", "size")).reset_index()
)
requests = all_requests[in_counties & all_requests["include_in_comparison"]].copy()
requests["is_booked"] = requests["outcome_group"].eq(BOOKED_GROUP)
requests["is_no_outcome"] = requests["outcome_group"].eq(NO_OUTCOME)
if set(requests["county_name"]) != set(COUNTY_ORDER):
    raise RuntimeError(f"Expected requests in both counties, found {sorted(set(requests['county_name']))}")

print(f"Window: {START_DATE:%Y-%m-%d} through {END_DATE:%Y-%m-%d} (latest request {source_max_date:%Y-%m-%d}; latest detention book-in {STAY_DATA_END:%Y-%m-%d})")
print(requests.groupby("county_name").size().rename("local-agency requests").to_string())
fmt_table(excluded_summary, title="Requests excluded from the county comparison (not local agencies)")
# The same list, for the guide above.
EXCLUDED_REQUESTS = "\n".join(
    ["| County | Agency type | Requests |", "| --- | --- | --- |"]
    + [f"| {r.county_name} | {r.agency_type.replace('_', ' ')} | {r.requests:,} |" for r in excluded_summary.itertuples()]
) if len(excluded_summary) else "No requests in these counties were excluded."

# %% [markdown] tags=["markdown-template:comparison-intro"]
# # ICE Detainer Responses: Oakland vs. Washtenaw
#
# From {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, ICE data records **{w_requests:,} detainer requests to local agencies in Washtenaw County** and **{o_requests:,} to local agencies in Oakland County**. A request counts as *accepted* when ICE recorded the disposition "Booked into Detention", and as *declined* when it recorded "Detainer Declined by LEA". A person counts as *detained* if the same person identifier has an ICE detention stay that begins within {horizon} days of that person's first request in the county.
#
# An [immigration detainer](https://www.americanimmigrationcouncil.org/fact-sheet/immigration-detainers-overview/) is a request from ICE that a jail hold someone past their release time, or notify ICE before releasing them, so that ICE can take them into custody.
#
# This analysis is based on data from the [Deportation Data Project](https://deportationdata.org/); for a detailed description of the data and its definitions see [ICE core data codebook](https://deportationdata.org/docs/ice/codebook). Supporting data sheets and field definitions are described in the companion ICE Detainer Responses: Oakland vs. Washtenaw Data and Methods Guide. For how requests were counted, along with caveats and limitations, see the frequently asked questions at the end of this document.

# %%
markdown(render_markdown_template("comparison-intro", dict(
    START_DATE=START_DATE, END_DATE=END_DATE, horizon=DETENTION_HORIZON_DAYS,
    w_requests=int((requests["county_name"] == WASHTENAW).sum()),
    o_requests=int((requests["county_name"] == OAKLAND).sum())), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "comparison-intro")

# %% [markdown]
# ## What is a Detainer?
#
# An immigration detainer, sometimes called an "immigration hold," is a request from a federal immigration agency, usually U.S. Immigration and Customs Enforcement (ICE), to a jail or other law enforcement agency about a person that the jail or agency is holding and whom the federal agency believes can be deported. It asks the jail or agency to notify ICE before releasing the person, or to hold them for up to 48 hours past the time they would otherwise go free, so that ICE can take them into custody. A detainer is not a judge's order: ICE officers sign it, and although ICE policy requires probable cause and an accompanying administrative warrant, neither is reviewed by a neutral judge. Federal law does not require local agencies to comply, many limit when they will, and courts have found that holding people on detainers can in some circumstances violate state law or the Constitution. A detainer does not mean that a person has been convicted of a crime, is undocumented, or will be deported, and ICE has sometimes issued detainers in error, including against U.S. citizens. (Summarized from the American Immigration Council, [Immigration Detainers: An Overview](https://www.americanimmigrationcouncil.org/fact-sheet/immigration-detainers-overview/).)

# %% [markdown]
# ## 1. How does the detainer acceptance rate compare by month?

# %%
def acceptance_summary(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Per-county acceptance counts and rates (with Wilson intervals) for one request subset."""
    rows = []
    for county in COUNTY_ORDER:
        sub = df[df["county_name"] == county]
        n, booked, declined = len(sub), int(sub["is_booked"].sum()), int(sub["is_declined"].sum())
        decided = booked + declined
        lo_all, hi_all = wilson_interval(booked, n)
        lo_dec, hi_dec = wilson_interval(booked, decided)
        rows.append(dict(
            subset=label, county_name=county, requests=n, booked=booked, declined=declined,
            no_outcome=int(sub["is_no_outcome"].sum()), decided=decided,
            accepted_share_all=100 * booked / n if n else np.nan, ci_low_all=100 * lo_all, ci_high_all=100 * hi_all,
            accepted_share_decided=100 * booked / decided if decided else np.nan, ci_low_decided=100 * lo_dec, ci_high_decided=100 * hi_dec,
        ))
    out = pd.DataFrame(rows)
    w, o = out.set_index("county_name").loc[WASHTENAW], out.set_index("county_name").loc[OAKLAND]
    p_all = fisher_p_vs_reference(int(w["booked"]), int(w["requests"]), int(o["booked"]), int(o["requests"]))
    p_dec = fisher_p_vs_reference(int(w["booked"]), int(w["decided"]), int(o["booked"]), int(o["decided"]))
    out["fisher_p_all"] = p_all
    out["fisher_p_decided"] = p_dec
    return out

q1_monthly = (
    requests.groupby(["county_name", "detainer_prepare_month"])
    .agg(requests=("request_id", "size"), booked=("is_booked", "sum"), declined=("is_declined", "sum"),
         no_outcome=("is_no_outcome", "sum")).reset_index()
    .rename(columns={"detainer_prepare_month": "month"})
)
q1_grid = pd.MultiIndex.from_product([COUNTY_ORDER, months], names=["county_name", "month"]).to_frame(index=False)
q1_monthly = q1_grid.merge(q1_monthly, on=["county_name", "month"], how="left").fillna(0)
count_cols = ["requests", "booked", "declined", "no_outcome"]
q1_monthly[count_cols] = q1_monthly[count_cols].astype(int)
q1_monthly["decided"] = q1_monthly["booked"] + q1_monthly["declined"]
q1_monthly["accepted_share_all"] = (100 * q1_monthly["booked"] / q1_monthly["requests"].where(q1_monthly["requests"] > 0)).round(1)
q1_monthly["accepted_share_decided"] = (100 * q1_monthly["booked"] / q1_monthly["decided"].where(q1_monthly["decided"] > 0)).round(1)
OUTPUT_TABLES["washtenaw_oakland_acceptance_by_month"] = q1_monthly

q1_overall = pd.concat([
    acceptance_summary(requests, "All local-agency requests"),
    acceptance_summary(requests[requests["detainer_type"] == "Detainer request"], "Hold requests only (excludes advance-notification requests)"),
    acceptance_summary(requests[requests["agency_type"] == "county_jail_sheriff"], "County sheriff only"),
], ignore_index=True)
OUTPUT_TABLES["washtenaw_oakland_acceptance_overall"] = q1_overall

fmt_table(
    q1_monthly.pivot(index="month", columns="county_name", values=["requests", "booked", "declined", "no_outcome"]).reset_index(),
    title="Detainer requests by month and ICE-recorded outcome",
)
fmt_table(
    q1_overall[["subset", "county_name", "requests", "booked", "declined", "no_outcome", "accepted_share_all",
                "accepted_share_decided", "fisher_p_all", "fisher_p_decided"]].round(4),
    title="Acceptance over the whole window (accepted = booked into ICE custody)",
)

# %% [markdown] tags=["markdown-template:comparison-question-1-summary"]
# Over the whole window, Oakland accepted **{o_booked:,} of {o_requests:,} requests ({o_all:.0f}%)** and Washtenaw accepted **{w_booked:,} of {w_requests:,} ({w_all:.0f}%)**. Washtenaw declined {w_declined:,} requests; Oakland declined {o_declined:,}. Counting only requests where ICE recorded either a booking or a decline (the two outcomes that reflect the county's own choice), the acceptance rates are {o_dec:.0f}% in Oakland and {w_dec:.0f}% in Washtenaw (Fisher exact p {p_dec:.1e}).
#
# **Caveat on blank outcomes.** ICE recorded no outcome for {w_blank:,} of Washtenaw's requests ({w_blank_share:.0f}%) versus {o_blank:,} of Oakland's ({o_blank_share:.0f}%), and {w_blank_recent:,} of Washtenaw's blanks are from {recent_from:%B %Y} onward. The drop in Washtenaw's recorded declines in recent months is therefore mostly requests with no recorded outcome; the data cannot show whether those were declined, honored, or still pending. Because the chart below counts every request in the denominator, blanks can only lower a county's line, and Washtenaw's accepted share is at or near zero in nearly every month either way. Washtenaw's monthly request counts are small (at most {w_max_month} in any month), so single months are noisy.

# %%
overall = q1_overall[q1_overall["subset"] == "All local-agency requests"].set_index("county_name")
w, o = overall.loc[WASHTENAW], overall.loc[OAKLAND]
w_req = requests[requests["county_name"] == WASHTENAW]
markdown(render_markdown_template("comparison-question-1-summary", dict(
    o_booked=int(o["booked"]), o_requests=int(o["requests"]), o_all=o["accepted_share_all"], o_declined=int(o["declined"]),
    w_booked=int(w["booked"]), w_requests=int(w["requests"]), w_all=w["accepted_share_all"], w_declined=int(w["declined"]),
    o_dec=o["accepted_share_decided"], w_dec=w["accepted_share_decided"], p_dec=w["fisher_p_decided"],
    w_blank=int(w["no_outcome"]), w_blank_share=100 * w["no_outcome"] / w["requests"],
    o_blank=int(o["no_outcome"]), o_blank_share=100 * o["no_outcome"] / o["requests"],
    w_blank_recent=int((w_req["is_no_outcome"] & (w_req["detainer_prepare_month"] >= BLANK_OUTCOME_RECENT_FROM)).sum()),
    recent_from=BLANK_OUTCOME_RECENT_FROM, w_max_month=int(q1_monthly.loc[q1_monthly["county_name"] == WASHTENAW, "requests"].max()),
), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "comparison-question-1-summary")

# %%
fig, ax = plt.subplots(figsize=(11, 5.5))
for county in COUNTY_ORDER:
    sub = q1_monthly[q1_monthly["county_name"] == county]
    ax.plot(sub["month"], sub["accepted_share_all"], marker="o", linewidth=2, color=COUNTY_COLORS[county], label=county.replace(" County", ""))
ax.set_ylim(-3, 103)
ax.set_ylabel("Detainer requests accepted (% of all requests)")
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.3))
ax.set_title(f"Detainer acceptance rate by month, {START_DATE:%b %Y}–{END_DATE:%b %Y} (gap = no requests that month)")
fig.tight_layout()
figman.render(fig, "washtenaw_oakland_acceptance_by_month",
               alt_text="Monthly detainer acceptance rate, Washtenaw and Oakland counties")

# %% [markdown]
# ## 2. What share of individuals with a detainer request were detained?

# %%
post = load_post_request_outcomes(con, requests)
request_outcomes = requests.merge(post, on="request_id", how="left")
request_outcomes["identified"] = request_outcomes["unique_identifier"].notna()


def build_persons(req: pd.DataFrame) -> pd.DataFrame:
    """One row per person per county, anchored on that person's first request in the window.

    ``first_stay_book_in_date`` on the earliest request is the first ICE detention stay on or after it.
    Requests without a person identifier cannot be linked to a detention stay and are counted separately.
    """
    ident = req[req["identified"]].sort_values(["detainer_prepare_date", "request_id"])
    counts = ident.groupby(["county_name", "unique_identifier"]).size().rename("n_requests").reset_index()
    persons = ident.drop_duplicates(["county_name", "unique_identifier"], keep="first").merge(counts, on=["county_name", "unique_identifier"])
    persons["days_to_first_stay"] = (persons["first_stay_book_in_date"] - persons["detainer_prepare_date"]).dt.days
    persons["criminality"] = persons["detainer_prepared_criminality"].fillna("Missing")
    return persons


def observable(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Keep rows whose request is at least ``horizon`` days before the end of the detention data."""
    return frame[frame["detainer_prepare_date"] <= STAY_DATA_END - pd.Timedelta(days=horizon)]


def detention_rates(req: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Per-county individuals, detentions within ``horizon`` days, rate, Wilson interval, and unlinkable requests."""
    persons = observable(build_persons(req), horizon)
    persons = persons.assign(detained=persons["days_to_first_stay"].le(horizon))
    unlinked = observable(req[~req["identified"]], horizon).groupby("county_name").size()
    rows = []
    for county in COUNTY_ORDER:
        sub = persons[persons["county_name"] == county]
        n, k = len(sub), int(sub["detained"].sum())
        lo, hi = wilson_interval(k, n)
        rows.append(dict(county_name=county, horizon_days=horizon, individuals=n, detained=k,
                         detained_share=100 * k / n if n else np.nan, ci_low=100 * lo, ci_high=100 * hi,
                         unlinkable_requests=int(unlinked.get(county, 0))))
    out = pd.DataFrame(rows)
    w, o = out.set_index("county_name").loc[WASHTENAW], out.set_index("county_name").loc[OAKLAND]
    out["fisher_p"] = fisher_p_vs_reference(int(w["detained"]), int(w["individuals"]), int(o["detained"]), int(o["individuals"]))
    return out


persons_all = build_persons(request_outcomes)
q2_by_horizon = pd.concat([detention_rates(request_outcomes, h) for h in SENSITIVITY_HORIZONS_DAYS], ignore_index=True)
OUTPUT_TABLES["washtenaw_oakland_detention_rate_by_horizon"] = q2_by_horizon
primary = q2_by_horizon[q2_by_horizon["horizon_days"] == DETENTION_HORIZON_DAYS].set_index("county_name")
primary_cutoff = STAY_DATA_END - pd.Timedelta(days=DETENTION_HORIZON_DAYS)

fmt_table(
    q2_by_horizon.round(4),
    title="Individuals with a detainer request who had an ICE detention stay within N days of their first request",
)

# %% [markdown] tags=["markdown-template:comparison-question-2-summary"]
# Among individuals whose first detainer request was on or before {cutoff:%B %-d, %Y} (so a full {horizon}-day follow-up is observable), **{w_detained} of {w_n} individuals with a Washtenaw detainer ({w_rate:.1f}%, 95% interval {w_lo:.1f}%–{w_hi:.1f}%) had an ICE detention stay begin within {horizon} days**, compared with **{o_detained} of {o_n} in Oakland ({o_rate:.1f}%, interval {o_lo:.1f}%–{o_hi:.1f}%)** (Fisher exact p {p:.1e}). Washtenaw has at most {w_max_month_n} individuals in any month, so single months in the chart are noisy; the dashed lines show the whole-period rates quoted here. **A 30-day window keeps the cohort current but is the least conservative choice.** Washtenaw's rate rises with a longer window because ICE arrests some people after they are released locally, while Oakland's detentions mostly happen immediately. The gap persists at longer follow-up windows: {w90:.1f}% vs {o90:.1f}% within 90 days and {w180:.1f}% vs {o180:.1f}% within 180 days (Washtenaw vs Oakland), though the 180-day cohort only runs through early February 2026.
#
# "Detained" means any ICE detention stay linked to the same person identifier, not only a booking at the county jail, so it includes people ICE later arrested elsewhere after Washtenaw declined. {w_unlinked} Washtenaw requests in this cohort have no person identifier and cannot be linked; the sensitivity table in Question 3 tests whether they could change the conclusion.

# %%
persons_h = observable(persons_all, DETENTION_HORIZON_DAYS)
persons_h = persons_h.assign(detained=persons_h["days_to_first_stay"].le(DETENTION_HORIZON_DAYS))
q2_monthly = (
    persons_h.groupby(["county_name", "detainer_prepare_month"]).agg(individuals=("detained", "size"), detained=("detained", "sum")).reset_index()
    .rename(columns={"detainer_prepare_month": "month"})
)
q2_months = pd.date_range(START_DATE, persons_h["detainer_prepare_month"].max(), freq="MS")
q2_monthly = (
    pd.MultiIndex.from_product([COUNTY_ORDER, q2_months], names=["county_name", "month"]).to_frame(index=False)
    .merge(q2_monthly, on=["county_name", "month"], how="left").fillna({"individuals": 0, "detained": 0})
)
q2_monthly[["individuals", "detained"]] = q2_monthly[["individuals", "detained"]].astype(int)
q2_monthly["detained_share"] = (100 * q2_monthly["detained"] / q2_monthly["individuals"].where(q2_monthly["individuals"] > 0)).round(1)
OUTPUT_TABLES["washtenaw_oakland_detention_rate_by_month"] = q2_monthly

w, o = primary.loc[WASHTENAW], primary.loc[OAKLAND]
markdown(render_markdown_template("comparison-question-2-summary", dict(
    cutoff=primary_cutoff, horizon=DETENTION_HORIZON_DAYS,
    w_detained=int(w["detained"]), w_n=int(w["individuals"]), w_rate=w["detained_share"], w_lo=w["ci_low"], w_hi=w["ci_high"],
    o_detained=int(o["detained"]), o_n=int(o["individuals"]), o_rate=o["detained_share"], o_lo=o["ci_low"], o_hi=o["ci_high"],
    p=w["fisher_p"], w_unlinked=int(w["unlinkable_requests"]),
    w_max_month_n=int(q2_monthly.loc[q2_monthly["county_name"] == WASHTENAW, "individuals"].max()),
    **{f"{c}{h}": float(q2_by_horizon[(q2_by_horizon["county_name"] == n) & (q2_by_horizon["horizon_days"] == h)]["detained_share"].iloc[0])
       for c, n in (("w", WASHTENAW), ("o", OAKLAND)) for h in (90, 180)}), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "comparison-question-2-summary")

# %%
fig, ax = plt.subplots(figsize=(11, 5.5))
for county in COUNTY_ORDER:
    sub = q2_monthly[q2_monthly["county_name"] == county]
    color = COUNTY_COLORS[county]
    ax.plot(sub["month"], sub["detained_share"], marker="o", linewidth=2, color=color, label=county.replace(" County", ""))
    overall_share = primary.loc[county, "detained_share"]
    ax.axhline(overall_share, color=color, linestyle="--", linewidth=1, alpha=0.8)
    ax.text(q2_months[-1] + pd.Timedelta(days=40), overall_share + 1.5, f"{overall_share:.1f}%\noverall", color=color, va="bottom", ha="right", fontsize=9)
ax.set_ylim(-3, 103)
ax.set_ylabel(f"Individuals detained within {DETENTION_HORIZON_DAYS} days of first request (%)")
ax.set_xlabel("Month of individual's first detainer request")
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax.set_xlim(q2_months[0] - pd.Timedelta(days=15), q2_months[-1] + pd.Timedelta(days=45))
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.3))
ax.set_title(f"Share of individuals with a detainer request detained within {DETENTION_HORIZON_DAYS} days, by month (dashed = whole-period rate)")
fig.tight_layout()
figman.render(fig, "washtenaw_oakland_detention_rate",
               alt_text="Monthly share of individuals with a detainer request who were detained by ICE within 30 days, Washtenaw and Oakland counties")

# %% [markdown]
# ## 3. How many fewer Oakland detainer subjects would have been detained at Washtenaw's rate?

# %%
def counterfactual(req: pd.DataFrame, horizon: int, *, label: str, adjust_criminality: bool = False,
                   worst_case_unlinked: bool = False) -> dict:
    """Apply Washtenaw's detention rate to Oakland's individuals; compare with Oakland's actual detentions.

    ``adjust_criminality`` applies Washtenaw's rate within each criminality category to Oakland's mix.
    ``worst_case_unlinked`` treats every unlinkable Washtenaw request as a distinct detained person and every
    unlinkable Oakland request as a distinct undetained person added to Oakland's denominator.
    """
    rates = detention_rates(req, horizon).set_index("county_name")
    w, o = rates.loc[WASHTENAW], rates.loc[OAKLAND]
    n_o, d_o = int(o["individuals"]), int(o["detained"])
    n_w, d_w = int(w["individuals"]), int(w["detained"])
    lo, hi = wilson_interval(d_w, n_w)
    if worst_case_unlinked:
        n_w_adj, d_w_adj = n_w + int(w["unlinkable_requests"]), d_w + int(w["unlinkable_requests"])
        n_o_adj = n_o + int(o["unlinkable_requests"])
        rate = d_w_adj / n_w_adj
        expected, exp_lo, exp_hi, n_o = n_o_adj * rate, np.nan, np.nan, n_o_adj
        n_w, d_w = n_w_adj, d_w_adj
    elif adjust_criminality:
        persons = observable(build_persons(req), horizon)
        persons = persons.assign(detained=persons["days_to_first_stay"].le(horizon))
        by_stratum = persons.groupby(["county_name", "criminality"]).agg(n=("detained", "size"), k=("detained", "sum")).reset_index()
        w_s = by_stratum[by_stratum["county_name"] == WASHTENAW].set_index("criminality")
        o_s = by_stratum[by_stratum["county_name"] == OAKLAND].set_index("criminality")
        pooled = d_w / n_w
        stratum_rate = (w_s["k"] / w_s["n"]).reindex(o_s.index).fillna(pooled)
        expected, exp_lo, exp_hi = float((o_s["n"] * stratum_rate).sum()), np.nan, np.nan
    else:
        expected, exp_lo, exp_hi = n_o * d_w / n_w, n_o * lo, n_o * hi
    return dict(
        scenario=label, horizon_days=horizon, washtenaw_individuals=n_w, washtenaw_detained=d_w, washtenaw_rate=100 * d_w / n_w,
        oakland_individuals=n_o, oakland_detained=d_o, oakland_rate=100 * d_o / n_o,
        oakland_expected_at_washtenaw_rate=expected, fewer_detained=d_o - expected,
        fewer_detained_low=d_o - exp_hi, fewer_detained_high=d_o - exp_lo,
        share_fewer=100 * (d_o - expected) / d_o if d_o else np.nan,
    )


holds = request_outcomes[request_outcomes["detainer_type"] == "Detainer request"]
sheriff = request_outcomes[request_outcomes["agency_type"] == "county_jail_sheriff"]
H = DETENTION_HORIZON_DAYS
scenarios = [
    counterfactual(request_outcomes, H, label=f"Primary: all local agencies, {H}-day follow-up"),
    counterfactual(request_outcomes, 90, label="90-day follow-up"),
    counterfactual(request_outcomes, 180, label="180-day follow-up (cohort ends early Feb 2026)"),
    counterfactual(sheriff, H, label="County sheriff requests only"),
    counterfactual(holds, H, label="Hold requests only (excludes advance-notification requests)"),
    counterfactual(request_outcomes, H, label="Adjusted for criminality mix at preparation", adjust_criminality=True),
    counterfactual(request_outcomes, H, label="Worst case for the finding: unlinkable Washtenaw requests all detained", worst_case_unlinked=True),
]
q3_scenarios = pd.DataFrame(scenarios)
OUTPUT_TABLES["washtenaw_oakland_counterfactual_scenarios"] = q3_scenarios
primary_cf = scenarios[0]

fmt_table(
    q3_scenarios[["scenario", "washtenaw_individuals", "washtenaw_detained", "washtenaw_rate", "oakland_individuals", "oakland_detained",
                  "oakland_rate", "oakland_expected_at_washtenaw_rate", "fewer_detained", "fewer_detained_low", "fewer_detained_high",
                  "share_fewer"]].round(1),
    title="Oakland detentions under Washtenaw's detention rate, with sensitivity checks",
)

# %% [markdown] tags=["markdown-template:comparison-question-3-summary"]
# If Oakland's {o_n:,} detainered individuals (first request on or before {cutoff:%B %-d, %Y}) had been detained at Washtenaw's {w_rate:.1f}% rate, about **{expected:.0f} would have been detained instead of the {o_detained:,} who were. That is roughly {fewer:.0f} fewer people detained ({share:.0f}% fewer)**. Allowing for the small Washtenaw sample (95% interval on its rate), the reduction is between {fewer_lo:.0f} and {fewer_hi:.0f} people.
#
# The finding holds in every sensitivity check in the table below. Measured as a percentage reduction (which is comparable across checks that use different Oakland populations), Oakland would have had {min_share:.0f}% to {max_share:.0f}% fewer detentions. That includes adjusting for criminality category and the worst case in which every unlinkable Washtenaw request was a detained person, which still leaves {worst_fewer:.0f} fewer detained ({worst_share:.0f}%).
#
# This is an accounting of how many Oakland detentions followed from detainer requests at Oakland's rate versus Washtenaw's rate. It assumes the same ICE requests would have ended the same way as Washtenaw's, and it does not show that the people not detained would have had different immigration or criminal outcomes. Washtenaw's rate rests on {w_n} individuals.

# %%
cf_persons = observable(build_persons(request_outcomes), H)
cf_persons = cf_persons[cf_persons["county_name"] == OAKLAND].assign(detained=lambda d: d["days_to_first_stay"].le(H))
cf_monthly = (
    cf_persons.groupby("detainer_prepare_month").agg(individuals=("unique_identifier", "size"), detained=("detained", "sum")).reset_index()
    .rename(columns={"detainer_prepare_month": "month"})
)
w_rate_cf = primary_cf["washtenaw_detained"] / primary_cf["washtenaw_individuals"]
w_lo_cf, w_hi_cf = wilson_interval(primary_cf["washtenaw_detained"], primary_cf["washtenaw_individuals"])
cf_monthly = pd.DataFrame({"month": pd.date_range(START_DATE, cf_monthly["month"].max(), freq="MS")}).merge(cf_monthly, on="month", how="left").fillna(0)
cf_monthly[["individuals", "detained"]] = cf_monthly[["individuals", "detained"]].astype(int)
cf_monthly["expected_at_washtenaw_rate"] = cf_monthly["individuals"] * w_rate_cf
cf_monthly["expected_low"] = cf_monthly["individuals"] * w_lo_cf
cf_monthly["expected_high"] = cf_monthly["individuals"] * w_hi_cf
cf_monthly["fewer_detained"] = cf_monthly["detained"] - cf_monthly["expected_at_washtenaw_rate"]
for column in ["detained", "expected_at_washtenaw_rate", "expected_low", "expected_high", "fewer_detained"]:
    cf_monthly[f"cumulative_{column}"] = cf_monthly[column].cumsum()
OUTPUT_TABLES["washtenaw_oakland_counterfactual_by_month"] = cf_monthly.round(2)
fmt_table(cf_monthly[["month", "individuals", "detained", "expected_at_washtenaw_rate", "fewer_detained"]].round(1),
          title="Oakland individuals by month of first detainer request: actual vs. Washtenaw-rate detentions")

# %%
markdown(render_markdown_template("comparison-question-3-summary", dict(
    o_n=primary_cf["oakland_individuals"], cutoff=primary_cutoff, w_rate=primary_cf["washtenaw_rate"],
    expected=primary_cf["oakland_expected_at_washtenaw_rate"], o_detained=primary_cf["oakland_detained"],
    fewer=primary_cf["fewer_detained"], share=primary_cf["share_fewer"],
    fewer_lo=primary_cf["fewer_detained_low"], fewer_hi=primary_cf["fewer_detained_high"],
    min_share=q3_scenarios["share_fewer"].min(), max_share=q3_scenarios["share_fewer"].max(),
    worst_fewer=q3_scenarios["fewer_detained"].iloc[-1], worst_share=q3_scenarios["share_fewer"].iloc[-1], w_n=primary_cf["washtenaw_individuals"]),
    notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "comparison-question-3-summary")

# %%
# Markdown version of the sensitivity table so it appears in the exported report (notebook DataFrame tables do not).
def _fmt_scenario_table(frame: pd.DataFrame) -> str:
    lines = ["| Scenario | Washtenaw detained | Oakland detained | Oakland expected at Washtenaw's rate | Fewer detained in Oakland | Reduction |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in frame.itertuples():
        lines.append(
            f"| {r.scenario} | {r.washtenaw_detained} of {r.washtenaw_individuals} ({r.washtenaw_rate:.1f}%) "
            f"| {r.oakland_detained} of {r.oakland_individuals} ({r.oakland_rate:.1f}%) "
            f"| {r.oakland_expected_at_washtenaw_rate:.0f} | {r.fewer_detained:.0f} | {r.share_fewer:.0f}% |"
        )
    lines.append(": Oakland detentions under Washtenaw's detention rate, with sensitivity checks. "
                 "Counts differ across rows because each check uses a different population or follow-up window.")
    return "\n".join(lines)

markdown(_fmt_scenario_table(q3_scenarios), "comparison-question-3-scenarios")

# %%
cf_first, cf_last = cf_monthly["month"].min(), cf_monthly["month"].max()
fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(cf_monthly["month"], cf_monthly["cumulative_detained"], color=COUNTY_COLORS[OAKLAND], linewidth=2.5, marker="o",
        label="Oakland actual: detained")
ax.plot(cf_monthly["month"], cf_monthly["cumulative_expected_at_washtenaw_rate"], color=COUNTY_COLORS[WASHTENAW], linewidth=2.5, marker="o",
        label="Expected at Washtenaw's detention rate")
ax.fill_between(cf_monthly["month"], cf_monthly["cumulative_expected_low"], cf_monthly["cumulative_expected_high"],
                color=COUNTY_COLORS[WASHTENAW], alpha=0.2, label="95% interval on Washtenaw's rate")
end = cf_monthly.iloc[-1]
mid = (end["cumulative_detained"] + end["cumulative_expected_at_washtenaw_rate"]) / 2
ax.annotate("", xy=(end["month"], end["cumulative_detained"]), xytext=(end["month"], end["cumulative_expected_at_washtenaw_rate"]),
            arrowprops=dict(arrowstyle="<->", color="#333333", linewidth=1.5))
ax.text(end["month"] - pd.Timedelta(days=10), mid, f"{end['cumulative_fewer_detained']:.0f} fewer\ndetained", ha="right", va="center",
        fontsize=12, fontweight="bold")
ax.set_ylabel("Cumulative individuals detained within " + f"{H} days")
ax.set_xlabel("Month of individual's first detainer request")
ax.set_title(f"Oakland County detainer subjects detained vs. expected at Washtenaw's rate, {cf_first:%b %Y}–{cf_last:%b %Y}")
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
ax.legend(frameon=False, loc="upper left")
ax.grid(axis="y", alpha=0.25)
figman.render(fig, "washtenaw_oakland_counterfactual_cumulative",
               alt_text="Oakland County individuals detained compared with the number expected at Washtenaw County's detention rate")

# %% [markdown] tags=["markdown-template:comparison-faq"]
# ## Frequently asked questions
#
# **Which requests are counted?** Detainer requests to local agencies in the two counties that ICE prepared from {START_DATE:%B %-d, %Y} through {END_DATE:%B %-d, %Y}, without the records the source marks as duplicates. Requests to federal facilities and state prisons in these counties are not counted; the methods guide lists how many.
#
# **How is a request assigned to a county?** By the facility code on the request, using a file this project maintains that names the agency, agency type and county for each code.
#
# **What do the recorded outcomes mean?** The [DDP ICE codebook](https://deportationdata.org/docs/ice/codebook.html) describes `Detainer Lift Reason` as the “reason detainer lifted.” The field records ICE's disposition; DDP cautions that it does not by itself establish local agency policy or action. The [DDP release notes](https://deportationdata.org/news/2026-09-08-detainers-release.html) say `Booked into Detention` indicates ICE took custody of the person, and `Detainer Declined by LEA` indicates the local agency did not comply with the detainer. The [DDP FAQ](https://deportationdata.org/docs/ice.html) notes that a blank may mean the person remains in criminal custody, the detainer was not honored, or ICE has not yet updated the record. This report groups the reasons as follows:
#
# {outcome_bullets}
#
# **How are requests and people counted?** Acceptance rates count requests, so a person with several requests is counted several times. Detention rates count each identified person once per county, from their first request. {n_no_id:,} requests have no person identifier and cannot be linked to detention records.
#
# **What does “detained” mean here?** An ICE detention stay linked to the same person identifier that begins within {horizon} days of the person's first request. It need not have started at a county jail.
#
# **Does the comparison show what would happen if Oakland changed its practice?** No. It applies Washtenaw's detention rate to Oakland's requests as an accounting exercise. It does not control for differences between the counties other than, in one sensitivity check, recorded criminality, and Washtenaw's rate rests on a small number of people.
#
# **What does the criminality classification show?** Criminality is the classification ICE recorded when it prepared the request, not an independent finding of this report.

# %%
markdown(render_markdown_template("comparison-faq", dict(
    START_DATE=START_DATE, END_DATE=END_DATE, horizon=DETENTION_HORIZON_DAYS,
    n_no_id=int(requests["unique_identifier"].isna().sum()), outcome_bullets=lift_reason_bullets(requests),
), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "comparison-faq")

# %% [markdown] tags=["data-guide:supporting-data", "report_internal"]
# ## Supporting data by report question
#
# `washtenaw_oakland_requests` has every request and is the base for the other sheets.
#
# - **1. Acceptance rate by month:** `washtenaw_oakland_acceptance_by_month`, `washtenaw_oakland_acceptance_overall`
# - **2. Share of individuals detained:** `washtenaw_oakland_individuals`, `washtenaw_oakland_detention_rate_by_month`, `washtenaw_oakland_detention_rate_by_horizon`
# - **3. Oakland at Washtenaw's rate:** `washtenaw_oakland_counterfactual_scenarios`, `washtenaw_oakland_counterfactual_by_month`

# %% [markdown] tags=["data-guide:data-tables", "report_internal"]
# ## Data sheets
#
# Data sheets are written as tab-separated files next to the figures. `washtenaw_oakland_requests` has one row per retained request with its linked later arrests and detention stays; `washtenaw_oakland_individuals` has one row per person per county.
#
# {DATA_SHEET_DEFINITIONS}

# %%
OUTPUT_TABLES["washtenaw_oakland_requests"] = request_outcomes[[
    "request_id", "unique_identifier", "county_name", "agency_name", "agency_type", "detainer_prepare_date", "detainer_type",
    "detainer_lift_reason", "outcome_group", "detainer_prepared_criminality", "identified", "first_arrest_date", "first_stay_book_in_date",
    "first_stay_release_reason", "file_original", "sheet_original", "row_original",
]].sort_values(["county_name", "detainer_prepare_date", "request_id"])
OUTPUT_TABLES["washtenaw_oakland_individuals"] = persons_all[[
    "county_name", "unique_identifier", "detainer_prepare_date", "n_requests", "criminality", "first_stay_book_in_date", "days_to_first_stay",
]].sort_values(["county_name", "detainer_prepare_date"])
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


COUNTY = ("county_name", "Washtenaw County or Oakland County.")
MONTH = ("month", "First day of the month.")
PERSON = ("unique_identifier", "Anonymized person identifier in the source data.")
REQUEST_COUNTS = [
    ("requests", "Number of detainer requests."),
    ("booked", "Requests booked into ICE custody (counted as accepted)."),
    ("declined", "Requests declined."),
    ("no_outcome", "Requests with no recorded lift reason."),
    ("decided", "`booked` plus `declined`."),
]
SHARE_ALL = ("accepted_share_all", "`booked` as a percent of `requests`. Blank when there are no requests.")
SHARE_DECIDED = ("accepted_share_decided", "`booked` as a percent of `decided`. Blank when `decided` is zero.")
DETAINED_COUNTS = [
    ("individuals", "Identified people, counted once per county by their first request, with a full follow-up window."),
    ("detained", "Of those, people with an ICE detention stay beginning within the window."),
    ("detained_share", "`detained` as a percent of `individuals`. Blank when there are no individuals."),
]
EXPECTED = f"Oakland individuals times Washtenaw's {DETENTION_HORIZON_DAYS}-day detention rate"

table_specs = [
    _table("washtenaw_oakland_acceptance_by_month", "One row per county and month, by the month ICE prepared the request.",
           [COUNTY, MONTH, *REQUEST_COUNTS, SHARE_ALL, SHARE_DECIDED]),
    _table("washtenaw_oakland_acceptance_overall", "One row per set of requests and county, over the whole window.", [
        ("subset", "Which requests are counted."),
        COUNTY,
        *REQUEST_COUNTS,
        SHARE_ALL,
        ("ci_low_all", "Low end of the 95% Wilson interval for `accepted_share_all`, in percent."),
        ("ci_high_all", "High end of that interval, in percent."),
        SHARE_DECIDED,
        ("ci_low_decided", "Low end of the 95% Wilson interval for `accepted_share_decided`, in percent."),
        ("ci_high_decided", "High end of that interval, in percent."),
        ("fisher_p_all", "Two-sided Fisher exact p-value comparing the two counties' `accepted_share_all`."),
        ("fisher_p_decided", "The same for `accepted_share_decided`."),
    ]),
    _table("washtenaw_oakland_detention_rate_by_horizon", "One row per follow-up window and county.", [
        COUNTY,
        ("horizon_days", "Length of the follow-up window, in days."),
        *DETAINED_COUNTS,
        ("ci_low", "Low end of the 95% Wilson interval for `detained_share`, in percent."),
        ("ci_high", "High end of that interval, in percent."),
        ("unlinkable_requests", "Requests with a full follow-up window but no person identifier, so not counted in `individuals`."),
        ("fisher_p", "Two-sided Fisher exact p-value comparing the two counties."),
    ]),
    _table("washtenaw_oakland_detention_rate_by_month",
           f"One row per county and month of a person's first request, for the {DETENTION_HORIZON_DAYS}-day window.",
           [COUNTY, MONTH, *DETAINED_COUNTS]),
    _table("washtenaw_oakland_counterfactual_scenarios", "One row per sensitivity check of the Oakland comparison.", [
        ("scenario", "Description of the check."),
        ("horizon_days", "Length of the follow-up window, in days."),
        ("washtenaw_individuals", "Washtenaw people in the check."),
        ("washtenaw_detained", "Of those, people detained."),
        ("washtenaw_rate", "Percent of Washtenaw people detained."),
        ("oakland_individuals", "Oakland people in the check."),
        ("oakland_detained", "Of those, people detained."),
        ("oakland_rate", "Percent of Oakland people detained."),
        ("oakland_expected_at_washtenaw_rate", "Oakland detentions expected at Washtenaw's rate."),
        ("fewer_detained", "`oakland_detained` minus the expected number."),
        ("fewer_detained_low", "`fewer_detained` using the high end of the 95% interval on Washtenaw's rate. Blank for the criminality-adjusted and worst-case checks."),
        ("fewer_detained_high", "The same using the low end of that interval."),
        ("share_fewer", "`fewer_detained` as a percent of `oakland_detained`."),
    ]),
    _table("washtenaw_oakland_counterfactual_by_month", "One row per month of an Oakland person's first request.", [
        MONTH,
        ("individuals", "Oakland people with a full follow-up window."),
        ("detained", "Of those, people detained within the window."),
        ("expected_at_washtenaw_rate", f"{EXPECTED}."),
        ("expected_low", f"{EXPECTED}, at the low end of its 95% interval."),
        ("expected_high", f"{EXPECTED}, at the high end of its 95% interval."),
        ("fewer_detained", "`detained` minus `expected_at_washtenaw_rate`."),
        ("cumulative_detained", "Running total of `detained`."),
        ("cumulative_expected_at_washtenaw_rate", "Running total of `expected_at_washtenaw_rate`."),
        ("cumulative_expected_low", "Running total of `expected_low`."),
        ("cumulative_expected_high", "Running total of `expected_high`."),
        ("cumulative_fewer_detained", "Running total of `fewer_detained`."),
    ]),
    _table("washtenaw_oakland_requests", "One row per retained detainer request to a compared local agency in either county.", [
        ("request_id", "Identifier built from the source file, sheet and row."),
        ("unique_identifier", "Anonymized person identifier. Blank when ICE data gives none."),
        COUNTY,
        ("agency_name", "Agency assigned to the facility code in the Michigan agency file."),
        ("agency_type", "Kind of agency in that file, such as county jail or municipal police."),
        ("detainer_prepare_date", "Date ICE prepared the request."),
        ("detainer_type", "Request type as ICE recorded it."),
        ("detainer_lift_reason", "Lift reason as ICE recorded it. Blank when none is recorded."),
        ("outcome_group", "The report's grouping of the lift reason."),
        ("detainer_prepared_criminality", "Criminality ICE recorded when it prepared the request."),
        ("identified", "True when the request has a person identifier."),
        ("first_arrest_date", "Date of the person's first ICE arrest on or after the request. Blank when there is none."),
        ("first_stay_book_in_date", "Book-in date of the first ICE detention stay on or after the request. Blank when there is none."),
        ("first_stay_release_reason", "Release reason of that stay. Blank when there is none."),
        ("file_original", "Source file of the record."),
        ("sheet_original", "Sheet within that file."),
        ("row_original", "Row within that sheet."),
    ]),
    _table("washtenaw_oakland_individuals", "One row per identified person and county, including people without a full follow-up window.", [
        COUNTY,
        PERSON,
        ("detainer_prepare_date", "Date ICE prepared the person's first request in the county."),
        ("n_requests", "Number of requests for the person in the county."),
        ("criminality", "Criminality recorded on that first request, or `Missing`."),
        ("first_stay_book_in_date", "Book-in date of the first ICE detention stay on or after that request. Blank when there is none."),
        ("days_to_first_stay", "Days from that request to that book-in. Blank when there is none."),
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
session.write(report, ANALYSIS_DIR, guide_stem='ICE_Detainer_Responses_Oakland_vs_Washtenaw_Data_and_Methods_Guide')
