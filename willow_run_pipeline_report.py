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
# # Willow Run Airport in the Deportation Pipeline
#
# This notebook asks how Willow Run Airport (Ypsilanti, Michigan; `YIP`) fits into the path that takes people from Michigan detention to deportation. It combines two sources: ICE detention-stint records (who left Michigan facilities, when, and for where) and the Human Rights First ICE Flight Monitor extract of outbound flight segments from Willow Run (`data/yip`). It reports aggregates only; no person-level rows are exported.
#
# Source limits to keep in mind throughout: the flight data give **dates and routes, not passengers**; the detention data give **facility book-in/book-out times, not transport mode**. The link between them is a date match.

# %% [markdown] tags=["report_internal"]
# ## Internal: Setup

# %% tags=["parameters"]
# A snapshot or automated run injects every value here. Interactively the defaults apply:
# inputs come from the registry's input_root, the report goes to ../exports/analysis-willow-run.
PROJECT_ROOT = ".."
INPUT_ROOT = None
OUTPUT_ROOT = None  # the report's own folder, used when AUTOMATED_RUN is True
TEMPLATE_NOTEBOOK_PATH = None  # the .ipynb being executed
REPORT_CONFIG = "config/reports.toml"
REPORT_ID = "analysis-willow-run"
AUTOMATED_RUN = False  # True when executed by a snapshot, False in an interactive session
REPRODUCE_PUBLICATION = ""  # the published run the guide tells readers to reproduce; the runner sets it from [storage] guide_location

# %%
import io
import os
import sys
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

NOTEBOOK_DIR = os.getcwd()
if not os.path.isdir(os.path.join(NOTEBOOK_DIR, "deportation")):
    candidates = [os.path.join(NOTEBOOK_DIR, "code"), os.path.dirname(NOTEBOOK_DIR)]
    NOTEBOOK_DIR = next((p for p in candidates if os.path.isdir(os.path.join(p, "deportation"))), NOTEBOOK_DIR)
if NOTEBOOK_DIR not in sys.path:
    sys.path.insert(0, NOTEBOOK_DIR)

REPORT_TEMPLATE_NOTEBOOK_PATH = (
    Path(TEMPLATE_NOTEBOOK_PATH) if TEMPLATE_NOTEBOOK_PATH
    else Path(NOTEBOOK_DIR) / "willow_run_pipeline_report.ipynb"
)

from deportation.config import (
    DATASET_INPUTS,
    SOURCE_DATA_URL,
    load_report,
    location_base,
    output_directory,
)
from deportation.db import get_default_con, query
from deportation.guide_reproduce import reproduce_section
from deportation.figures import FigureManager
from deportation.read_inputs import ReadInputs
from deportation.report_adapter import ProjectInteractiveReport
from deportation.report_display import emit, markdown
from deportation.report_templates import render_markdown_template, render_tagged_markdown_cells
from deportation.maps import albers, arc, draw_states, label_point, load_state_outlines, project_point
from deportation.report_figures import create_layered_sankey
from deportation.analysis import fmt_table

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
    YIP_DAILY_PATH = inputs.file("data/yip/yip_outbound_domestic_transfer_flights_by_day_2026.csv")
    YIP_SEGMENTS_PATH = inputs.file("data/yip/yip_outbound_route_segments_by_day_2026.csv")
    LEDGER_HABEAS_PATH = inputs.file("data/yip/KYIP-habeas-flight-watch-30d.csv")
    LEDGER_LOG_PATH = inputs.file("data/yip/yip_observer_log_2026-10-01_to_2026-12-20.csv")
    LEDGER_ADSB_PATH = inputs.file("data/yip/kyip_adsb_ground_rows.csv")
    LEDGER_FAA_PATH = inputs.file("data/yip/faa_registry_for_log_tails_2026-12-21.csv")
    LEDGER_ADSB_NOTICE_PATH = inputs.file("data/yip/kyip_adsb_ground_rows_NOTICE.txt")  # the ODbL notice, published beside the extract
    LEDGER_OVERRIDES_PATH = inputs.file("data/yip/yip_visit_overrides_2026-10-01_to_2026-12-20.csv")
    FLIGHT_CHAINS_PATH = inputs.file("data/yip/KYIP-habeas-flight-chains-2026-12-22.csv")
    FACILITIES_PATH = inputs.file("County Jails/Detention Utilization /facilities.csv")
    STATE_OUTLINES_PATH = inputs.file("data/geography/us_state_outlines_2023_20m.json")
except FileNotFoundError as error:
    raise FileNotFoundError(
        f"{error}\nDownload the Deportation Data Project ICE files from {SOURCE_DATA_URL} "
        "and place the five core Parquet files in parquet/ beside this repository; the Willow Run flight "
        "files go under data/yip/ and the reference files under data/ (see the Data and Methods Guide), then rerun the notebook."
    ) from error

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
plt.rcParams["figure.figsize"] = (11, 6)
plt.rcParams["font.size"] = 11

TEAL, RED, GRAY, DARK = "#00798c", "#d1495b", "#b8b8b8", "#2b2b2b"
ORIGIN_COLORS = {"NRLKCMI": "#00798c", "CALHOMI": "#edae49", "MONROMI": "#d1495b", "STCLAMI": "#30638e", "other": "#9a9a9a"}
WINDOW_START = pd.Timestamp("2026-01-01")        # the flight extract begins here
NEAR_STATES = ("OH", "IN", "IL", "WI")           # neighboring states reachable by road; excluded from "far" transfers
MAX_GAP_HOURS = 12                               # book-out to next book-in; short gaps imply air or long scheduled transport
BATCH_MIN = 20                                   # people leaving Michigan in a day to call it a "batch day"
CURRENT_START = pd.Timestamp("2026-05-01")      # start of the "current" batch pattern (Wednesday groups regular, Texas-bound groups ended)
YIP_LAT_LON = (42.2379, -83.5304)                # Willow Run Airport (FAA, KYIP)
ANALYSIS_DIR = OUTPUT_DIRECTORY
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
figman = FigureManager(number_figures=False)
# Record what each cell displays, so the last cell can write the report.
session = ProjectInteractiveReport(REPORT_TEMPLATE_NOTEBOOK_PATH)

con = get_default_con(dataset_paths)
OUTPUT_TABLES = {}

# %% [markdown] tags=["report_internal"]
# ## Internal: Aircraft visit ledger
#
# One row per aircraft stay at Willow Run, October 1 to December 20, 2026, built in the next cell from five saved tables, so that every visit figure in Section 7 can be traced to its sources and rebuilt. The precedence is: start from the Habeas Flight Watch record and correct only clear errors.
#
# 1. **Habeas Flight Watch** 30-day airport page (November 22 onward), times converted from UTC to Eastern.
# 2. **The CSC ICE Watch observer log**, redacted (volunteers' names and notes removed) by `scripts/redact_observer_log.py`, used before the first Habeas stay. Its times are hours on the local clock.
# 3. **The ADS-B ground rows** at Willow Run for each day the observer log covers, extracted by `scripts/adsb_ground_extract.py` from the flight tracks that Root Geospatial publishes on Source Cooperative from the [adsb.lol](https://www.adsb.lol/docs/open-data/historical) historical data. A row is kept when a track starts on the ground (at most 100 feet above ground level) within 0.04 degrees of the field. The next cell uses them to check each logged visit: was the tail on the ground at the field that day, and how far were the logged arrival (the aircraft's first ground row) and departure (its last ground row ending) from ADS-B, in minutes. Only the October 1 and October 22 times are taken from ADS-B (see the overrides file). *To cover more days,* run the script again with the new days (`--days 2027-01-05 2027-01-06`, or `--days-from` a file with a `date` column) and the same `--output`: it fetches only the days the file lacks. The new file has a new hash, so update its row in `data/input_sources.csv` and publish the data again (`poe data push`); a later report that extends the visit table picks the new days up with no code change.
#
# Contains information from adsb.lol and from the AeroWhere flight tracks of Root Geospatial, which are made available under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The extract is published under the same license.
# 4. **The FAA registry** entry for each tail. The registered owner is often a lessor or trustee, not the operator.
# 5. **The overrides file**, kept by hand: each row names one visit and one field and says why. It holds the corrections (the three October 1 rows and the one row whose arrival was after its departure, moved to ADS-B times), the two tail numbers where the log and Habeas disagree, and the three headcounts that observers wrote in the log notes. A row that does not match exactly one visit stops the run.

# %%
LEDGER_COLUMNS = [
    "visit_date", "weekday", "tail", "arrival_et", "departure_et", "ground_hours", "from_airport", "to_airport", "source",
    "faa_model", "faa_seats", "faa_year_built", "registered_owner", "faa_registered", "aircraft_type_habeas", "operator_habeas",
    "call_sign_in", "call_sign_out", "adsb_tail_seen", "adsb_minus_record_arrival_min", "adsb_minus_record_departure_min",
    "observed_people_estimate", "notes",
]


def _local_time(date, hour):
    """The local clock time `hour` hours after midnight on `date`, to the minute (None when the log gives no time)."""
    return None if pd.isna(hour) else pd.Timestamp(date) + pd.Timedelta(minutes=round(float(hour) * 60))


_habeas = pd.read_csv(LEDGER_HABEAS_PATH)
for _col in ("arrived_utc", "departed_utc"):
    _habeas[_col] = pd.to_datetime(_habeas[_col]).dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)
_log = pd.read_csv(LEDGER_LOG_PATH).rename(columns={"tail": "reg"})
_ground = pd.read_csv(LEDGER_ADSB_PATH)
for _col in ("start_utc", "end_utc"):
    _ground[_col] = pd.to_datetime(_ground[_col]).dt.tz_localize("UTC").dt.tz_convert("America/New_York")
_ground = _ground.groupby(["utc_date", "tail"]).agg(first_ground=("start_utc", "min"), last_ground_end=("end_utc", "max")).reset_index()
for _col in ("first_ground", "last_ground_end"):  # hours since local midnight, as the observer log gives them
    _ground[_col] = _ground[_col].dt.hour + _ground[_col].dt.minute / 60 + _ground[_col].dt.second / 3600
_adsb = _log.merge(_ground, left_on=["date", "reg"], right_on=["utc_date", "tail"], how="left")
_adsb["found"] = np.where(_adsb["first_ground"].notna(), "yes", "no")
_adsb["arr_err_min"] = (_adsb["first_ground"] - _adsb["arr_local_hour"]) * 60  # ADS-B minus the observer log, in minutes
_adsb["dep_err_min"] = (_adsb["last_ground_end"] - _adsb["dep_local_hour"]) * 60
_faa = pd.read_csv(LEDGER_FAA_PATH).rename(columns={"tail": "reg"})

_stays = []
for _s in _habeas.itertuples():
    _stays.append(dict(source="Habeas Flight Watch", reg=_s.tail, arrival_et=_s.arrived_utc, departure_et=_s.departed_utc, from_airport=_s.from_iata,
                       to_airport=_s.to_iata, aircraft_type_habeas=_s.aircraft, operator_habeas=_s.operator, call_sign_in=_s.arrival_call_sign,
                       call_sign_out=_s.departure_call_sign, notes=""))
_first_habeas_day = _habeas["arrived_utc"].min().strftime("%Y-%m-%d")
for _e in _log[_log["date"] < _first_habeas_day].itertuples():  # the observer log covers the days before Habeas begins
    _stays.append(dict(source="Observer log", reg=_e.reg, arrival_et=_local_time(_e.date, _e.arr_local_hour), departure_et=_local_time(_e.date, _e.dep_local_hour),
                       from_airport=_e.from_airport, to_airport=_e.to_airport, aircraft_type_habeas=None, operator_habeas=None, call_sign_in=None,
                       call_sign_out=None, notes=""))

_visits = pd.DataFrame(_stays)
_visits["arrival_et"] = pd.to_datetime(_visits["arrival_et"])
_visits["departure_et"] = pd.to_datetime(_visits["departure_et"])
_visits["visit_date"] = _visits["arrival_et"].dt.strftime("%Y-%m-%d")
_visits["weekday"] = _visits["arrival_et"].dt.strftime("%a")
_visits["observed_people_estimate"] = ""
# Hand-maintained corrections (the overrides file): each row names one visit and one field, and must match exactly one visit.
for _o in pd.read_csv(LEDGER_OVERRIDES_PATH, dtype=str, keep_default_na=False).itertuples():
    _hit = (_visits["visit_date"] == _o.visit_date) & (_visits["reg"] == _o.tail)
    if _hit.sum() != 1:
        raise ValueError(f"The overrides file row for {_o.visit_date} {_o.tail} matches {int(_hit.sum())} visits; it must match one.")
    if _o.field in ("arrival_et", "departure_et"):
        _visits.loc[_hit, _o.field] = pd.Timestamp(_o.value)
    elif _o.field == "observed_people_estimate":
        _visits.loc[_hit, _o.field] = _o.value
    elif _o.field != "note":
        raise ValueError(f"The overrides file has an unknown field {_o.field!r}.")
    if _o.ledger_note:
        _visits.loc[_hit, "notes"] = _visits.loc[_hit, "notes"].map(lambda note: note if _o.ledger_note in note else "; ".join(part for part in (note, _o.ledger_note) if part))
_visits["ground_hours"] = ((_visits["departure_et"] - _visits["arrival_et"]).dt.total_seconds() / 3600).round(2)
_registry = _faa[["reg", "owner", "model", "seats", "cert_issue", "year"]].rename(columns={
    "owner": "registered_owner", "model": "faa_model", "seats": "faa_seats", "cert_issue": "faa_registered", "year": "faa_year_built"})
_visits = _visits.merge(_registry, on="reg", how="left")
_visits["faa_year_built"] = pd.to_numeric(_visits["faa_year_built"], errors="coerce").astype("Int64")
_adsb_check = _adsb[["date", "reg", "found", "arr_err_min", "dep_err_min"]].rename(columns={
    "date": "visit_date", "found": "adsb_tail_seen", "arr_err_min": "adsb_minus_record_arrival_min", "dep_err_min": "adsb_minus_record_departure_min"})
_visits = _visits.merge(_adsb_check.drop_duplicates(["visit_date", "reg"]), on=["visit_date", "reg"], how="left")
_visits["adsb_tail_seen"] = _visits["adsb_tail_seen"].fillna("not checked")
_short_stay = (_visits["ground_hours"] < 0.25) & (_visits["adsb_minus_record_departure_min"].abs() > 45)  # flagged, not changed
_visits.loc[_short_stay, "notes"] = _visits.loc[_short_stay, "notes"].map(
    lambda note: "; ".join(part for part in (note, "record shows a stay under 15 minutes, ADS-B shows the aircraft on the ground about an hour longer") if part))
_visits["arrival_et"] = _visits["arrival_et"].map(lambda t: t.strftime("%Y-%m-%d %H:%M"))
_visits["departure_et"] = _visits["departure_et"].map(lambda t: "" if pd.isna(t) else t.strftime("%Y-%m-%d %H:%M"))
VISIT_LEDGER = _visits.rename(columns={"reg": "tail"}).sort_values(["arrival_et", "tail"])[LEDGER_COLUMNS]
VISIT_LEDGER_CSV = VISIT_LEDGER.to_csv(index=False)
print(f"Visit ledger: {len(VISIT_LEDGER)} visits ({VISIT_LEDGER['source'].value_counts().to_dict()})")

# %% [markdown] tags=["report_internal"]
# ## Internal: Flights and transfers
#
# **Flights.** The Human Rights First extract lists one row per outbound flight segment from `YIP` (for example `Milwaukee → Ypsilanti → Alexandria`). A segment is a leg of a flight chain the Monitor classified as an ICE domestic transfer; it is not a passenger count.
#
# **Transfers.** A *transfer* is a Michigan facility book-out followed, within the same detention stay, by a book-in at a facility in another state within 12 hours. The main analysis excludes neighboring Ohio, Indiana, Illinois and Wisconsin, which can be reached by road. Dates use Eastern time. The window ends the day before the latest detention book-in so the final day is complete.

# %%
STAY_DATA_END = pd.Timestamp(query("SELECT MAX(CAST(stay_book_in_date_time AS DATE)) AS d FROM detention_stays", con=con)["d"].iloc[0])
WINDOW_END = STAY_DATA_END - pd.Timedelta(days=1)

flights_daily = pd.read_csv(YIP_DAILY_PATH, parse_dates=["date"]).rename(columns={"outbound_domestic_transfer_flights": "flights"})
segments = pd.read_csv(YIP_SEGMENTS_PATH, parse_dates=["date"])
# Monthly totals are counted from the route segments, by next stop (Alexandria, Harlingen, other).
_seg_month = segments["date"].dt.to_period("M").dt.to_timestamp()
_months = pd.period_range(flights_daily["date"].min(), flights_daily["date"].max(), freq="M").to_timestamp()
_next_city = segments["next_city"].fillna("")


def _monthly_count(mask=None):
    rows = segments["flights"] if mask is None else segments["flights"][mask]
    return rows.groupby(_seg_month[rows.index]).sum().reindex(_months, fill_value=0).astype(int).to_numpy()


monthly_flights = pd.DataFrame({"month": _months, "outbound_transfer_flights": _monthly_count(),
                                "to_alexandria_la": _monthly_count(_next_city.str.startswith("Alexandria")),
                                "to_harlingen_tx": _monthly_count(_next_city.str.startswith("Harlingen"))})
monthly_flights["to_other_destinations"] = (monthly_flights["outbound_transfer_flights"] - monthly_flights["to_alexandria_la"]
                                            - monthly_flights["to_harlingen_tx"])
flight_dates_all = set(flights_daily.loc[flights_daily["flights"] > 0, "date"])
flight_dates_window = {d for d in flight_dates_all if WINDOW_START <= d <= WINDOW_END}

moves_all = query(f"""
    WITH s AS (
        SELECT stay_ID, unique_identifier AS uid, detention_facility_code AS fac, state AS st,
               book_in_date_time AS bi, book_out_date_time AS bo,
               ROW_NUMBER() OVER (PARTITION BY stay_ID ORDER BY book_in_date_time, book_out_date_time) AS o
        FROM detention_stints
        WHERE NOT COALESCE(duplicate_drop_row, FALSE) AND unique_identifier IS NOT NULL
    ), last_departure AS (
        SELECT stay_ID, MAX(departed_date) AS departed_date, ARG_MAX(departure_country, departed_date) AS departure_country
        FROM detention_stints GROUP BY stay_ID
    )
    SELECT a.stay_ID, a.uid, a.fac AS from_fac, b.fac AS to_fac, b.st AS to_state,
           CAST((a.bo AT TIME ZONE 'America/New_York') AS DATE) AS move_date,
           (a.bo AT TIME ZONE 'America/New_York') AS bo_local,
           EPOCH(b.bi - a.bo) / 3600.0 AS gap_hours,
           d.departed_date, d.departure_country
    FROM s a
    JOIN s b ON a.stay_ID = b.stay_ID AND b.o = a.o + 1
    LEFT JOIN last_departure d ON d.stay_ID = a.stay_ID
    WHERE a.st = 'MI' AND b.st IS NOT NULL AND b.st <> 'MI' AND b.bi >= a.bo
      AND EPOCH(b.bi - a.bo) / 3600.0 <= 24
      AND a.bo >= TIMESTAMPTZ '{WINDOW_START:%Y-%m-%d}'
      AND a.bo < TIMESTAMPTZ '{(WINDOW_END + pd.Timedelta(days=1)):%Y-%m-%d}'
""", con=con)
moves_all["move_date"] = pd.to_datetime(moves_all["move_date"])
moves_all["bo_hour"] = pd.to_datetime(moves_all["bo_local"]).dt.hour + pd.to_datetime(moves_all["bo_local"]).dt.minute / 60
moves_all["departed_date"] = pd.to_datetime(moves_all["departed_date"])
moves_all["origin_group"] = moves_all["from_fac"].where(moves_all["from_fac"].isin(ORIGIN_COLORS), "other")

moves = moves_all[(moves_all["gap_hours"] <= MAX_GAP_HOURS) & ~moves_all["to_state"].isin(NEAR_STATES)].copy()
moves["on_flight_day"] = moves["move_date"].isin(flight_dates_window)
flight_moves = moves[moves["on_flight_day"]].copy()
flight_moves["days_to_departure"] = (flight_moves["departed_date"] - flight_moves["move_date"]).dt.days

calendar = pd.DataFrame({"date": pd.date_range(WINDOW_START, WINDOW_END)})
daily_moves = moves.groupby("move_date").size().rename("moves").reset_index().rename(columns={"move_date": "date"})
calendar = (calendar.merge(daily_moves, on="date", how="left").fillna({"moves": 0})
            .assign(flight_day=lambda d: d["date"].isin(flight_dates_window), batch_day=lambda d: d["moves"] >= BATCH_MIN))

facilities = pd.read_csv(FACILITIES_PATH).set_index("detention_facility_code")
FACILITY_LABELS = {
    "NRLKCMI": "North Lake (Baldwin, MI)", "CALHOMI": "Calhoun County (Battle Creek, MI)", "MONROMI": "Monroe County (MI)",
    "STCLAMI": "St. Clair County (Port Huron, MI)", "CHIPPMI": "Chippewa County (MI)",
    "JENADLA": "LaSalle ICE Processing Center (Jena, LA)", "JENATLA": "Alexandria Staging Facility (LA)",
    "LAWINCI": "Winn Correctional (Winnfield, LA)", "ADAMSMS": "Adams County (Natchez, MS)", "PIC": "Port Isabel (Los Fresnos, TX)",
    "JKPCCLA": "Jackson Parish (Jonesboro, LA)", "PINEPLA": "Pine Prairie (LA)", "RWCCMLA": "Richwood (Monroe, LA)",
    "RVRCCLA": "River Correctional (Ferriday, LA)", "URSLATX": "Ursula (McAllen, TX)",
}

def facility_label(code: str) -> str:
    if code in FACILITY_LABELS:
        return FACILITY_LABELS[code]
    if code in facilities.index:
        row = facilities.loc[code]
        return f"{row['detention_facility_name']} ({row['city']}, {row['state']})"
    return code

print(f"Window: {WINDOW_START:%Y-%m-%d} through {WINDOW_END:%Y-%m-%d} (latest detention book-in {STAY_DATA_END:%Y-%m-%d}); flight extract through {flights_daily['date'].max():%Y-%m-%d}")
print(f"Transfers out of Michigan (any state, up to 24h): {len(moves_all):,}; far-state transfers within {MAX_GAP_HOURS}h: {len(moves):,}; on flight days: {len(flight_moves):,} ({flight_moves['uid'].nunique():,} people)")

# %% [markdown] tags=["markdown-template:wr-intro"]
# # Willow Run Airport in the Deportation Pipeline
#
# Between {start:%B %-d} and {end:%B %-d, %Y}, ICE detention records show **{n_moves:,} transfers** of people from Michigan detention facilities to facilities in distant states on days when the Human Rights First ICE Flight Monitor lists an outbound ICE flight from Willow Run Airport in Ypsilanti ({n_people:,} people). {pct_departed:.0%} of those transfers are followed by a recorded departure from the United States, a median of **{med_days:.0f} days** after the person left Michigan.
#
# This report follows that path in five steps: the flights, the people who appear to be moved, where they come from and when they leave, where they go, and how quickly the journey ends. Two further sections explain how closely the two data sources agree and what the later flight data show. A final section says what none of this can show.

# %%
markdown(render_markdown_template("wr-intro", dict(
    start=WINDOW_START, end=WINDOW_END, n_moves=len(flight_moves), n_people=flight_moves["uid"].nunique(),
    pct_departed=flight_moves["departed_date"].notna().mean(), med_days=flight_moves["days_to_departure"].median(),
), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-intro")

# %% [markdown]
# ## 1. How often do ICE flights leave Willow Run?

# %%
seg_total = int(segments["flights"].sum())
seg_dates = segments["date"].nunique()
alex_segments = int(segments.loc[segments["next_city"].eq("Alexandria, LA"), "flights"].sum())
harlingen_segments = int(segments.loc[segments["next_city"].eq("Harlingen, TX"), "flights"].sum())
flight_day_calendar = flights_daily.loc[flights_daily["flights"] > 0].copy()
weekday_counts = flight_day_calendar["date"].dt.day_name().value_counts()
top_weekdays = list(weekday_counts.index[:3])
top_weekday_share = weekday_counts.iloc[:3].sum() / weekday_counts.sum()
peak_month_row = monthly_flights.loc[monthly_flights["outbound_transfer_flights"].idxmax()]
first_month_row, last_month_row = monthly_flights.iloc[0], monthly_flights.iloc[-1]
last_segment_date = segments["date"].max()

OUTPUT_TABLES["willow_run_flights_by_month"] = monthly_flights.assign(month=monthly_flights["month"].dt.strftime("%Y-%m"))
OUTPUT_TABLES["willow_run_flights_by_weekday"] = (
    weekday_counts.rename_axis("weekday").rename("flight_days").reset_index())

def _join_names(names):
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + f" and {names[-1]}"

# %% [markdown] tags=["markdown-template:wr-flights-summary"]
# The Flight Monitor extract lists **{n_segments} outbound flight segments** from Willow Run on {n_dates} dates between {first:%B %-d} and {last:%B %-d, %Y}. **{alex} of them ({alex_pct:.0%}) continue next to Alexandria, Louisiana**, the busiest domestic-transfer location in the Monitor's June 2026 report, and {harlingen} to Harlingen, Texas. Monthly segments rose from {jan_n} in January to {peak_n} in {peak_month} and stood at {last_n} in {last_month}. For context, the Monitor's February 2026 report counts 88 flights departing Ypsilanti in all of 2025.
#
# The flights keep a schedule. {top_days} account for {top_share:.0%} of flight days.
#
# These are segments, not people. The extract notes that two outbound segments to Milwaukee and one to Denver appear to be empty repositioning legs.

# %%
markdown(render_markdown_template("wr-flights-summary", dict(
    n_segments=seg_total, n_dates=seg_dates, first=segments["date"].min(), last=last_segment_date,
    alex=alex_segments, alex_pct=alex_segments / seg_total, harlingen=harlingen_segments,
    jan_n=int(first_month_row["outbound_transfer_flights"]), peak_n=int(peak_month_row["outbound_transfer_flights"]),
    peak_month=f"{peak_month_row['month']:%B}", last_n=int(last_month_row["outbound_transfer_flights"]), last_month=f"{last_month_row['month']:%B}",
    top_days=_join_names(f"{d}s" for d in top_weekdays), top_share=top_weekday_share,
), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-flights-summary")

# %%
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [2.2, 1]})
x = np.arange(len(monthly_flights))
bottom = np.zeros(len(monthly_flights))
for col, label, color in [("to_alexandria_la", "Next stop Alexandria, LA", RED), ("to_harlingen_tx", "Harlingen, TX", "#edae49"),
                          ("to_other_destinations", "Other", GRAY)]:
    ax.bar(x, monthly_flights[col], bottom=bottom, color=color, label=label, width=0.72)
    bottom += monthly_flights[col].to_numpy()
for xi, total in zip(x, monthly_flights["outbound_transfer_flights"]):
    ax.text(xi, total + 0.3, int(total), ha="center", fontsize=10, fontweight="bold")
ax.set_xticks(x, [f"{m:%b}" for m in monthly_flights["month"]])
ax.set_ylabel("Outbound flight segments from Willow Run")
ax.set_title("ICE flight segments leaving Willow Run, 2026", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper left")
ax.set_ylim(0, monthly_flights["outbound_transfer_flights"].max() * 1.18)
ax.spines[["top", "right"]].set_visible(False)

order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
wk = weekday_counts.reindex(order).fillna(0)
ax2.bar([d[:3] for d in order], wk.values, color=[TEAL if d in top_weekdays else GRAY for d in order])
for bar_x, v in enumerate(wk.values):
    ax2.text(bar_x, v + 1, int(v), ha="center", fontsize=10)
ax2.set_title("Days with a flight, by weekday", loc="left", fontweight="bold")
ax2.set_ylim(0, wk.max() * 1.15)
ax2.spines[["top", "right"]].set_visible(False)
fig.text(0.01, -0.03, "Source: Human Rights First ICE Flight Monitor extract (data/yip). Segments in flight chains the Monitor classified as domestic transfers; not counts of people.",
         fontsize=9, color="#555")
figman.render(fig, "willow_run_flights_by_month",
               alt_text="Monthly outbound ICE flight segments from Willow Run Airport in 2026, by next stop, and flight days by weekday")

# %% [markdown]
# ## 2. Who appears to be moved on those days?

# %%
flight_day_calendar_w = calendar[calendar["flight_day"]]
avg_flight = flight_day_calendar_w["moves"].mean()
avg_other = calendar.loc[~calendar["flight_day"], "moves"].mean()
origin_totals = flight_moves["from_fac"].value_counts()
peak_row = calendar.loc[calendar["moves"].idxmax()]
n_big = int(calendar["batch_day"].sum())
n_big_with_flight = int((calendar["batch_day"] & calendar["flight_day"]).sum())

origin_table = (flight_moves.groupby("from_fac").size().rename("transfers").reset_index()
                .assign(facility=lambda d: d["from_fac"].map(facility_label), share=lambda d: d["transfers"] / d["transfers"].sum())
                .sort_values("transfers", ascending=False))
OUTPUT_TABLES["willow_run_transfers_by_origin"] = origin_table.round(4)
OUTPUT_TABLES["willow_run_daily_transfers"] = (
    moves.groupby(["move_date", "origin_group"]).size().rename("transfers").reset_index()
    .assign(flight_day=lambda d: d["move_date"].isin(flight_dates_window)).rename(columns={"move_date": "date"}))

# %% [markdown] tags=["markdown-template:wr-people-summary"]
# On the {n_flight_days} days in this window with a listed Willow Run flight, **{avg_flight:.0f} people a day on average left Michigan facilities for distant states**; on the other {n_other_days} days the average was {avg_other:.1f}. The largest day was {peak_date:%B %-d, %Y}, when {peak_n} people left. {top_origin_pct:.0%} of the transfers came from North Lake Correctional Facility in Baldwin, the rest mainly from the Calhoun, Monroe and St. Clair county jails.
#
# **{n_big_with_flight} of the {n_big} days on which {batch_min} or more people left Michigan had a listed flight.** The timeline below puts the two together.

# %%
markdown(render_markdown_template("wr-people-summary", dict(
    n_flight_days=int(calendar["flight_day"].sum()), n_other_days=int((~calendar["flight_day"]).sum()),
    avg_flight=avg_flight, avg_other=avg_other, peak_date=peak_row["date"], peak_n=int(peak_row["moves"]),
    top_origin_pct=origin_totals.get("NRLKCMI", 0) / origin_totals.sum(),
    n_big_with_flight=n_big_with_flight, n_big=n_big, batch_min=BATCH_MIN,
), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-people-summary")
fmt_table(origin_table[["facility", "transfers", "share"]].assign(share=lambda d: (d["share"] * 100).round(1).astype(str) + "%"),
          title="Transfers out of Michigan on flight days, by origin facility")

# %%
fig, (ax, axf) = plt.subplots(2, 1, figsize=(13, 6.8), sharex=True, gridspec_kw={"height_ratios": [5, 1]})
bottoms = np.zeros(len(calendar))
for group in ["NRLKCMI", "CALHOMI", "MONROMI", "STCLAMI", "other"]:
    counts = (moves[moves["origin_group"] == group].groupby("move_date").size().reindex(calendar["date"]).fillna(0).to_numpy())
    label = {"other": "Other Michigan facilities"}.get(group, facility_label(group))
    ax.bar(calendar["date"], counts, bottom=bottoms, color=ORIGIN_COLORS[group], width=1.0, label=label)
    bottoms += counts
ax.set_ylabel("People leaving Michigan for\ndistant states, per day")
ax.set_title("People leaving Michigan detention for other states, and Willow Run flight days, 2026", loc="left", fontweight="bold")
ax.set_ylim(0, calendar["moves"].max() * 1.2)
ax.legend(frameon=False, loc="upper right", ncol=1, fontsize=9.5)
ax.spines[["top", "right"]].set_visible(False)
ax.annotate(f"{int(peak_row['moves'])} people\n{peak_row['date']:%b %-d}", xy=(peak_row["date"], peak_row["moves"]),
            xytext=(peak_row["date"] + pd.Timedelta(days=9), peak_row["moves"] - 3), fontsize=10, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=DARK))
no_flight_big = calendar[calendar["batch_day"] & ~calendar["flight_day"]]
if len(no_flight_big):
    ax.scatter(no_flight_big["date"], no_flight_big["moves"] + 2.5, marker="v", color=DARK, s=36, zorder=5)
    ax.annotate(f"{len(no_flight_big)} days with {BATCH_MIN}+ people\nand no listed flight",
                xy=(no_flight_big["date"].mean(), no_flight_big["moves"].max() + 5), xytext=(no_flight_big["date"].mean() - pd.Timedelta(days=24), 58),
                ha="center", fontsize=9, color=DARK, arrowprops=dict(arrowstyle="-", color=DARK, linewidth=0.8))

for d in sorted(flight_dates_window):
    axf.vlines(d, 0, 1, color=RED, linewidth=1.6)
axf.set_yticks([])
axf.set_ylim(0, 1)
axf.set_ylabel("Flight\ndays", rotation=0, ha="right", va="center")
axf.spines[["top", "right", "left"]].set_visible(False)
axf.xaxis.set_major_locator(mdates.MonthLocator())
axf.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
axf.set_xlim(WINDOW_START - pd.Timedelta(days=1), WINDOW_END + pd.Timedelta(days=1))
fig.text(0.01, 0.0, f"Sources: ICE detention stints (transfers within {MAX_GAP_HOURS} hours to a facility outside Michigan and its neighbors OH, IN, IL, WI); "
         "Human Rights First ICE Flight Monitor extract (flight days). The match is by date only.", fontsize=9, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1))
figman.render(fig, "willow_run_michigan_transfers_and_flights",
               alt_text="Daily number of people leaving Michigan detention for distant states, stacked by facility, above a strip marking Willow Run flight days")

# %% [markdown] tags=["markdown-template:wr-origins"]
# ## 3. Where do Willow Run ICE flight detainees come from?
#
# **On flight days, {n_fac} Michigan facilities sent people to distant states, but {top_n} of them account for {top_share:.0%} of the transfers.** {top_name} supplied {top1_share:.0%}. {second_text}
#
# {distance_text} The distance matters for timing: if people travel to the airport by road, as seems likely, a vehicle would leave a facility at least the length of the drive before the flight.
#
# **North Lake takes part in the large groups.** On the {n_batch} days when {batch_min} or more people left Michigan, North Lake had at least five people booked out on {nl_batch:.0%} of them, Calhoun County on {cal_batch:.0%}, and Monroe County on {mon_batch:.0%}. North Lake's share of the people moved stayed between {nl_min:.0%} and {nl_max:.0%} in every month with enough transfers to measure, so the mix has been stable even though other parts of the pattern changed (Section 3.1).
#
# These counts cover only people booked out of Michigan facilities. Flight chains often start elsewhere (for example Milwaukee or Alexandria), and people from those places are not visible in this analysis.

# %%
import math

def miles_between(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in miles."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * math.asin(math.sqrt(a))

_batch_set = set(calendar.loc[calendar["batch_day"], "date"])
_batch_moves = moves[moves["move_date"].isin(_batch_set)]
_rows = []
for _code, _n in flight_moves["from_fac"].value_counts().items():
    _fac = facilities.loc[_code] if _code in facilities.index else None
    _per_day = _batch_moves[_batch_moves["from_fac"] == _code].groupby("move_date").size()
    _rows.append(dict(
        facility_code=_code, facility=facility_label(_code), city=(_fac["city"] if _fac is not None else None),
        miles_to_willow_run=(miles_between(float(_fac["latitude"]), float(_fac["longitude"]), *YIP_LAT_LON) if _fac is not None else np.nan),
        transfers=int(_n), share=_n / len(flight_moves),
        group_days_with_5plus=int((_per_day >= 5).sum()), share_of_group_days=float((_per_day >= 5).sum() / max(1, len(_batch_set))),
        median_people_on_those_days=float(_per_day[_per_day >= 5].median()) if (_per_day >= 5).any() else np.nan))
origin_facilities = pd.DataFrame(_rows)
OUTPUT_TABLES["willow_run_origin_facilities"] = origin_facilities.round(4)

_top = origin_facilities.reset_index(drop=True)
_cum = _top["share"].cumsum()
_top_n = int((_cum < 0.95).sum() + 1)
_by_code = origin_facilities.set_index("facility_code")
_month_share = (moves.assign(month=lambda d: d["move_date"].dt.to_period("M"))
                .groupby("month").apply(lambda g: pd.Series(dict(n=len(g), nl=(g["origin_group"] == "NRLKCMI").mean())), include_groups=False))
_month_share = _month_share[_month_share["n"] >= 50]

def _name(code: str) -> str:
    return FACILITY_LABELS.get(code, facility_label(code))

def _dist(code: str) -> str:
    return f"{_name(code)} is about {_by_code.loc[code, 'miles_to_willow_run']:.0f} miles"

_codes = [c for c in ("NRLKCMI", "CALHOMI", "MONROMI", "STCLAMI") if c in _by_code.index]
ORIGINS = dict(
    n_fac=len(origin_facilities), top_n=_top_n, top_share=float(_cum.iloc[_top_n - 1]),
    top_name=_name(_top["facility_code"].iloc[0]), top1_share=float(_top["share"].iloc[0]),
    second_text=(f"{_name(_top['facility_code'].iloc[1])} supplied {_top['share'].iloc[1]:.0%}"
                 + (f" and {_name(_top['facility_code'].iloc[2])} {_top['share'].iloc[2]:.0%}." if len(_top) > 2 else ".")),
    distance_text=("Measured in a straight line to Willow Run, " + _join_names([_dist(c) for c in _codes]).replace(" miles,", " miles,") + " away."),
    n_batch=len(_batch_set), batch_min=BATCH_MIN,
    nl_batch=float(_by_code.loc["NRLKCMI", "share_of_group_days"]), cal_batch=float(_by_code.loc["CALHOMI", "share_of_group_days"]),
    mon_batch=float(_by_code.loc["MONROMI", "share_of_group_days"]) if "MONROMI" in _by_code.index else 0.0,
    nl_min=float(_month_share["nl"].min()), nl_max=float(_month_share["nl"].max()),
)
markdown(render_markdown_template("wr-origins", ORIGINS, notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-origins")
fmt_table(origin_facilities.head(6).assign(
    miles=lambda d: d["miles_to_willow_run"].round(0).astype(int), people=lambda d: d["transfers"], pct=lambda d: (d["share"] * 100).round(0).astype(int).astype(str) + "%",
    group_days=lambda d: (d["share_of_group_days"] * 100).round(0).astype(int).astype(str) + "%")[["facility", "miles", "people", "pct", "group_days"]]
    .rename(columns={"facility": "Facility", "miles": "Miles to Willow Run", "people": "People (flight days)", "pct": "Share", "group_days": "Group days with 5+ people"}),
    title="Michigan facilities sending people on flight days")

# %%
fig, ax = plt.subplots(figsize=(11, 3.6))
_plot = origin_facilities[origin_facilities["transfers"] >= 25].head(5).iloc[::-1]
_colors = [ORIGIN_COLORS.get(c, ORIGIN_COLORS["other"]) for c in _plot["facility_code"]]
ax.barh(_plot["facility"], _plot["transfers"], color=_colors, height=0.62)
for _i, (_n, _m, _g) in enumerate(zip(_plot["transfers"], _plot["miles_to_willow_run"], _plot["share_of_group_days"])):
    ax.text(_n + _plot["transfers"].max() * 0.01, _i, f"{int(_n):,} people  |  {_m:.0f} miles from Willow Run  |  in {_g:.0%} of group days", va="center", fontsize=9.5)
ax.set_xlim(0, _plot["transfers"].max() * 1.5)
ax.set_xlabel("People leaving Michigan for distant states on flight days")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("A few facilities supply nearly everyone", loc="left", fontweight="bold", fontsize=12)
fig.text(0.01, -0.07, "Facilities with at least 25 people. Miles are straight-line distances, not driving distances. Group day: 20 or more people left Michigan that day. Source: ICE detention records.", fontsize=8.5, color="#555")
figman.render(fig, "willow_run_origin_facilities",
               alt_text="Bar chart of people leaving each of the main Michigan detention facilities for distant states on flight days, with each facility's distance from Willow Run and the share of large-group days it took part in")

# %% [markdown] tags=["report_internal"]
# ## Internal: Predictability of batch days and book-out times
#
# Inputs to the "When do people leave Michigan facilities?" section. The *current* period starts at `CURRENT_START`; earlier months are history. Book-out times are record times in Eastern time, not observed loading times. Chances are shares of past days with 80% intervals from a Beta posterior (uniform prior).

# %%
from scipy.stats import beta as beta_dist

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WATCH_MIN = 5                      # a watcher "sees a batch" if at least this many people are booked out of North Lake in the watch window
WATCH_STARTS = np.arange(5.0, 13.01, 0.5)
WATCH_LENGTHS = (2, 4)
PERIOD_LABELS = {"current": f"{CURRENT_START:%B %-d} onward", "earlier": f"before {CURRENT_START:%B %-d}"}

def share_interval(k: int, n: int, level: float = 0.8) -> tuple[float, float, float]:
    """Share k/n with a Beta(1+k, 1+n-k) credible interval."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = beta_dist.ppf([(1 - level) / 2, 1 - (1 - level) / 2], 1 + k, 1 + n - k)
    return k / n, float(lo), float(hi)

def clock(hour: float) -> str:
    h24 = int(hour) % 24
    minutes = int(round((hour - int(hour)) * 60))
    if minutes == 60:
        h24, minutes = (h24 + 1) % 24, 0
    return f"{(h24 % 12) or 12}:{minutes:02d} {'a.m.' if h24 < 12 else 'p.m.'}"

cal = calendar.assign(weekday=calendar["date"].dt.day_name(), current=calendar["date"] >= CURRENT_START,
                      month=calendar["date"].dt.to_period("M"))
batch_dates = set(cal.loc[cal["batch_day"], "date"])
period_masks = {"current": cal["current"], "earlier": ~cal["current"]}

# Batch days by weekday and period
_rows = []
for _period, _mask in period_masks.items():
    for _wd in WEEKDAYS:
        _sub = cal[_mask & (cal["weekday"] == _wd)]
        if _sub.empty:
            continue
        _k, _n = int(_sub["batch_day"].sum()), len(_sub)
        _p, _lo, _hi = share_interval(_k, _n)
        _rows.append(dict(period=PERIOD_LABELS[_period], weekday=_wd, days=_n, batch_days=_k, share=_p, share_low80=_lo, share_high80=_hi))
batch_by_weekday = pd.DataFrame(_rows)
OUTPUT_TABLES["willow_run_batch_days_by_weekday"] = batch_by_weekday.round(4)
_cur_wd = batch_by_weekday[batch_by_weekday["period"] == PERIOD_LABELS["current"]].set_index("weekday")
ACTIVE_WEEKDAYS = [d for d in WEEKDAYS if d in _cur_wd.index and _cur_wd.loc[d, "share"] >= 0.5]

# Chance that a watch at North Lake sees a batch, current period
_nl = moves[moves["origin_group"] == "NRLKCMI"]
_nl_hours = {d: g["bo_hour"].to_numpy() for d, g in _nl.groupby("move_date")}

def watch_event(day, start: float, length: float) -> bool:
    hours = _nl_hours.get(day)
    return hours is not None and int(((hours >= start) & (hours < start + length)).sum()) >= WATCH_MIN

_cur_days = cal[cal["current"]]
_rows = []
for _label, _wds in [(wd, [wd]) for wd in ACTIVE_WEEKDAYS] + [("All active weekdays", ACTIVE_WEEKDAYS)]:
    _days = _cur_days.loc[_cur_days["weekday"].isin(_wds), "date"].tolist()
    for _length in WATCH_LENGTHS:
        for _start in WATCH_STARTS:
            _k = sum(watch_event(d, _start, _length) for d in _days)
            _p, _lo, _hi = share_interval(_k, len(_days))
            _rows.append(dict(weekday=_label, window_hours=_length, start_hour=_start, start_time=clock(_start), days=len(_days),
                              days_with_batch=_k, share=_p, share_low80=_lo, share_high80=_hi))
watch_chances = pd.DataFrame(_rows)
OUTPUT_TABLES["willow_run_watch_window_chances"] = watch_chances.round(4)
_pooled = watch_chances[watch_chances["weekday"] == "All active weekdays"]
_best2 = _pooled[_pooled["window_hours"] == 2].sort_values(["share", "start_hour"], ascending=[False, True]).iloc[0]
_best4 = _pooled[_pooled["window_hours"] == 4].sort_values(["share", "start_hour"], ascending=[False, True]).iloc[0]

# Book-out times on batch days by origin and period
def book_out_days(origin: str, period: str) -> pd.DataFrame:
    mask = period_masks[period]
    dates = set(cal.loc[mask & cal["batch_day"], "date"])
    sub = moves[moves["move_date"].isin(dates) & (moves["origin_group"] == origin)]
    per_day = sub.groupby("move_date")["bo_hour"].agg(transfers="size", median_hour="median",
                                                      q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)).reset_index()
    return per_day[per_day["transfers"] >= WATCH_MIN]

def window_share(frame: pd.DataFrame, lo: float, hi: float) -> float:
    return float(((frame["median_hour"] >= lo) & (frame["median_hour"] < hi)).mean())

_rows = []
for _period in ("current", "earlier"):
    for _origin in ("NRLKCMI", "CALHOMI"):
        _f = book_out_days(_origin, _period)
        if len(_f) < 5:
            continue
        _rows.append(dict(period=PERIOD_LABELS[_period], origin_group=_origin, batch_days=len(_f), median_book_out_hour=_f["median_hour"].median(),
                          share_7_to_10=window_share(_f, 7, 10), share_6_to_12=window_share(_f, 6, 12), share_5_to_14=window_share(_f, 5, 14),
                          middle_half_width_minutes=((_f["q75"] - _f["q25"]).median() * 60)))
batch_book_out_times = pd.DataFrame(_rows)
OUTPUT_TABLES["willow_run_batch_book_out_times"] = batch_book_out_times.round(4)

# Month-by-month pattern
_bt = moves[moves["move_date"].isin(batch_dates)].assign(month=lambda d: d["move_date"].dt.to_period("M"))
_rows = []
for _month, _g in cal.groupby("month"):
    _b = _bt[_bt["month"] == _month]
    _wed = _g[_g["weekday"] == "Wednesday"]
    _rows.append(dict(month=str(_month), days=len(_g), batch_days=int(_g["batch_day"].sum()), people_on_batch_days=int(_g.loc[_g["batch_day"], "moves"].sum()),
                      median_batch_size=_g.loc[_g["batch_day"], "moves"].median() if _g["batch_day"].any() else np.nan,
                      wednesday_batch_share=_wed["batch_day"].mean() if len(_wed) else np.nan,
                      texas_share_of_transfers=float((_b["to_state"] == "TX").mean()) if len(_b) else np.nan,
                      north_lake_share_of_transfers=float((_b["origin_group"] == "NRLKCMI").mean()) if len(_b) else np.nan,
                      median_book_out_hour=_b.groupby("move_date")["bo_hour"].median().median() if len(_b) else np.nan))
pattern_by_month = pd.DataFrame(_rows)
OUTPUT_TABLES["willow_run_batch_pattern_by_month"] = pattern_by_month.round(4)

# Summary values for the text
_cur_b = cal[cal["current"] & cal["batch_day"]]; _old_b = cal[~cal["current"] & cal["batch_day"]]
_cur_bt = _bt[_bt["move_date"] >= CURRENT_START]; _old_bt = _bt[_bt["move_date"] < CURRENT_START]
_nl_cur = batch_book_out_times[(batch_book_out_times["period"] == PERIOD_LABELS["current"]) & (batch_book_out_times["origin_group"] == "NRLKCMI")].iloc[0]
_gaps = pd.Series(sorted(_cur_b["date"])).diff().dt.days.dropna()
_seg_after = segments[segments["date"] > WINDOW_END].assign(weekday=lambda d: d["date"].dt.day_name())
_seg_recent_off = segments[(segments["date"] >= "2026-07-01") & segments["date"].dt.day_name().isin(["Monday", "Friday", "Saturday"])]
_wd_text = lambda d: f"{int(_cur_wd.loc[d, 'batch_days'])} of {int(_cur_wd.loc[d, 'days'])} {d}s"
CUR = dict(
    cur_start=CURRENT_START, cur_end=WINDOW_END, cur_days=int(cal["current"].sum()), cur_batch=len(_cur_b), cur_pct=len(_cur_b) / int(cal["current"].sum()),
    cur_people=int(_cur_b["moves"].sum()), cur_size=float(_cur_b["moves"].median()), cur_max=int(_cur_b["moves"].max()),
    active_text=_join_names([d + "s" for d in ACTIVE_WEEKDAYS]), counts_text=_join_names([_wd_text(d) for d in ACTIVE_WEEKDAYS]),
    cur_off_days=int(cal[cal["current"] & ~cal["weekday"].isin(ACTIVE_WEEKDAYS)].shape[0]),
    cur_off_batch=int(cal[cal["current"] & ~cal["weekday"].isin(ACTIVE_WEEKDAYS)]["batch_day"].sum()),
    cur_median=clock(float(_cur_bt.groupby("move_date")["bo_hour"].median().median())),
    nl_share=float((_cur_bt["origin_group"] == "NRLKCMI").mean()), cal_share=float((_cur_bt["origin_group"] == "CALHOMI").mean()),
    nl_6_12=float(_nl_cur["share_6_to_12"]), nl_7_10=float(_nl_cur["share_7_to_10"]), nl_5_14=float(_nl_cur["share_5_to_14"]),
    nl_width=float(_nl_cur["middle_half_width_minutes"]),
    best2_start=clock(float(_best2["start_hour"])), best2_end=clock(float(_best2["start_hour"]) + 2), best2_p=float(_best2["share"]), best2_lo=float(_best2["share_low80"]), best2_hi=float(_best2["share_high80"]),
    best4_start=clock(float(_best4["start_hour"])), best4_end=clock(float(_best4["start_hour"]) + 4), best4_p=float(_best4["share"]), best4_lo=float(_best4["share_low80"]), best4_hi=float(_best4["share_high80"]),
    gap_max=int(_gaps.max()), gap_le2=float((_gaps <= 2).mean()),
    old_days=int((~cal["current"]).sum()), old_batch=len(_old_b), old_size=float(_old_b["moves"].median()),
    old_wed=float(_old_b["weekday"].eq("Wednesday").sum() / max(1, int((cal[~cal["current"]]["weekday"] == "Wednesday").sum()))),
    cur_wed=float(_cur_wd.loc["Wednesday", "share"]) if "Wednesday" in _cur_wd.index else float("nan"),
    old_tx=float((_old_bt["to_state"] == "TX").mean()), cur_tx=float((_cur_bt["to_state"] == "TX").mean()),
    old_per_month=len(_old_b) / (int((~cal["current"]).sum()) / 30.4), cur_per_month=len(_cur_b) / (int(cal["current"].sum()) / 30.4),
    old_median=clock(float(_old_bt.groupby("move_date")["bo_hour"].median().median())),
    after_n=len(_seg_after), after_first=_seg_after["date"].min(), after_last=_seg_after["date"].max(),
    after_four=float(_seg_after["weekday"].isin(["Sunday", "Tuesday", "Wednesday", "Thursday"]).mean()) if len(_seg_after) else float("nan"),
    recent_off=len(_seg_recent_off),
)
globals().update(CUR)  # the report and guide text read these names from the notebook namespace
print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in CUR.items()})
display(batch_by_weekday.round(2)); display(batch_book_out_times.round(2)); display(pattern_by_month.round(2))

# %% [markdown] tags=["markdown-template:wr-when-current"]
# ### 3.1 When do detainees depart Michigan facilities?
#
# **Since {cur_start:%B %-d}, large groups have left Michigan detention for distant states on {cur_batch} of {cur_days} days ({cur_pct:.0%}), and only on {active_text}.** A "large group" here means {batch_min} or more people booked out on the same day; the typical group is about {cur_size:.0f} people. In that period a group left on {counts_text}. None left on any of the other {cur_off_days} days, the Mondays, Fridays and Saturdays. Groups followed each other closely: {gap_le2:.0%} of the gaps between group days were two days or less, and the longest was {gap_max} days.
#
# **Nearly all of it is in the morning, and most of it is from North Lake.** The typical day's book-out time was around {cur_median} (Eastern time). North Lake in Baldwin supplied {nl_share:.0%} of the people on these days and Calhoun County in Battle Creek {cal_share:.0%}. At North Lake the day's typical book-out fell between 7 and 10 a.m. on {nl_7_10:.0%} of group days and between 6 a.m. and noon on {nl_6_12:.0%}. Within a day the group moves together: the middle half of North Lake book-outs happen within about {nl_width:.0f} minutes of each other.
#
# **What that means for a watch.** On {active_text} since {cur_start:%B %-d}, a two-hour watch at North Lake starting at {best2_start} (until {best2_end}) saw at least five people booked out on {best2_p:.0%} of days (plausible range {best2_lo:.0%} to {best2_hi:.0%}). A four-hour watch from {best4_start} to {best4_end} saw it on {best4_p:.0%} ({best4_lo:.0%} to {best4_hi:.0%}). Those windows were picked because they did best on these same days, so a future watch will probably do somewhat worse. Longer is worth more than starting at exactly the right moment.

# %%
markdown(render_markdown_template("wr-when-current", dict(CUR, batch_min=BATCH_MIN), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-when-current")

# %%
# Figure: one cell per day, weeks across, weekdays down. Batch days are shaded by number of people; earlier months are faded.
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

_monday0 = WINDOW_START - pd.Timedelta(days=WINDOW_START.weekday())
_cmap = LinearSegmentedColormap.from_list("batch", ["#bfe0e6", TEAL, "#00404d"])
_norm = Normalize(vmin=BATCH_MIN, vmax=60, clip=True)
fig, ax = plt.subplots(figsize=(11, 3.5))
for _row in cal.itertuples():
    _w, _d = (_row.date - _monday0).days // 7, _row.date.weekday()
    _faded = 0.5 if not _row.current else 1.0
    _color = _cmap(_norm(_row.moves)) if _row.batch_day else "#ececec"
    ax.add_patch(Rectangle((_w + 0.04, _d + 0.04), 0.92, 0.92, facecolor=_color, alpha=_faded, edgecolor="none"))
    if _row.flight_day:
        ax.plot(_w + 0.5, _d + 0.5, "o", color="white" if _row.batch_day else DARK, markersize=2.6, alpha=_faded)
_n_weeks = (WINDOW_END - _monday0).days // 7 + 1
_cur_week = (CURRENT_START - _monday0).days // 7
ax.axvline(_cur_week + (CURRENT_START.weekday() / 7), color=DARK, lw=1.2, ls="--")
ax.text(_cur_week + CURRENT_START.weekday() / 7 + 0.3, -0.35, "Current pattern", fontsize=10, fontweight="bold", color=DARK, va="bottom")
ax.text(_cur_week + CURRENT_START.weekday() / 7 - 0.3, -0.35, "Earlier months", fontsize=10, color="#666", ha="right", va="bottom")
ax.set_xlim(0, _n_weeks); ax.set_ylim(7, -0.9)
ax.set_yticks([i + 0.5 for i in range(7)], [d[:3] for d in WEEKDAYS])
_firsts = [(d, (d - _monday0).days // 7) for d in pd.date_range(WINDOW_START, WINDOW_END, freq="MS")]
ax.set_xticks([w + 0.5 for _, w in _firsts], [f"{d:%b}" for d, _ in _firsts])
ax.tick_params(length=0); ax.spines[:].set_visible(False)
ax.set_title("Large groups leave on Sundays, Tuesdays, Wednesdays and Thursdays", loc="left", fontweight="bold", fontsize=12, pad=14)
_cax = fig.add_axes((0.80, 0.90, 0.13, 0.03))
_cax.imshow(np.linspace(0, 1, 100)[None, :], aspect="auto", cmap=_cmap); _cax.set_yticks([])
_cax.set_xticks([0, 99], [f"{BATCH_MIN}", "60+"]); _cax.tick_params(labelsize=8, length=0)
fig.text(0.80, 0.955, "People leaving Michigan that day", fontsize=8.5, color="#444")
fig.text(0.01, -0.04, "Gray: fewer than 20 people. Dot: a Willow Run flight is listed that day. Sources: ICE detention records; Human Rights First extract.", fontsize=8.5, color="#555")
figman.render(fig, "willow_run_batch_calendar",
               alt_text="Calendar strip of days from January to early August 2026, showing which days had 20 or more people leaving Michigan detention for distant states, with a marker for listed Willow Run flights")

# %%
# Figure: chance of seeing a batch leave North Lake during a watch, current period
fig, axes = plt.subplots(1, len(ACTIVE_WEEKDAYS), figsize=(11, 3.7), sharey=True)
for ax, _wd in zip(np.atleast_1d(axes), ACTIVE_WEEKDAYS):
    _w2 = watch_chances[(watch_chances["weekday"] == _wd) & (watch_chances["window_hours"] == 2)]
    _w4 = watch_chances[(watch_chances["weekday"] == _wd) & (watch_chances["window_hours"] == 4)]
    ax.fill_between(_w2["start_hour"], _w2["share_low80"] * 100, _w2["share_high80"] * 100, color=TEAL, alpha=0.2, lw=0)
    ax.plot(_w2["start_hour"], _w2["share"] * 100, color=TEAL, lw=2.2, label="2-hour watch")
    ax.plot(_w4["start_hour"], _w4["share"] * 100, color=DARK, lw=1.6, ls="--", label="4-hour watch")
    ax.set_title(f"{_wd}s (n = {int(_w2['days'].iloc[0])} days)", loc="left", fontsize=11, fontweight="bold")
    ax.set_xticks([6, 8, 10, 12], ["6 a.m.", "8", "10", "noon"])
    ax.set_xlim(5, 13); ax.set_ylim(0, 100); ax.spines[["top", "right"]].set_visible(False)
np.atleast_1d(axes)[0].set_ylabel("Share of days with a batch\nbooked out during the watch (%)")
np.atleast_1d(axes)[0].legend(frameon=False, loc="upper left", fontsize=9)
fig.supxlabel("Time the watch starts", fontsize=10)
fig.suptitle(f"Chance of seeing at least {WATCH_MIN} people booked out of North Lake, {CURRENT_START:%B %-d} onward", x=0.01, ha="left", fontweight="bold", fontsize=12)
fig.text(0.01, -0.04, "Shaded band: 80% plausible range for the 2-hour watch. Past days only; book-out is a record time, not observed loading.", fontsize=8.5, color="#555")
fig.tight_layout()
figman.render(fig, "willow_run_watch_window_chances",
               alt_text="For Sundays, Tuesdays, Wednesdays and Thursdays since May 1, the share of days on which at least five people were booked out of North Lake during a 2-hour or 4-hour watch, by start time")

# %%
# Figure: when book-outs happen, one dot per batch day
fig, ax = plt.subplots(figsize=(11, 3.4))
_series = [("North Lake, current", "NRLKCMI", "current", TEAL), ("Calhoun County, current", "CALHOMI", "current", "#edae49"),
         ("North Lake, earlier months", "NRLKCMI", "earlier", GRAY)]
_rng = np.random.default_rng(0)
ax.axvspan(6, 12, color="#f2f2f2", zorder=0)
for _i, (_label, _origin, _period, _color) in enumerate(_series):
    _f = book_out_days(_origin, _period)
    ax.scatter(_f["median_hour"], _i + _rng.uniform(-0.18, 0.18, len(_f)), s=28, color=_color, alpha=0.75, edgecolor="none", zorder=3)
    ax.plot([_f["median_hour"].quantile(0.25), _f["median_hour"].quantile(0.75)], [_i + 0.34, _i + 0.34], color=DARK, lw=3, solid_capstyle="butt")
    ax.plot([_f["median_hour"].median()] * 2, [_i + 0.27, _i + 0.41], color=DARK, lw=2)
    ax.text(15.1, _i, f"{len(_f)} days", va="center", fontsize=9, color="#555")
ax.set_yticks(range(len(_series)), [r[0] for r in _series]); ax.set_ylim(len(_series) - 0.4, -0.55)
ax.set_xlim(5, 15); ax.set_xticks(range(5, 16), ["5 a.m." if h == 5 else "noon" if h == 12 else "1 p.m." if h == 13 else str(h if h <= 12 else h - 12) for h in range(5, 16)])
ax.set_xlabel("Median book-out time on the day (Eastern)")
ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(axis="y", length=0)
ax.set_title("Most groups are booked out between 7 and 10 a.m.", loc="left", fontweight="bold", fontsize=12)
fig.text(0.01, -0.07, "One dot per day with a batch. Bar: middle half of days; tick: median. Shaded: 6 a.m. to noon.", fontsize=8.5, color="#555")
figman.render(fig, "willow_run_book_out_times",
               alt_text="Dots showing the median book-out time on each day with a batch, for North Lake and Calhoun County since May 1 and for North Lake in earlier months")

# %% [markdown] tags=["report_internal"]
# ## Internal: Flight chains and takeoff times
#
# The Habeas Flight Watch flight-chain file has one row per chain of flights, with takeoff time, flight time, destination, landing time and time on the ground for each leg. Times are UTC (checked against the visit table). The lag below compares each group day's median book-out with the takeoff time on days with exactly one departure from Willow Run.

# %%
def parse_flight_chains(path: Path) -> pd.DataFrame:
    """Turn the wide chain file (call sign, tail, start, year, then five columns per leg) into one row per leg."""
    raw = pd.read_csv(path, header=None, skiprows=1, dtype=str)
    rows = []
    for chain, r in raw.iterrows():
        origin, previous = r[2], None
        for k in range(4, len(r) - 4, 5):
            if not isinstance(r[k], str):
                break
            takeoff = pd.Timestamp(f"{r[3]}-{r[k]}")
            landed = pd.Timestamp(f"{r[3]}-{r[k + 3]}")
            if previous is not None and takeoff < previous:        # chain runs across New Year
                takeoff, landed = takeoff + pd.DateOffset(years=1), landed + pd.DateOffset(years=1)
            if landed < takeoff:
                landed = landed + pd.DateOffset(years=1)
            rows.append(dict(chain=chain, call_sign=r[0], tail_number=r[1], leg=(k - 4) // 5, from_airport=origin, takeoff_utc=takeoff,
                             flight_time=r[k + 1], to_airport=r[k + 2], landed_utc=landed, ground_time=r[k + 4] if isinstance(r[k + 4], str) else ""))
            origin, previous = r[k + 2], landed
    return pd.DataFrame(rows)

chain_legs = parse_flight_chains(FLIGHT_CHAINS_PATH)
departures = chain_legs[chain_legs["from_airport"].eq("KYIP")].copy()
departures["takeoff_et"] = departures["takeoff_utc"].dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)
departures["date"] = departures["takeoff_et"].dt.normalize()
departures["takeoff_hour"] = departures["takeoff_et"].dt.hour + departures["takeoff_et"].dt.minute / 60
_departures_per_day = departures.groupby("date").size()

_batch_dates = cal.loc[cal["batch_day"], "date"]
_bo_day = moves[moves["move_date"].isin(set(_batch_dates))].groupby("move_date").agg(transfers=("bo_hour", "size"), median_book_out_hour=("bo_hour", "median"))
_rows = []
for _date, _r in _bo_day.iterrows():
    if _departures_per_day.get(_date, 0) == 1:
        _d = departures[departures["date"] == _date].iloc[0]
        _rows.append(dict(date=_date, period=PERIOD_LABELS["current" if _date >= CURRENT_START else "earlier"], transfers=int(_r["transfers"]),
                          median_book_out_hour=float(_r["median_book_out_hour"]), takeoff_hour=float(_d["takeoff_hour"]),
                          lag_hours=float(_d["takeoff_hour"] - _r["median_book_out_hour"]), next_airport=_d["to_airport"], tail_number=_d["tail_number"], call_sign=_d["call_sign"]))
takeoff_lag = pd.DataFrame(_rows)
OUTPUT_TABLES["willow_run_takeoff_lag"] = takeoff_lag.assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d")).round(3)

_in_window = lambda x: (x >= 2) & (x <= 4)
_rng = np.random.default_rng(2026)
_shuffle, _shuffle_iqr = [], []
for _ in range(5000):
    _l = takeoff_lag["takeoff_hour"].to_numpy() - _rng.permutation(takeoff_lag["median_book_out_hour"].to_numpy())
    _shuffle.append(float(_in_window(_l).mean()))
    _shuffle_iqr.append(float(np.percentile(_l, 75) - np.percentile(_l, 25)))
_cur_lag = takeoff_lag[takeoff_lag["date"] >= CURRENT_START]

# Departures by month, next stop, and onward stops
def _name_airport(code: str) -> str:
    return AIRPORT_NAMES.get(code[1:] if isinstance(code, str) and code.startswith("K") else code, code)

AIRPORT_NAMES = {"AEX": "Alexandria, La.", "YNG": "Youngstown, Ohio", "MKE": "Milwaukee", "CAK": "Akron-Canton, Ohio", "MIA": "Miami", "OKC": "Oklahoma City",
                 "DRT": "Del Rio, Texas", "LRD": "Laredo, Texas", "HYI": "San Marcos, Texas", "MEM": "Memphis", "LNK": "Lincoln, Neb.", "HRL": "Harlingen, Texas",
                 "GRK": "Killeen, Texas", "SAT": "San Antonio, Texas", "IND": "Indianapolis", "DEN": "Denver", "ELP": "El Paso, Texas", "BUF": "Buffalo"}
_dm = departures.assign(month=departures["takeoff_et"].dt.strftime("%Y-%m"))
departures_by_month = (_dm.groupby("month").agg(departures=("leg", "size"), days_with_departure=("date", "nunique"),
                                                to_alexandria=("to_airport", lambda x: int(x.eq("KAEX").sum())), to_harlingen=("to_airport", lambda x: int(x.eq("KHRL").sum())))
                       .assign(to_other=lambda d: d["departures"] - d["to_alexandria"] - d["to_harlingen"]).reset_index())
OUTPUT_TABLES["willow_run_flight_chain_departures_by_month"] = departures_by_month
_onward = []
for _chain, _g in chain_legs.sort_values(["chain", "leg"]).groupby("chain"):
    _g = _g.reset_index(drop=True)
    for _i, _r in _g[_g["from_airport"].eq("KYIP")].iterrows():
        _onward.append(dict(first_stop=_r["to_airport"], next_stop=_g.loc[_i + 1, "to_airport"] if _i + 1 < len(_g) else ""))
onward_stops = pd.DataFrame(_onward).groupby(["first_stop", "next_stop"]).size().rename("departures").reset_index().sort_values("departures", ascending=False)
onward_stops["first_stop_name"] = onward_stops["first_stop"].map(_name_airport)
onward_stops["next_stop_name"] = onward_stops["next_stop"].map(lambda c: _name_airport(c) if c else "no further leg recorded")
OUTPUT_TABLES["willow_run_flight_chain_onward_stops"] = onward_stops[["first_stop", "first_stop_name", "next_stop", "next_stop_name", "departures"]]

# Agreement with the visit table and the flight extract
_ledger = pd.read_csv(io.StringIO(VISIT_LEDGER_CSV), parse_dates=["arrival_et", "departure_et"])
_ledger_dep = _ledger.dropna(subset=["departure_et"]).assign(date=lambda d: d["departure_et"].dt.normalize())
_m = _ledger_dep.merge(departures[["tail_number", "date", "takeoff_et"]], left_on=["tail", "date"], right_on=["tail_number", "date"])
_m["diff_min"] = (_m["takeoff_et"] - _m["departure_et"]).dt.total_seconds() / 60
_extract_days = set(segments["date"])
_hrl = departures[departures["to_airport"].eq("KHRL")]
_aex_dep = departures[departures["to_airport"].eq("KAEX")]
_aex_with_next = onward_stops[onward_stops["first_stop"].eq("KAEX") & onward_stops["next_stop"].ne("")]
_next_text = ", ".join(f"{_name_airport(r.next_stop)} ({r.departures})" for r in _aex_with_next.itertuples())
TAKE = dict(
    take_n=len(takeoff_lag), take_batch_total=len(_bo_day), take_with_dep=int(sum(_departures_per_day.get(d, 0) >= 1 for d in _bo_day.index)),
    lag_med=float(takeoff_lag["lag_hours"].median()), lag_q25=float(takeoff_lag["lag_hours"].quantile(.25)), lag_q75=float(takeoff_lag["lag_hours"].quantile(.75)),
    share_2_4=float(_in_window(takeoff_lag["lag_hours"]).mean()), shuffle_share=float(np.mean(_shuffle)), shuffle_p95=float(np.percentile(_shuffle, 95)),
    lag_iqr=float(takeoff_lag["lag_hours"].quantile(.75) - takeoff_lag["lag_hours"].quantile(.25)), shuffle_iqr=float(np.mean(_shuffle_iqr)), shuffle_iqr_p5=float(np.percentile(_shuffle_iqr, 5)),
    cur_lag_n=len(_cur_lag), cur_lag_med=float(_cur_lag["lag_hours"].median()), cur_takeoff=clock(float(_cur_lag["takeoff_hour"].median())),
    chain_first=departures["takeoff_et"].min(), chain_last=departures["takeoff_et"].max(), n_chains=int(chain_legs["chain"].nunique()), n_legs=len(chain_legs),
    n_dep=len(departures), n_dep_days_2026=int(departures.loc[departures["date"].dt.year == 2026, "date"].nunique()), n_extract_days=len(_extract_days),
    n_both_days=len(_extract_days & set(departures["date"])), n_ledger_dep=len(_m), n_ledger_within2=int((_m["diff_min"].abs() <= 2).sum()), ledger_diffs=", ".join(f"{x:.0f}" for x in sorted(_m.loc[_m["diff_min"].abs() > 2, "diff_min"].abs())), n_ledger_visits=len(_ledger),
    n_ledger_matched=int(_ledger.assign(date=_ledger["arrival_et"].dt.normalize()).merge(departures[["tail_number", "date"]].drop_duplicates(), left_on=["tail", "date"], right_on=["tail_number", "date"]).shape[0]),
    hrl_n=len(_hrl), hrl_first=_hrl["takeoff_et"].min(), hrl_last=_hrl["takeoff_et"].max(),
    hrl_days=_join_names(sorted(set(_hrl["takeoff_et"].dt.day_name() + "s"))), aex_dep=len(_aex_dep), n_aex_with_next=int(_aex_with_next["departures"].sum()), onward_text=_next_text,
    mke_dep=int(departures["to_airport"].eq("KMKE").sum()), n_unknown_tail=int(chain_legs.drop_duplicates("chain")["tail_number"].eq("unknown").sum()),
    sparse_months=", ".join(departures_by_month.loc[departures_by_month["days_with_departure"] < 5, "month"]),
)
_ex_by_month = segments.assign(month=segments["date"].dt.strftime("%Y-%m")).groupby("month")["date"].nunique()
TAKE["feb_ex"] = int(_ex_by_month.get("2026-02", 0)); TAKE["feb_file"] = int(departures_by_month.set_index("month")["days_with_departure"].get("2026-02", 0))
TAKE["oct_ex"] = int(_ex_by_month.get("2026-10", 0)); TAKE["oct_file"] = int(departures_by_month.set_index("month")["days_with_departure"].get("2026-10", 0))
globals().update(TAKE)

# %% [markdown] tags=["markdown-template:wr-takeoff"]
# #### When do the planes take off?
#
# **A group booked out of a Michigan facility is normally in the air from Willow Run about {lag_med:.1f} hours later.** Flight records from Habeas Flight Watch give the takeoff time of each departure they captured. On the {take_n} group days with exactly one departure from Willow Run, takeoff came a median {lag_med:.1f} hours after the day's median book-out, and on the middle half of days between {lag_q25:.1f} and {lag_q75:.1f} hours. That is a narrow range: takeoff times themselves vary much more from day to day, and pairing each day's book-out with a random other day's takeoff would spread the middle half over about {shuffle_iqr:.1f} hours instead of {lag_iqr:.1f}. So a later book-out means a later takeoff. Since {cur_start:%B %-d}, the typical takeoff on a group day was about {cur_takeoff} (Eastern time).
#
# The records cover {take_with_dep} of the {take_batch_total} group days, so this is the pattern on the days they show, not on every day.

# %%
markdown(render_markdown_template("wr-takeoff", dict(CUR, **TAKE), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-takeoff")

# %%
fig, ax = plt.subplots(figsize=(10, 4.8))
_bins = np.arange(0, 10.01, 0.5)
_cur_l, _old_l = _cur_lag["lag_hours"].clip(0, 9.99), takeoff_lag.loc[takeoff_lag["date"] < CURRENT_START, "lag_hours"].clip(0, 9.99)
ax.axvspan(2, 4, color=TEAL, alpha=0.08, lw=0)
ax.hist([_cur_l, _old_l], bins=list(_bins), stacked=True, color=[TEAL, GRAY], label=[f"{CURRENT_START:%B %-d} onward", f"Before {CURRENT_START:%B %-d}"], edgecolor="white")
ax.set_xlabel("Hours from the day's median book-out to takeoff from Willow Run")
ax.set_ylabel("Days with a group")
ax.set_title(f"Takeoff follows book-out by a median {TAKE['lag_med']:.1f} hours", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, -0.06, f"{TAKE['take_n']} days with 20 or more people booked out and exactly one departure from Willow Run in the flight records; a few days beyond 10 hours or below 0 are shown at the edges. Shaded: 2 to 4 hours.\nSources: ICE detention records (book-out, Eastern time); Habeas Flight Watch flight records (takeoff).", fontsize=8.5, color="#555")
figman.render(fig, "willow_run_takeoff_lag",
               alt_text="Histogram of the hours between the median book-out time on a group day and the takeoff time of the Willow Run flight that day, concentrated between three and four hours")

# %% [markdown] tags=["markdown-template:wr-when-history"]
# #### How this has changed
#
# The pattern above is the one since {cur_start:%B %-d}. Earlier it was different, and it is worth treating the two periods separately.
#
# | | Before {cur_start:%B %-d} | {cur_start:%B %-d} onward |
# | --- | ---: | ---: |
# | Days with a group of {batch_min}+ | {old_batch} of {old_days} | {cur_batch} of {cur_days} |
# | Group days per month | {old_per_month:.0f} | {cur_per_month:.0f} |
# | Typical size of a group | {old_size:.0f} | {cur_size:.0f} |
# | Wednesdays with a group | {old_wed:.0%} | {cur_wed:.0%} |
# | Share of people sent to Texas | {old_tx:.0%} | {cur_tx:.0%} |
# | Typical book-out time | {old_median} | {cur_median} |
#
# Sundays, Tuesdays and Thursdays were regular all year. Wednesdays were rare before April and regular from May. Groups have become smaller and more frequent, and Texas-bound groups, which left later in the morning, stopped appearing after April. The flight records agree: the {hrl_n} departures to Harlingen, Texas they show ({hrl_days} only) run from {hrl_first:%B %-d, %Y} to {hrl_last:%B %-d}, and none appear after that. North Lake supplied about three-quarters or more of the people in every month.

# %%
markdown(render_markdown_template("wr-when-history", dict(CUR, **TAKE, batch_min=BATCH_MIN), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-when-history")

# %% [markdown] tags=["markdown-template:wr-when-limits"]
# #### What to keep in mind
#
# - **Book-out is a record time.** It is when the detention record says the person left the facility. It is not an observation of a bus being loaded, and we do not know how those differ. Logging what observers see, with date, time and facility, would show how closely they match.
# - **These are past days.** The numbers say how often a group left in a given window, not that one will. The pattern changed within the year and may have changed again since early August.
# - **Counts are of records,** not of vehicles or people confirmed on a flight.

# %%
markdown(render_markdown_template("wr-when-limits", {}, notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-when-limits")

# %% [markdown]
# ## 4. Where do Willow Run ICE flight detainees go?

# %%
dest_table = (flight_moves.groupby(["to_state", "to_fac"]).size().rename("transfers").reset_index()
              .assign(facility=lambda d: d["to_fac"].map(facility_label), share=lambda d: d["transfers"] / d["transfers"].sum())
              .sort_values("transfers", ascending=False))
state_share = flight_moves["to_state"].value_counts(normalize=True)
OUTPUT_TABLES["willow_run_transfers_by_destination"] = dest_table.round(4)

# %% [markdown] tags=["markdown-template:wr-destination-summary"]
# **{la_pct:.0%} of the transfers on flight days went to Louisiana facilities, {ms_pct:.0%} to Mississippi and {tx_pct:.0%} to Texas.** The largest single destinations are {top1}, {top2} and {top3}. The flights themselves usually land at Alexandria, so the onward leg to other facilities is likely ground transport; the detention records show only the facilities, not the transport.
#
# The map draws the transfers as flows through Willow Run. Line widths are proportional to the number of transfers; they show movements between facilities, not flight paths.

# %%
top3 = dest_table["facility"].head(3).tolist()
markdown(render_markdown_template("wr-destination-summary", dict(
    la_pct=state_share.get("LA", 0), ms_pct=state_share.get("MS", 0), tx_pct=state_share.get("TX", 0),
    top1=top3[0], top2=top3[1], top3=top3[2],
), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-destination-summary")
fmt_table(dest_table.head(10)[["facility", "transfers", "share"]].assign(share=lambda d: (d["share"] * 100).round(1).astype(str) + "%"),
          title="Where people were booked next, top 10 destination facilities")

# %%
state_outlines = load_state_outlines(STATE_OUTLINES_PATH)

def facility_xy(code):
    row = facilities.loc[code]
    return project_point(row["longitude"], row["latitude"])

yip_xy = project_point(YIP_LAT_LON[1], YIP_LAT_LON[0])
origin_flow = flight_moves.groupby("from_fac").size()
dest_flow = flight_moves.groupby("to_fac").size()
max_flow = max(origin_flow.max(), dest_flow.max())
MAP_COLORS = {"LA": RED, "MS": "#e07a5f", "TX": "#edae49"}

fig = plt.figure(figsize=(14, 7.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.04)
ax = fig.add_subplot(gs[0])
axm = fig.add_subplot(gs[1])

# Main map: Michigan to the Gulf
draw_states(ax, state_outlines)
for code, n in dest_flow.items():
    if n < 25 or code not in facilities.index:
        continue
    xy = facility_xy(code)
    state = facilities.loc[code, "state"]
    pts = arc(yip_xy, xy, bend=-0.12)
    ax.plot(pts[:, 0], pts[:, 1], color=MAP_COLORS.get(state, GRAY), linewidth=0.8 + 9 * n / max_flow, alpha=0.55, solid_capstyle="round", zorder=3)
    ax.scatter(xy[0], xy[1], s=30 + 220 * n / max_flow, color=MAP_COLORS.get(state, GRAY), edgecolor="white", linewidth=0.8, zorder=5)
origin_flow = origin_flow[origin_flow >= 25]   # drop facilities with only a handful of transfers (e.g., one from Chippewa County)
for code, n in origin_flow.items():
    if code not in facilities.index:
        continue
    xy = facility_xy(code)
    pts = arc(xy, yip_xy, bend=0.25)
    ax.plot(pts[:, 0], pts[:, 1], color=TEAL, linewidth=0.8 + 9 * n / max_flow, alpha=0.5, solid_capstyle="round", zorder=3)
ax.scatter(yip_xy[0], yip_xy[1], marker="*", s=420, color=DARK, edgecolor="white", linewidth=1.2, zorder=7)

label_point(ax, yip_xy, "Willow Run\nAirport (YIP)", 14, 14, weight="bold")
label_point(ax, facility_xy("JENATLA"), "Louisiana facilities\n(Jena, Alexandria, Winn)", -14, -4, ha="right")
label_point(ax, facility_xy("ADAMSMS"), "Adams Co., MS", 14, -10)
label_point(ax, facility_xy("PIC"), "Port Isabel, TX", 12, 8)
label_point(ax, facility_xy("NRLKCMI"), "North Lake", -10, 8, ha="right")
mapped_codes = [c for c in list(origin_flow.index) + [c for c, n in dest_flow.items() if n >= 25] if c in facilities.index]
pts_all = np.array([facility_xy(c) for c in mapped_codes] + [yip_xy])
pad = 0.05
ax.set_xlim(pts_all[:, 0].min() - pad * 2.2, pts_all[:, 0].max() + pad * 1.6)
ax.set_ylim(pts_all[:, 1].min() - pad, pts_all[:, 1].max() + pad * 1.2)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("From Michigan facilities, through Willow Run, to the Gulf South", loc="left", fontweight="bold")

# Michigan close-up
draw_states(axm, state_outlines, only=("MI", "OH", "IN", "WI", "IL", "ON"))
mx, my = albers(np.array([-87.6, -82.0]), np.array([41.55, 44.7]))
for code, n in origin_flow.items():
    if code not in facilities.index or facilities.loc[code, "state"] != "MI":
        continue
    xy = facility_xy(code)
    pts = arc(xy, yip_xy, bend=0.25)
    axm.plot(pts[:, 0], pts[:, 1], color=TEAL, linewidth=0.8 + 9 * n / max_flow, alpha=0.5, solid_capstyle="round", zorder=3)
    axm.scatter(xy[0], xy[1], s=40 + 260 * n / max_flow, color=ORIGIN_COLORS.get(code, GRAY), edgecolor="white", linewidth=0.8, zorder=5)
    short = facility_label(code).split(" (")[0]
    label_point(axm, xy, f"{short}\n{int(n):,} transfers", 10 if code != "CALHOMI" else -10, {"NRLKCMI": 0, "CALHOMI": -14, "MONROMI": -20, "STCLAMI": 12}.get(code, 0), ha="left" if code != "CALHOMI" else "right", size=9)
axm.scatter(yip_xy[0], yip_xy[1], marker="*", s=420, color=DARK, edgecolor="white", linewidth=1.2, zorder=7)
label_point(axm, yip_xy, "Willow Run (YIP)", -12, 16, ha="right", weight="bold", size=9.5)
axm.set_xlim(mx[0], mx[1])
axm.set_ylim(my[0], my[1])
axm.set_aspect("equal")
axm.axis("off")
axm.set_title("Where the flights fill up: Michigan facilities", loc="left", fontweight="bold")
import textwrap
fig.canvas.draw()
ax.apply_aspect()
axm.apply_aspect()
caption_y = min(ax.get_position().y0, axm.get_position().y0) - 0.02
fig.text(0.01, caption_y, textwrap.fill(
    f"Line widths are proportional to the number of transfers on Willow Run flight days, {WINDOW_START:%b %-d} to {WINDOW_END:%b %-d, %Y}. "
    "Lines connect facilities through the airport; they do not show flight paths. Facilities with fewer than 25 transfers are not drawn. Sources: ICE detention stints; "
    "Human Rights First ICE Flight Monitor extract; ICE facility locations; Census cartographic boundary files (2023).", width=170),
    fontsize=8.5, color="#555", va="top")
figman.render(fig, "willow_run_pipeline_map",
               alt_text="Map of transfers from Michigan facilities through Willow Run Airport to detention facilities in Louisiana, Mississippi and Texas, with a Michigan close-up")

# %%
sankey_dest_top = dest_table.head(7)["to_fac"].tolist()
sankey_countries = ["Mexico", "Venezuela", "Guatemala", "Honduras"]
sk = flight_moves.copy()
sk["origin"] = sk["from_fac"].map(lambda c: facility_label(c).split(" (")[0] if c in ORIGIN_COLORS else "Other Michigan facilities")
sk["airport"] = "Willow Run Airport"
SANKEY_SHORT = {"JENADLA": "LaSalle, Jena (LA)", "LAWINCI": "Winn, Winnfield (LA)", "ADAMSMS": "Adams County (MS)", "PIC": "Port Isabel (TX)",
                "JKPCCLA": "Jackson Parish (LA)", "JENATLA": "Alexandria Staging (LA)", "PINEPLA": "Pine Prairie (LA)"}
sk["next_facility"] = sk["to_fac"].map(lambda c: SANKEY_SHORT.get(c, facility_label(c)) if c in sankey_dest_top else "Other facilities")
country = sk["departure_country"].fillna("").str.replace(", PEOPLES REPUBLIC OF", "", regex=False).str.title()
sk["outcome"] = np.where(sk["departed_date"].isna(), "No recorded departure", np.where(country.isin(sankey_countries), country, "Other countries"))
sankey_paths = sk.groupby(["origin", "airport", "next_facility", "outcome"]).size().rename("n").reset_index()
sankey_paths["color"] = sankey_paths["origin"]
sankey_colors = {facility_label(c).split(" (")[0]: col for c, col in ORIGIN_COLORS.items() if c != "other"}
sankey_colors["Other Michigan facilities"] = ORIGIN_COLORS["other"]
OUTPUT_TABLES["willow_run_sankey_paths"] = sankey_paths.drop(columns="color").sort_values("n", ascending=False)

# Does the next facility predict the destination country? Destination mix of each large facility's transfers.
big_facilities = sk[sk["next_facility"] != "Other facilities"].groupby("next_facility").filter(lambda g: len(g) >= 150)
facility_mix = pd.crosstab(big_facilities["next_facility"], big_facilities["outcome"], normalize="index")
mexico_share = facility_mix["Mexico"]
named_share = facility_mix[sankey_countries]
assert (named_share > 0).all().all(), "narrative says every large facility sends people to all four named countries"
OUTPUT_TABLES["willow_run_destination_mix_by_facility"] = facility_mix.round(4).reset_index()

# %% [markdown] tags=["markdown-template:wr-sankey-summary"]
# The diagram below follows the same {n_moves:,} transfers one step further, from the Michigan facility through Willow Run to the next facility and the recorded destination country. Ribbons keep the color of the Michigan facility they started from.
#
# Two things stand out. Every path runs through one node. And the routes cross: **people at every large next facility go on to many different countries.** Across the {n_big_facilities} largest next facilities, no single named country accounts for more than {max_single:.0%} of transfers, every one of them sends people to all four of the most common countries, and Mexico's share ranges from {mx_low:.0%} ({mx_low_name}) to {mx_high:.0%} ({mx_high_name}). The facility someone is sent to says little about where they end up, which is why the right half of the diagram is a tangle rather than a set of separate routes.
#
# The airport node is hatched because it is a date match, not a recorded fact about each person. The links on either side of it are person-level records.

# %%
markdown(render_markdown_template("wr-sankey-summary", dict(
    n_moves=len(flight_moves), n_big_facilities=len(mexico_share), max_single=named_share.to_numpy().max(),
    mx_low=mexico_share.min(), mx_low_name=mexico_share.idxmin().split(" (")[0], mx_high=mexico_share.max(), mx_high_name=mexico_share.idxmax().split(" (")[0],
), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-sankey-summary")

# %%
_sankey_fig = create_layered_sankey(
    sankey_paths, ["origin", "airport", "next_facility", "outcome"],
    ["Michigan facility", "Airport", "Next facility", "Recorded destination country"],
    color_col="color", colors=sankey_colors, color_order=list(sankey_colors),
    title=f"Following {len(flight_moves):,} transfers out of Michigan on Willow Run flight days, {WINDOW_START:%B} to early {WINDOW_END:%B %Y}",
    footnote="Ribbon color shows the Michigan facility each person left. The airport node is the date match (days with a listed Willow Run flight); the detention records do not show who boarded which plane. "
             "Destination country is the recorded value in the ICE data; 'No recorded departure' means no departure date yet.",
    tail_nodes={"next_facility": ["Other facilities"], "outcome": ["Other countries", "No recorded departure"], "origin": ["Other Michigan facilities"]},
    hatched_stage="airport",
)
assert _sankey_fig is not None, "No transfers to draw the Sankey diagram."
fig = _sankey_fig
figman.render(fig, "willow_run_pipeline_sankey",
               alt_text="Sankey diagram following transfers from Michigan facilities through Willow Run Airport to the next facility and the recorded destination country")

# %% [markdown] tags=["markdown-template:wr-onward"]
# #### Where the planes go next
#
# Habeas Flight Watch's flight records also show what happens after Michigan. Of {n_dep} departures from Willow Run they recorded, {aex_dep} went to Alexandria, {hrl_n} to Harlingen, Texas, and {mke_dep} to Milwaukee. For the {n_aex_with_next} Alexandria flights where the record shows the next leg, the plane then went on to {onward_text}.

# %%
markdown(render_markdown_template("wr-onward", TAKE, notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-onward")

# %% [markdown]
# ## 5. How quickly does the journey end?

# %%
dep = flight_moves.copy()
has_dep = dep["days_to_departure"].notna() & (dep["days_to_departure"] >= 0)
neg_dep = int((dep["days_to_departure"] < 0).sum())
days_dep = dep.loc[has_dep, "days_to_departure"]
country_counts = dep.loc[has_dep, "departure_country"].fillna("Unknown").str.replace(", PEOPLES REPUBLIC OF", "", regex=False).str.title().value_counts()
country_counts = country_counts.sort_index().sort_values(ascending=False, kind="stable")   # ties in alphabetical order, so reruns agree
OUTPUT_TABLES["willow_run_days_to_departure"] = (
    days_dep.clip(upper=30).value_counts().sort_index().rename_axis("days_after_leaving_michigan_capped_at_30").rename("transfers").reset_index())
OUTPUT_TABLES["willow_run_destination_countries"] = country_counts.rename_axis("country").rename("transfers").reset_index()
q25, q50, q75 = days_dep.quantile([0.25, 0.5, 0.75])

# %% [markdown] tags=["markdown-template:wr-speed-summary"]
# **{pct_departed:.0%} of the {n_moves:,} transfers on flight days are followed by a recorded departure from the United States, a median of {med:.0f} days after the person left Michigan** (half within {q25:.0f} to {q75:.0f} days; {within_week:.0%} within a week; {within_two_weeks:.0%} within two weeks). The most common recorded destination countries are {c1}, {c2}, {c3} and {c4}.
#
# A recorded departure means the ICE data carry a departure date for that stay; it is not necessarily a formal removal. The destination country is the country recorded in the ICE data's departure-country field, which we read as where the person was sent, not their citizenship. {n_no_dep:,} transfers have no recorded departure so far, which may reflect people still in custody, released, or the end of the data window.

# %%
markdown(render_markdown_template("wr-speed-summary", dict(
    pct_departed=has_dep.mean(), n_moves=len(dep), med=q50, q25=q25, q75=q75,
    within_week=(days_dep <= 7).sum() / len(dep), within_two_weeks=(days_dep <= 14).sum() / len(dep),
    c1=country_counts.index[0], c2=country_counts.index[1], c3=country_counts.index[2], c4=country_counts.index[3],
    n_no_dep=int((~has_dep).sum()),
), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-speed-summary")

# %%
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
cap = 30
dist = days_dep.clip(upper=cap).value_counts().sort_index().reindex(range(0, cap + 1), fill_value=0)
ax.bar(dist.index, dist.values / len(dep) * 100, color=TEAL, width=0.85)
ax.axvline(q50, color=RED, linewidth=2)
ax.text(q50 + 0.6, ax.get_ylim()[1] * 0.93, f"median: {q50:.0f} days", color=RED, fontweight="bold", va="top")
ax.set_xlabel(f"Days from leaving Michigan to recorded departure from the U.S. (capped at {cap})")
ax.set_ylabel("Share of transfers on flight days (%)")
ax.set_title("How fast the journey ends", loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
top_c = country_counts.head(8)[::-1]
ax2.barh(top_c.index, top_c.values, color=GRAY)
for yi, v in enumerate(top_c.values):
    ax2.text(v + max(top_c.values) * 0.01, yi, f"{v:,}", va="center", fontsize=10)
ax2.set_xlim(0, top_c.values.max() * 1.15)
ax2.set_title("Recorded destination country", loc="left", fontweight="bold")
ax2.spines[["top", "right"]].set_visible(False)
fig.text(0.01, -0.03, f"Source: ICE detention stints. {len(dep) - len(days_dep):,} of {len(dep):,} transfers on flight days have no recorded departure (or a departure dated before the transfer) and are not shown.",
         fontsize=9, color="#555")
figman.render(fig, "willow_run_days_to_departure",
               alt_text="Distribution of days from leaving Michigan to a recorded departure from the United States, and the most common recorded destination countries")

# %% [markdown]
# ## 6. How well do the flight and transfer data agree?

# %%
def match_stats(batch_min, max_gap, exclude_near=True):
    sel = moves_all[moves_all["gap_hours"] <= max_gap]
    if exclude_near:
        sel = sel[~sel["to_state"].isin(NEAR_STATES)]
    per_day = sel.groupby("move_date").size().reindex(calendar["date"]).fillna(0)
    big = per_day >= batch_min
    fl = calendar["flight_day"].to_numpy()
    n_big = int(big.sum())
    return dict(batch_min=batch_min, max_gap_hours=max_gap, excl_neighbor_states=exclude_near, batch_days=n_big,
                batch_days_with_flight=int((big.to_numpy() & fl).sum()),
                pct_batch_days_with_flight=round(float((big.to_numpy() & fl).sum() / n_big), 3) if n_big else np.nan,
                flight_days=int(fl.sum()))

robustness = pd.DataFrame([match_stats(b, g, e) for b in (10, 20, 40) for g in (6, 12, 24) for e in (True, False)])
OUTPUT_TABLES["willow_run_match_robustness"] = robustness
main = match_stats(BATCH_MIN, MAX_GAP_HOURS)
base_rate = calendar["flight_day"].mean()
small_days = calendar[~calendar["batch_day"]]
share_small = small_days["flight_day"].mean()
n_flight_no_batch = int((calendar["flight_day"] & ~calendar["batch_day"]).sum())
near_miss = int((calendar["flight_day"] & ~calendar["batch_day"] & (calendar["moves"] >= 15)).sum())
low_days = int((calendar["flight_day"] & (calendar["moves"] < 5)).sum())

# %% [markdown] tags=["markdown-template:wr-match-summary"]
# **{n_big_flight} of the {n_big} days on which {batch_min} or more people left Michigan for distant states ({pct_big:.0%}) had a listed Willow Run flight**, compared with {base:.0%} of all days and {small:.0%} of days with fewer people leaving. In the other direction, {pct_flight_big:.0%} of the {n_flight_days} flight days had a batch of {batch_min} or more.
#
# The {n_flight_no_batch} flight days without a batch of {batch_min} include {near_miss} with 15 to 19 people (just under the cutoff) and {low_days} with fewer than 5. The latter may be flights that mostly picked up people elsewhere (several chains begin in Buffalo, Harrisburg or Milwaukee), empty repositioning legs, or movements the detention records do not capture.
#
# The pattern holds across the cutoffs tested (a batch of 10, 20 or 40 people; a gap of 6, 12 or 24 hours; with and without neighboring states). The table below shows the share of batch days with a listed flight.

# %%
markdown(render_markdown_template("wr-match-summary", dict(
    n_big_flight=main["batch_days_with_flight"], n_big=main["batch_days"], batch_min=BATCH_MIN, pct_big=main["pct_batch_days_with_flight"],
    base=base_rate, small=share_small, pct_flight_big=main["batch_days_with_flight"] / main["flight_days"], n_flight_days=main["flight_days"],
    n_flight_no_batch=n_flight_no_batch, near_miss=near_miss, low_days=low_days,
), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-match-summary")
rob_view = (robustness[robustness["excl_neighbor_states"]]
            .pivot(index="batch_min", columns="max_gap_hours", values="pct_batch_days_with_flight")
            .mul(100).round(0).astype(int).astype(str).add("%"))
rob_view.index = [f"{b}+ people" for b in rob_view.index]
rob_view.columns = [f"{g}-hour gap" for g in rob_view.columns]
markdown("| Batch size | " + " | ".join(rob_view.columns) + " |\n| --- | " + " | ".join(["---:"] * len(rob_view.columns)) + " |\n" +
                 "\n".join(f"| {idx} | " + " | ".join(row) + " |" for idx, row in rob_view.iterrows()), "wr-match-robustness")

# %%
fig, ax = plt.subplots(figsize=(8.6, 4.6))
vals = [base_rate * 100, share_small * 100, main["pct_batch_days_with_flight"] * 100]
labels = ["Any day", f"Days with fewer than\n{BATCH_MIN} people leaving", f"Days with {BATCH_MIN}+\npeople leaving"]
bars = ax.bar(labels, vals, color=[GRAY, GRAY, TEAL], width=0.6)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontweight="bold", fontsize=12)
ax.set_ylim(0, 112)
ax.set_ylabel("Share of days with a listed Willow Run flight (%)")
ax.set_title("Large departures from Michigan detention nearly always fall on a flight day", loc="left", fontweight="bold", fontsize=11.5)
ax.spines[["top", "right"]].set_visible(False)
figman.render(fig, "willow_run_match_rate",
               alt_text="Share of days with a Willow Run flight for all days, days with few transfers, and days with 20 or more people leaving Michigan")

# %%
visits = pd.read_csv(io.StringIO(VISIT_LEDGER_CSV), parse_dates=["arrival_et", "departure_et"])
visits["arr_h"] = visits["arrival_et"].dt.hour + visits["arrival_et"].dt.minute / 60
visits["dep_h"] = visits["departure_et"].dt.hour + visits["departure_et"].dt.minute / 60
_is_crj = visits["faa_model"].eq("CL-600-2B19") & visits["tail"].str.endswith(("AW", "ZW"))
_alex_route = (visits["from_airport"].eq("AEX") | visits["to_airport"].eq("AEX")) & visits["weekday"].isin(["Sun", "Tue", "Wed", "Thu"])
visits["aircraft_group"] = np.select(
    [_is_crj | _alex_route, visits["registered_owner"].fillna("").str.contains("MARSHAL"), visits["faa_model"].fillna("").str.startswith(("737", "MD"))],
    ["Alexandria shuttle", "U.S. Marshals (JPATS) 737", "Other jet (737)"], default="Other (regional jet or turboprop)")
visits["same_day"] = visits["departure_et"].dt.normalize().eq(visits["arrival_et"].dt.normalize())

def _clk(h: float) -> str:
    return f"{int(h):d}:{int(round((h % 1) * 60)) % 60:02d}"

_sh = visits[visits["aircraft_group"].eq("Alexandria shuttle")]
_sh_ok = _sh[_sh["same_day"] & _sh["ground_hours"].between(0.25, 6)]       # drop 0-minute and unclosed records
shuttle_dates = _sh["visit_date"].nunique()
shuttle_tails = _sh["tail"].nunique()
shuttle_weekdays = ", ".join(w for w in ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"] if w in set(_sh["weekday"]))
_since_may = _sh.drop_duplicates("tail")["faa_registered"].ge(20260501)
owner_by_tail = _sh.drop_duplicates("tail").assign(owner=lambda d: d["registered_owner"].str.replace(r" (INC|LLC|NA|AIRLINES LLC)$", "", regex=True).str.title())
fleet_table = (owner_by_tail.groupby("owner").agg(tails=("tail", "nunique"), registered_since_may_2026=("faa_registered", lambda x: int((x >= 20260501).sum())))
               .reset_index().rename(columns={"owner": "registered_owner"}).sort_values("tails", ascending=False))
_visits_by_tail = _sh.groupby("tail").size()
OUTPUT_TABLES["willow_run_aircraft_visits"] = visits.drop(columns=["observed_people_estimate", "notes", "arr_h", "dep_h", "same_day"]).assign(
    arrival_et=lambda d: d["arrival_et"].dt.strftime("%Y-%m-%d %H:%M"), departure_et=lambda d: d["departure_et"].dt.strftime("%Y-%m-%d %H:%M"))
OUTPUT_TABLES["willow_run_shuttle_fleet"] = fleet_table
_other = visits[~visits.index.isin(_sh.index)]
AIRPORT_NAMES = {"AEX": "Alexandria, La.", "YNG": "Youngstown, Ohio", "MKE": "Milwaukee", "CAK": "Akron-Canton, Ohio", "MIA": "Miami", "OKC": "Oklahoma City",
                 "DRT": "Del Rio, Texas", "LRD": "Laredo, Texas", "HYI": "San Marcos, Texas", "MEM": "Memphis", "LNK": "Lincoln, Neb."}
_weekday_order = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
_wd = _sh_ok.groupby("weekday").agg(visits=("arr_h", "size"), median_arrival=("arr_h", "median"), median_departure=("dep_h", "median"),
                                    median_minutes_on_ground=("ground_hours", lambda x: x.median() * 60), earliest_arrival=("arr_h", "min")).reindex(
    [d for d in _weekday_order if d in set(_sh_ok["weekday"])]).reset_index()
for _col in ("median_arrival", "median_departure", "earliest_arrival"):
    _wd[_col] = _wd[_col].map(_clk)
_wd["median_minutes_on_ground"] = _wd["median_minutes_on_ground"].round().astype(int)
OUTPUT_TABLES["willow_run_shuttle_by_weekday"] = _wd
_wd_names = {"Sun": "Sunday", "Tue": "Tuesday", "Wed": "Wednesday", "Thu": "Thursday"}
weekday_table_md = "| Day | Median landing | Median departure | Minutes on the ground | Earliest landing | Visits timed |\n| --- | --- | --- | --- | --- | --- |\n" + "\n".join(
    f"| {_wd_names.get(r.weekday, r.weekday)} | {r.median_arrival} a.m. | {r.median_departure} | {r.median_minutes_on_ground} | {r.earliest_arrival} a.m. | {r.visits} |" for r in _wd.itertuples())
_routes = []
for _w in _weekday_order:
    _g = _sh[_sh["weekday"].eq(_w)]
    if len(_g):
        _routes += [dict(weekday=_w, direction="Arrived from", airport=a, visits=int(n)) for a, n in _g["from_airport"].fillna("not recorded").value_counts().items()]
        _routes += [dict(weekday=_w, direction="Left for", airport=a, visits=int(n)) for a, n in _g["to_airport"].fillna("not recorded").value_counts().items()]
shuttle_routes = pd.DataFrame(_routes)
shuttle_routes["airport_name"] = shuttle_routes["airport"].map(AIRPORT_NAMES).fillna(shuttle_routes["airport"])
OUTPUT_TABLES["willow_run_shuttle_routes"] = shuttle_routes[["weekday", "direction", "airport", "airport_name", "visits"]]

def _from_text(day: str) -> str:
    g = _sh[_sh["weekday"].eq(day)]["from_airport"].fillna("not recorded").value_counts()
    return ", ".join(f"{AIRPORT_NAMES.get(a, a)} ({n})" for a, n in g.items())

_since = _sh.drop_duplicates("tail")
_since_may_tails = _since[_since["faa_registered"].ge(20260501)]
_yrs = pd.to_numeric(_since["faa_year_built"], errors="coerce").dropna()
_reg = pd.to_datetime(_since_may_tails["faa_registered"].astype(str), format="%Y%m%d")
_berry = visits[visits["registered_owner"].fillna("").str.contains("BERRY")]
_berry_airports = sorted({a for a in pd.concat([_berry["from_airport"], _berry["to_airport"]]).dropna() if a not in ("na",)})
ARC = dict(
    n_visits=len(visits), first=visits["arrival_et"].min(), last=visits["arrival_et"].max(),
    shuttle_visits=len(_sh), shuttle_dates=shuttle_dates, shuttle_tails=shuttle_tails, shuttle_weekdays=shuttle_weekdays,
    arr_med=_clk(_sh_ok["arr_h"].median()), dep_med=_clk(_sh_ok["dep_h"].median()), ground_min=int(round(_sh_ok["ground_hours"].median() * 60)),
    arr_q1=_clk(_sh_ok["arr_h"].quantile(.25)), arr_q3=_clk(_sh_ok["arr_h"].quantile(.75)),
    dep_q1=_clk(_sh_ok["dep_h"].quantile(.25)), dep_q3=_clk(_sh_ok["dep_h"].quantile(.75)),
    n_timed=len(_sh_ok), n_since_may=int(_since_may.sum()),
    max_tail_visits=int(_visits_by_tail.max()), one_visit_tails=int((_visits_by_tail == 1).sum()),
    n_other=len(_other), n_jpats=int(visits["aircraft_group"].eq("U.S. Marshals (JPATS) 737").sum()),
    n_737=int(visits["aircraft_group"].eq("Other jet (737)").sum()),
    n_long=int((_other["ground_hours"] > 6).sum()), seats=int(_sh["faa_seats"].mode().iloc[0]), n_crj=int(_sh["faa_model"].eq("CL-600-2B19").sum()), book_out=CUR["cur_median"],
    jet_days=", ".join(w for w in ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"] if w in set(visits.loc[visits["aircraft_group"].eq("Other jet (737)"), "weekday"])),
    weekday_table=weekday_table_md, sun_from=_from_text("Sun"), tue_from=_from_text("Tue"), wed_aex=int(_sh[_sh["weekday"].eq("Wed")]["from_airport"].eq("AEX").sum()), wed_n=int(_sh["weekday"].eq("Wed").sum()),
    thu_aex=int(_sh[_sh["weekday"].eq("Thu")]["from_airport"].eq("AEX").sum()), thu_n=int(_sh["weekday"].eq("Thu").sum()),
    reg_first=f"{_reg.min():%B %-d}", reg_last=f"{_reg.max():%B %-d}", n_csi=int(_since_may_tails["registered_owner"].str.contains("CSI").sum()),
    n_bank=int(_since_may_tails["registered_owner"].str.contains("UMB").sum()), n_aw=int(_since["registered_owner"].str.contains("AIR WISCONSIN").sum()),
    med_year=int(_yrs.median()), min_year=int(_yrs.min()), max_year=int(_yrs.max()), n_year=len(_yrs),
    berry_visits=len(_berry), berry_long=int((_berry["ground_hours"] > 6).sum()), berry_tails=_berry["tail"].nunique(), berry_seats=int(_berry["faa_seats"].iloc[0]) if len(_berry) else 0,
    berry_places=", ".join(AIRPORT_NAMES.get(a, a) for a in _berry_airports), berry_max_hours=int(round(_berry["ground_hours"].max())) if len(_berry) else 0,
    cur_after_may=CUR["cur_start"].strftime("%B %-d"),
    n_not_seen=int(visits["adsb_tail_seen"].eq("no").sum()), n_checked=int(visits["adsb_tail_seen"].ne("not checked").sum()),
)
_seg_b, _seg_a = segments[segments["date"] <= WINDOW_END], segments[segments["date"] > WINDOW_END]
_wk = lambda x, start, end: x["flights"].sum() / (((end - start).days + 1) / 7)
_wk_b, _wk_a = _wk(_seg_b, _seg_b["date"].min(), WINDOW_END), _wk(_seg_a, WINDOW_END + pd.Timedelta(days=1), _seg_a["date"].max())
_four = ["Sunday", "Tuesday", "Wednesday", "Thursday"]
_fri = lambda x: int(x.loc[x["date"].dt.day_name().eq("Friday"), "flights"].sum())
_hrl_seg = lambda x: int(x.loc[x["next_city"].eq("Harlingen, TX"), "flights"].sum())
_b_lab, _a_lab = f"{_seg_b['date'].min():%b %-d} to {WINDOW_END:%b %-d}", f"{WINDOW_END + pd.Timedelta(days=1):%b %-d} to {_seg_a['date'].max():%b %-d}"
since_table_md = (f"| | {_b_lab} | {_a_lab} |\n| --- | ---: | ---: |\n"
                  f"| Flights from Willow Run (extract) | {int(_seg_b['flights'].sum())} | {int(_seg_a['flights'].sum())} |\n"
                  f"| Flights per week | {_wk_b:.1f} | {_wk_a:.1f} |\n"
                  f"| On a Sunday, Tuesday, Wednesday or Thursday | {_seg_b['date'].dt.day_name().isin(_four).mean():.0%} | {_seg_a['date'].dt.day_name().isin(_four).mean():.0%} |\n"
                  f"| On a Friday | {_fri(_seg_b)} | {_fri(_seg_a)} |\n"
                  f"| To Harlingen, Texas | {_hrl_seg(_seg_b)} | {_hrl_seg(_seg_a)} |")
_dep_after = departures[(departures["date"] > WINDOW_END) & departures["to_airport"].eq("KAEX")]
_dep_text = _join_names([f"{_d}s about {clock(float(_g['takeoff_hour'].median()))} ({len(_g)} days)" for _d, _g in
                         ((d, _dep_after[_dep_after["takeoff_et"].dt.day_name().eq(d)]) for d in _four) if len(_g) >= 2])
_other_cities = ", ".join(sorted(set(_seg_a["next_city"]) - {"Alexandria, LA"}))
_n_other = int(_seg_a.loc[~_seg_a["next_city"].eq("Alexandria, LA"), "flights"].sum())
ARC.update(since_table=since_table_md, since_takeoffs=_dep_text, n_after_dep=int((departures["date"] > WINDOW_END).sum()), n_after_flights=int(_seg_a["flights"].sum()),
           after_first=WINDOW_END + pd.Timedelta(days=1), after_last=_seg_a["date"].max(), other_cities=_other_cities, n_other_flights=_n_other)

# %% [markdown] tags=["markdown-template:wr-aircraft"]
# ## 7. What do the later flight data show?
#
# The detention records end in early August, so after that we can see only the flights. Flight lists and aircraft records run through November and December, and they show what stayed the same and what changed.
#
# ### Since August
#
# {since_table}
#
# Flights are more frequent, they still fall almost entirely on Sundays, Tuesdays, Wednesdays and Thursdays, and the flights to Harlingen have stopped. Besides Alexandria, the next cities since August were {other_cities} ({n_other_flights} flights in all). Takeoffs for Alexandria in the flight records were typically at these times: {since_takeoffs}. They show {n_after_dep} departures from Willow Run in this period, against {n_after_flights} flights in the extract, so they are a partial picture. We cannot say who was moved on these later flights, and any watch plan should be checked against what observers see.
#
# ### A regular shuttle
#
# For October 1 to December 20 we have a record of each aircraft that landed at Willow Run: the tail number, landing and departure times, and the airports before and after. It combines the Habeas Flight Watch tracker and the CSC ICE Watch observers' log, checked against ADS-B data and the FAA aircraft registry. It lists **{n_visits} visits**.
#
# **{shuttle_visits} of those visits, on {shuttle_dates} different days, were a regular service to and from Alexandria, Louisiana**, mostly Bombardier CRJ-200 jets with {seats} seats. It lands on {shuttle_weekdays} only. A typical visit begins with a landing at about **{arr_med} a.m.** and leaves about **{ground_min} minutes later, near {dep_med} a.m.** The time moves with the day (Eastern time):
#
# {weekday_table}
#
# This fits Section 3.1, where the typical book-out from Michigan facilities on a group day was about {book_out}, roughly three hours before the shuttle's usual departure.
#
# **The planes do not all come straight from Alexandria.** On Sundays they arrived from {sun_from}; on Tuesdays from {tue_from}; on Wednesdays and Thursdays almost always from Alexandria ({wed_aex} of {wed_n} and {thu_aex} of {thu_n}). After Michigan, nearly every flight went on to Alexandria.
#
# ### Not only the shuttle
#
# {n_other} visits were by other aircraft: {n_737} visits by 737s (on {jet_days}), {n_jpats} visits by a U.S. Marshals Service (JPATS) 737 that flew in from Oklahoma City, and {n_long} stays of more than six hours. {berry_long} of the {n_long} long stays are by one {berry_seats}-seat Berry Aviation turboprop (N584SW) that links Texas border towns with other cities (seen at {berry_places}), staying as long as {berry_max_hours} hours. These do not follow the shuttle's schedule, so a plan built only on the weekday pattern would miss them.
# %%
markdown(render_markdown_template("wr-aircraft", ARC, notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-aircraft")

# %%
_plot = visits[visits["same_day"] & visits["ground_hours"].gt(0) & visits["ground_hours"].le(8)].copy()
_plot["day"] = _plot["arrival_et"].dt.normalize()
_days = list(pd.date_range(visits["arrival_et"].min().normalize(), visits["arrival_et"].max().normalize()))
_ypos = {d: i for i, d in enumerate(_days)}
_group_colors = {"Alexandria shuttle": TEAL, "U.S. Marshals (JPATS) 737": "#edae49", "Other jet (737)": RED, "Other (regional jet or turboprop)": GRAY}
fig, ax = plt.subplots(figsize=(11, 8.5))
for _, r in _plot.iterrows():
    ax.plot([r["arr_h"], r["dep_h"]], [_ypos[r["day"]]] * 2, color=_group_colors[r["aircraft_group"]], lw=5, solid_capstyle="butt", alpha=.9)
for g, c in _group_colors.items():
    ax.plot([], [], color=c, lw=5, label=g)
ax.set_yticks(range(0, len(_days), 7), [_days[i].strftime("%b %-d") for i in range(0, len(_days), 7)])
ax.invert_yaxis()
ax.set_xlim(6, 20)
ax.set_xticks(range(6, 21, 2), [f"{h % 12 or 12} {'a.m.' if h < 12 else 'p.m.'}" for h in range(6, 21, 2)])
ax.set_xlabel("Time on the ground at Willow Run (Eastern)")
ax.set_title("Aircraft on the ground at Willow Run, Oct. 1 to Dec. 20, 2026", loc="left", fontweight="bold")
ax.grid(axis="x", color="#e6e6e6")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, -0.06, "Each bar is one visit of up to 8 hours that began and ended on the same day; several can share a day.\nSources: Habeas Flight Watch (Nov. 22 onward), CSC ICE Watch observer log (earlier), checked against ADS-B. Longer stays are in the data sheet.", fontsize=8.5, color="#555")
figman.render(fig, "willow_run_aircraft_visits",
               alt_text="Timeline of aircraft visits to Willow Run from October to December 2026, one bar per visit across the day, showing the regular morning Alexandria shuttle and a few irregular visits by other aircraft")

# %%
_cs = departures["call_sign"].fillna("").str.extract(r"^([A-Za-z]+)")[0].fillna("")
_fam = np.where(_cs.eq("TYSON"), "tyson", np.where(_cs.eq("AWI"), "awi", "other"))
_op = (departures.assign(month=departures["takeoff_et"].dt.strftime("%Y-%m"), family=_fam).groupby(["month", "family"]).size().unstack(fill_value=0)
       .reindex(columns=["tyson", "awi", "other"], fill_value=0).reset_index())
_op.columns.name = None
OUTPUT_TABLES["willow_run_departures_by_call_sign"] = _op.rename(columns={"tyson": "tyson_call_sign", "awi": "awi_call_sign", "other": "other_call_signs"})
_is_before = (departures["takeoff_et"] < CURRENT_START).to_numpy()
_is_tyson, _is_awi = _fam == "tyson", _fam == "awi"
_ty_dates = departures.loc[_is_tyson, "takeoff_et"]
_fleet_md = "| Registered owner | Shuttle tails | Registered since May 1, 2026 |\n| --- | ---: | ---: |\n" + "\n".join(
    f"| {r.registered_owner.replace('Csi', 'CSI').replace('Umb Bank Na Trustee', 'UMB Bank (trustee)')} | {r.tails} | {r.registered_since_may_2026} |" for r in fleet_table.itertuples())
OP = dict(
    n_dep_before=int(_is_before.sum()), n_dep_after=int((~_is_before).sum()), tyson_before=int((_is_tyson & _is_before).sum()), tyson_after=int((_is_tyson & ~_is_before).sum()),
    tyson_last_regular=_ty_dates[_ty_dates < CURRENT_START].max(), tyson_first=_ty_dates.min(), tyson_last=_ty_dates.max(),
    awi_first=departures.loc[_is_awi, "takeoff_et"].min(), awi_after=int((_is_awi & ~_is_before).sum()), fleet_table=_fleet_md,
)
OP["awi_after_share"] = OP["awi_after"] / OP["n_dep_after"]
OP["tyson_before_share"] = OP["tyson_before"] / OP["n_dep_before"]

# %% [markdown] tags=["markdown-template:wr-operators"]
# ### Who flew, and who owns the planes
#
# **The flying changed hands in the spring.** From {tyson_first:%B %Y} to April, {tyson_before} of the {n_dep_before} departures from Willow Run in the flight records ({tyson_before_share:.0%}) used the call sign TYSON. They include flights by an Eastern Air Express Boeing 737. After April the call sign appears on only {tyson_after} departures, the last on {tyson_last:%B %-d}. Regional jets using the call sign AWI, Air Wisconsin's, first appear in {awi_first:%B %Y} and make up {awi_after_share:.0%} of the {n_dep_after} departures since {cur_start:%B %-d}.
# %%
markdown(render_markdown_template("wr-operators", dict(CUR, **OP), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-operators")

# %%
_months = pd.to_datetime(_op["month"] + "-01")
fig, ax = plt.subplots(figsize=(10, 4.8))
_bottom = np.zeros(len(_op))
for _col, _color, _label in (("tyson", "#edae49", "TYSON call sign (includes Eastern Air Express 737s)"), ("awi", TEAL, "AWI call sign (Air Wisconsin)"), ("other", GRAY, "Other call signs")):
    ax.bar(range(len(_op)), _op[_col], bottom=_bottom, color=_color, label=_label, edgecolor="white")
    _bottom += _op[_col].to_numpy()
_x_may = int(np.flatnonzero(_op["month"].to_numpy() == f"{CURRENT_START:%Y-%m}")[0])
ax.set_ylim(0, _bottom.max() * 1.45)
ax.axvline(_x_may - 0.5, color="#555", lw=1, ls="--")
ax.text(_x_may - 0.45, _bottom.max() * 1.02, f"{CURRENT_START:%B %-d}", fontsize=9, color="#555", va="bottom")
ax.set_xticks(range(len(_op)), [f"{m:%b}\n{m:%Y}" if (i == 0 or m.month == 1) else f"{m:%b}" for i, m in enumerate(_months)])
ax.set_ylabel("Departures from Willow Run in the flight records")
ax.set_title("The call sign on Willow Run departures changed in spring 2026", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, -0.06, "Departures from Willow Run in the Habeas Flight Watch flight-chain file, which is incomplete in some months (see the Data and Methods Guide). Call signs are as listed in the file.\nSource: Habeas Flight Watch manual data dump, Dec. 22, 2026.", fontsize=8.5, color="#555")
figman.render(fig, "willow_run_operators",
               alt_text="Stacked bars of monthly departures from Willow Run by call sign: TYSON from November 2025 to March 2026, then AWI from March 2026 onward")

# %% [markdown] tags=["markdown-template:wr-owners"]
# **The planes themselves are old, and most changed owners.** Of the {shuttle_tails} shuttle tail numbers seen from October to December, {n_since_may} were registered to new owners between {reg_first} and {reg_last}, 2026, within days of {cur_after_may}, when the pattern in Section 3.1 changed. {n_csi} went to CSI Aviation, a company in Killeen, Texas that holds ICE's charter-flight contracts (a May 2025 letter from House Homeland Security Committee Democrats says ICE has spent over $1 billion on them), and {n_bank} to a Utah bank trustee. The airframes are old: among the {n_year} with a year recorded, the median was built in {med_year} (range {min_year} to {max_year}). The AWI call sign appeared two months before these registrations, and we do not know whether the two are related.
#
# {fleet_table}
# %%
markdown(render_markdown_template("wr-owners", dict(ARC, **OP), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-owners")

# %% [markdown] tags=["markdown-template:wr-aircraft-limits"]
# ### What to keep in mind
#
# - **After early August we cannot see who was moved or how many,** because the detention records end then. The flight and aircraft records show when and where planes went, not who was on them.
# - **These are aircraft, not passengers.** The records do not say who was on board or which visits carried detainees.
# - **The aircraft records cover October to December and the detention records January to August,** so the comparison with book-out times is a consistency check, not a measurement of any one trip.
# - **A registered owner is not necessarily the operator,** and the window is under three months, so these patterns may not hold in other months.
#
# The Data and Methods Guide describes how the records were combined and checked, and what we tried before them.
# %%
markdown(render_markdown_template("wr-aircraft-limits", ARC, notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-aircraft-limits")

# %%
MEETING = pd.Timestamp("2026-01-21")
_fd = flights_daily.assign(month=flights_daily["date"].dt.to_period("M"))
_by_month = _fd.groupby("month").agg(flight_days=("flights", lambda x: int((x > 0).sum())), flights=("flights", "sum")).reset_index()
_by_month["label"] = _by_month["month"].dt.strftime("%B")
_after_m = flights_daily[flights_daily["date"] > MEETING]
_weeks = ((_after_m["date"].max() - MEETING).days) / 7
S8 = dict(
    meeting=MEETING, ex_last=flights_daily["date"].max(), after_flights=int(_after_m["flights"].sum()), after_days=int((_after_m["flights"] > 0).sum()), after_per_week=float(_after_m["flights"].sum() / _weeks),
    month_table="| Month (2026) | Days with a flight | Flights |\n| --- | ---: | ---: |\n" + "\n".join(f"| {r.label} | {r.flight_days} | {int(r.flights)} |" for r in _by_month.itertuples()),
)

# %% [markdown] tags=["markdown-template:wr-airport"]
# ## 8. What part does Willow Run play?
#
# Willow Run is one stop in a chain that runs from Michigan's detention facilities to Alexandria, Louisiana and beyond. The records show what the airport does in that chain: a plane lands mid-morning, waits about an hour, and leaves.
#
# | Step | What the records show |
# | --- | --- |
# | Michigan facility | On a group day, people are booked out at about {book_out} (Section 3.1). |
# | Willow Run Airport | The shuttle lands at about {arr_med} a.m. and leaves about {ground_min} minutes later (Section 7). The airport is run by the Wayne County Airport Authority. |
# | Takeoff | About {lag_med:.1f} hours after the day's median book-out, usually around {cur_takeoff} (Section 3.1). |
# | The aircraft | Mostly 55-seat CRJ-200 jets, registered to Air Wisconsin, CSI Aviation or a bank trustee (Section 7). |
# | Next stop | Alexandria, Louisiana for {aex_dep} of the {n_dep} departures in the flight records (Section 4). |
#
# ### The airport's position
#
# At the Wayne County Airport Authority board meeting on {meeting:%B %-d, %Y}, people asked the board to halt ICE flights from Willow Run. The authority's chief executive officer, Chad Newton, said that the authority "does not have any involvement in the agreements between airlines" and federal agencies such as ICE, provided those agreements meet legal and safety requirements ([Michigan Advance, January 22, 2026](https://www.yahoo.com/news/articles/advocates-demand-wayne-county-airport-120041393.html)).
#
# ### What happened after that meeting
#
# The flights did not stop. The flight extract shows **{after_flights} flights from Willow Run on {after_days} days between the meeting and {ex_last:%B %-d}**, about {after_per_week:.1f} a week:
#
# {month_table}
#
# Planes, owners and call signs changed during this time (Section 7), and the schedule did not.
# %%
markdown(render_markdown_template("wr-airport", dict(CUR, **TAKE, **ARC, **S8), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-airport")

# %% [markdown] tags=["markdown-template:wr-limits"]
# ## What this does and does not show
#
# - **Dates, not passengers.** The match is by day. It shows that large transfers out of Michigan coincide with listed flights; it does not identify who was on which plane. Several flights can leave on one day, and a transfer date is the facility book-out, not the takeoff.
# - **Segments, not people.** The flight extract counts outbound segments in chains the Human Rights First Monitor classified as domestic transfers. Federal passenger statistics (BTS T-100, from a preliminary check of route pages) report at least 5,902 outbound passenger segments on four routes from January to July 2026. That is more than the transfers counted here, which fits flights that also pick up people outside Michigan; it is not a count of unique people.
# - **Undercounting.** Transfers require a linked person identifier and a recorded next facility within 12 hours. People without identifiers, or whose next book-in is recorded later, are missed.
#

# %%
markdown(render_markdown_template("wr-limits", {}, notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH), "wr-limits")

# %% [markdown] tags=["report_internal"]
# ## Internal: Exports
#
# Data sheets are written as tab-separated files next to the figures. All outputs are aggregates; no person-level rows are exported.

# %%
for name, frame in OUTPUT_TABLES.items():
    path = ANALYSIS_DIR / f"{name}.tsv"
    frame.to_csv(path, sep="\t", index=False)
    print(f"{path.name}: {len(frame):,} rows")

# %% [markdown] tags=["report_internal"]
# # Internal: Data and Methods Guide
#
# The cells below assemble `Willow_Run_Pipeline_Data_and_Methods_Guide` (Markdown and Word) from tagged Markdown cells (`data-guide:<name>`), in the same way as the other reports' guides. Column definitions are written once in `TABLE_DOCS` and checked against the exported tables so that they cannot drift.

# %%
import shutil

NEAR_STATES_TEXT = "Ohio, Indiana, Illinois and Wisconsin"
FLIGHT_EXTRACT_FIRST = flights_daily["date"].min()
FLIGHT_EXTRACT_LAST = flights_daily["date"].max()
LAST_SEGMENT_DATE = segments["date"].max()
N_TWO_FLIGHT_DATES = int((segments.groupby("date")["flights"].sum() > 1).sum())
N_TRANSFERS_24H = len(moves_all)
N_TRANSFERS_MAIN = len(moves)
N_TRANSFERS_ON_FLIGHT_DAYS = len(flight_moves)
N_PEOPLE_ON_FLIGHT_DAYS = flight_moves["uid"].nunique()
SOURCE_INPUTS_DIR = ANALYSIS_DIR / "source_inputs"
SOURCE_INPUTS_DIR.mkdir(exist_ok=True)
for _path in (YIP_DAILY_PATH, YIP_SEGMENTS_PATH, LEDGER_HABEAS_PATH, LEDGER_LOG_PATH, LEDGER_ADSB_PATH, LEDGER_ADSB_NOTICE_PATH, LEDGER_FAA_PATH, LEDGER_OVERRIDES_PATH, FLIGHT_CHAINS_PATH):
    shutil.copy2(_path, SOURCE_INPUTS_DIR / _path.name)
print(f"Copied the Willow Run flight inputs to {SOURCE_INPUTS_DIR}")

TABLE_DOCS = {
    "willow_run_flights_by_month": (
        "Outbound Willow Run flight segments per month, by next stop (Question 1).",
        {"month": "Calendar month (YYYY-MM).",
         "outbound_transfer_flights": "Outbound segments from Willow Run that month in flight chains classified as domestic transfers.",
         "to_alexandria_la": "Segments whose next displayed stop is Alexandria, Louisiana.",
         "to_harlingen_tx": "Segments whose next displayed stop is Harlingen, Texas.",
         "to_other_destinations": "Segments whose next displayed stop is any other city."}),
    "willow_run_flights_by_weekday": (
        "Number of dates with at least one outbound segment, by weekday, January through November 2026 (Question 1).",
        {"weekday": "Day of the week.", "flight_days": "Dates in the flight extract with at least one outbound segment on that weekday."}),
    "willow_run_aircraft_visits": (
        "One row per aircraft visit to Willow Run from October 1 to December 20, 2026 (Question 7).",
        {"visit_date": "Date of arrival (Eastern).", "weekday": "Day of the week.", "tail": "Aircraft registration (tail number).",
         "arrival_et": "Arrival time, Eastern.", "departure_et": "Departure time, Eastern; empty if not recorded.", "ground_hours": "Hours between arrival and departure.",
         "from_airport": "Airport before the visit (IATA code).", "to_airport": "Airport after the visit; `na` if not recorded.",
         "source": "`Habeas Flight Watch` (November 22 onward) or `Observer log` (earlier).",
         "faa_model": "Aircraft model in the FAA registry.", "faa_seats": "Seats listed in the FAA registry for the model.", "faa_year_built": "Year of manufacture in the FAA registry; empty if not recorded.",
         "registered_owner": "Registered owner in the FAA registry snapshot (often a lessor or trustee, not the operator).", "faa_registered": "Registration date (YYYYMMDD).",
         "aircraft_type_habeas": "Aircraft type shown by Habeas Flight Watch, when shown.", "operator_habeas": "Operator shown by Habeas Flight Watch, when shown.",
         "call_sign_in": "Arrival call sign, when shown.", "call_sign_out": "Departure call sign, when shown.",
         "adsb_tail_seen": "`yes` or `no` if the tail was found on the ground at the field that day in ADS-B data; `not checked` otherwise.",
         "adsb_minus_record_arrival_min": "ADS-B first ground time minus the record's arrival, in minutes.", "adsb_minus_record_departure_min": "ADS-B last ground time minus the record's departure, in minutes.",
         "aircraft_group": "Alexandria shuttle (a CRJ-200 with a tail ending AW or ZW, or any aircraft flying to or from Alexandria on a Sunday, Tuesday, Wednesday or Thursday), U.S. Marshals (JPATS) 737, other 737, or other."}),
    "willow_run_shuttle_by_weekday": (
        "Typical landing and departure times of the Alexandria shuttle at Willow Run by weekday, October 1 to December 20, 2026 (Question 7).",
        {"weekday": "Day of the week.", "visits": "Shuttle visits with a closed arrival and departure on the same day, 15 minutes to 6 hours on the ground.",
         "median_arrival": "Median landing time, Eastern (H:MM).", "median_departure": "Median departure time, Eastern.",
         "median_minutes_on_ground": "Median minutes between landing and departure.", "earliest_arrival": "Earliest landing time seen that weekday."}),
    "willow_run_shuttle_routes": (
        "Airports the Alexandria shuttle arrived from and left for, by weekday (Question 7).",
        {"weekday": "Day of the week.", "direction": "`Arrived from` or `Left for`.", "airport": "Airport code (IATA); `na` or `not recorded` if missing.",
         "airport_name": "Airport name where known.", "visits": "Shuttle visits on that weekday with that airport."}),
    "willow_run_takeoff_lag": (
        "One row per group day with exactly one departure from Willow Run in the flight records: median book-out, takeoff, and the hours between (Question 3.1).",
        {"date": "Date (Eastern).", "period": "Current period or earlier.", "transfers": "People booked out of Michigan facilities that day on far-state transfers.",
         "median_book_out_hour": "Median book-out time that day, decimal hours, Eastern.", "takeoff_hour": "Takeoff time from Willow Run, decimal hours, Eastern.",
         "lag_hours": "`takeoff_hour` minus `median_book_out_hour`.", "next_airport": "Airport of the next stop (ICAO code).", "tail_number": "Aircraft registration as given in the flight records.", "call_sign": "Call sign as given."}),
    "willow_run_flight_chain_departures_by_month": (
        "Departures from Willow Run in the Habeas flight-chain file, by month (Questions 3.1 and 4).",
        {"month": "Calendar month of takeoff (Eastern).", "departures": "Departures from Willow Run in the file.", "days_with_departure": "Distinct days with a departure in the file.",
         "to_alexandria": "Departures whose next stop is Alexandria, Louisiana.", "to_harlingen": "Departures whose next stop is Harlingen, Texas.", "to_other": "All other departures."}),
    "willow_run_departures_by_call_sign": (
        "Departures from Willow Run in the Habeas flight-chain file by month and call sign (Question 7).",
        {"month": "Calendar month of takeoff (Eastern).", "tyson_call_sign": "Departures with a call sign starting TYSON.", "awi_call_sign": "Departures with a call sign starting AWI.",
         "other_call_signs": "All other departures, including the one row whose call sign cell reads DATE."}),
    "willow_run_flight_chain_onward_stops": (
        "Next stop after Willow Run, and the stop after that, from the Habeas flight-chain file (Question 4).",
        {"first_stop": "Airport after Willow Run (ICAO code).", "first_stop_name": "Name where known.", "next_stop": "Following airport; empty if the record has no further leg.",
         "next_stop_name": "Name where known.", "departures": "Departures from Willow Run with that pair."}),
    "willow_run_shuttle_fleet": (
        "Registered owners of the shuttle aircraft seen at Willow Run (Question 7).",
        {"registered_owner": "Registered owner in the FAA registry snapshot.", "tails": "Number of shuttle tail numbers registered to that owner.",
         "registered_since_may_2026": "How many of those were registered on or after May 1, 2026."}),
    "willow_run_origin_facilities": (
        "Michigan facilities that sent people to distant states on flight days, with distance to Willow Run and participation in large-group days (Question 3).",
        {"facility_code": "ICE detention facility code.",
         "facility": "Facility name and location.",
         "city": "City from the facility locations file.",
         "miles_to_willow_run": "Straight-line (great-circle) distance in miles from the facility coordinates to Willow Run Airport; not a driving distance.",
         "transfers": "Transfers from this facility on flight days (far-state transfers within the gap limit).",
         "share": "`transfers` divided by all such transfers.",
         "group_days_with_5plus": "Large-group days (batch days) on which at least five people were booked out of this facility.",
         "share_of_group_days": "`group_days_with_5plus` divided by all large-group days.",
         "median_people_on_those_days": "Median number of people booked out of this facility on those days."}),
    "willow_run_batch_days_by_weekday": (
        "Share of days that were batch days, by weekday and period (Question 3.1).",
        {"period": "`May 1 onward` (current) or `before May 1` (earlier).",
         "weekday": "Day of the week of the Michigan book-out date (Eastern time).",
         "days": "Days of that weekday in the period.",
         "batch_days": "Of those, days on which the batch-day threshold of people left Michigan for distant states.",
         "share": "`batch_days` divided by `days`.",
         "share_low80": "Lower end of the 80% credible interval for the share (Beta posterior, uniform prior).",
         "share_high80": "Upper end of the same interval."}),
    "willow_run_watch_window_chances": (
        "Past chance that a watch at North Lake sees a batch booked out, by weekday and watch window, current period (Question 3.1).",
        {"weekday": "A weekday that was active in the current period, or `All active weekdays` pooled.",
         "window_hours": "Length of the watch window in hours.",
         "start_hour": "Start of the window in hours after midnight (Eastern; 8.5 is 8:30 a.m.).",
         "start_time": "The same start time as a clock time.",
         "days": "Days of that weekday in the current period (including days without a batch).",
         "days_with_batch": "Days on which at least five people were booked out of North Lake during the window.",
         "share": "`days_with_batch` divided by `days`.",
         "share_low80": "Lower end of the 80% credible interval (Beta posterior, uniform prior).",
         "share_high80": "Upper end of the same interval."}),
    "willow_run_batch_book_out_times": (
        "When people were booked out of Michigan facilities on batch days, by origin and period (record times, Eastern; Question 3.1).",
        {"period": "`May 1 onward` (current) or `before May 1` (earlier).",
         "origin_group": "Michigan origin facility code (NRLKCMI North Lake, CALHOMI Calhoun).",
         "batch_days": "Batch days with at least five transfers from that origin.",
         "median_book_out_hour": "Median over those days of the day's median book-out time, in hours after midnight (8.5 is 8:30 a.m.).",
         "share_7_to_10": "Share of those days whose median book-out fell from 7:00 to 10:00 a.m.",
         "share_6_to_12": "Share from 6:00 a.m. to noon.",
         "share_5_to_14": "Share from 5:00 a.m. to 2:00 p.m.",
         "middle_half_width_minutes": "Median over days of the spread between the 25th and 75th percentile book-out times within the day, in minutes."}),
    "willow_run_batch_pattern_by_month": (
        "Month-by-month batch pattern (Question 3.1, \"How this has changed\").",
        {"month": "Calendar month (`YYYY-MM`); the last month is partial.",
         "days": "Days of the month in the analysis window.",
         "batch_days": "Days with a batch.",
         "people_on_batch_days": "People leaving Michigan on those days (far-state transfers).",
         "median_batch_size": "Median number of people on a batch day.",
         "wednesday_batch_share": "Share of the month's Wednesdays that were batch days.",
         "texas_share_of_transfers": "Share of batch-day transfers whose next facility is in Texas.",
         "north_lake_share_of_transfers": "Share of batch-day transfers from North Lake.",
         "median_book_out_hour": "Median over batch days of the day's median book-out time, in hours after midnight."}),
    "willow_run_daily_transfers": (
        "People leaving Michigan facilities for distant states, per day, by origin facility (Question 2).",
        {"date": "Eastern-time date of the Michigan facility book-out.",
         "origin_group": "Facility code of the Michigan origin (NRLKCMI North Lake, CALHOMI Calhoun, MONROMI Monroe, STCLAMI St. Clair) or `other`.",
         "transfers": "Transfers meeting the main definition (see Methods) on that date from that origin.",
         "flight_day": "True when the flight extract lists an outbound Willow Run segment on that date."}),
    "willow_run_transfers_by_origin": (
        "Transfers on flight days by Michigan origin facility (Question 2).",
        {"from_fac": "ICE facility code of the Michigan facility.", "transfers": "Transfers on flight days from that facility.",
         "facility": "Facility name and city.", "share": "Share of all transfers on flight days."}),
    "willow_run_transfers_by_destination": (
        "Transfers on flight days by the next facility (Question 4).",
        {"to_state": "State of the next facility.", "to_fac": "ICE facility code of the next facility.",
         "transfers": "Transfers on flight days into that facility.", "facility": "Facility name and city.",
         "share": "Share of all transfers on flight days."}),
    "willow_run_sankey_paths": (
        "Path counts behind the Sankey diagram (Question 4). One row per distinct path.",
        {"origin": "Michigan facility the person left.", "airport": "Constant: Willow Run Airport (a date match).",
         "next_facility": "Next facility, shortened; facilities outside the seven largest are grouped as `Other facilities`.",
         "outcome": "Recorded destination country (Mexico, Venezuela, Guatemala, Honduras), `Other countries`, or `No recorded departure`.",
         "n": "Number of transfers on that path."}),
    "willow_run_destination_mix_by_facility": (
        "Destination-country mix of each large next facility (Question 4).",
        {"next_facility": "Next facility (only facilities with at least 150 transfers).",
         "Guatemala": "Share of that facility's transfers recorded as going to Guatemala.",
         "Honduras": "Share recorded as going to Honduras.", "Mexico": "Share recorded as going to Mexico.",
         "Venezuela": "Share recorded as going to Venezuela.", "Other countries": "Share recorded as going to any other country.",
         "No recorded departure": "Share with no recorded departure date."}),
    "willow_run_days_to_departure": (
        "Distribution of days from leaving Michigan to a recorded departure (Question 5).",
        {"days_after_leaving_michigan_capped_at_30": "Whole days from the Michigan book-out date to the recorded departure date; 30 means 30 or more.",
         "transfers": "Transfers on flight days with that value."}),
    "willow_run_destination_countries": (
        "Recorded destination country for transfers on flight days with a recorded departure (Question 5).",
        {"country": "Country in the ICE data's departure-country field, title-cased.", "transfers": "Transfers on flight days recorded as going to that country."}),
    "willow_run_match_robustness": (
        "Share of large-departure days that have a listed flight, under alternative definitions (Question 6).",
        {"batch_min": "People leaving Michigan in a day needed to count as a batch day.",
         "max_gap_hours": "Maximum hours between the Michigan book-out and the next book-in for a transfer to count.",
         "excl_neighbor_states": f"True when transfers to {NEAR_STATES_TEXT} are excluded.",
         "batch_days": "Days meeting the batch threshold.", "batch_days_with_flight": "Batch days with a listed Willow Run flight.",
         "pct_batch_days_with_flight": "batch_days_with_flight divided by batch_days.",
         "flight_days": "Days with a listed flight in the comparison window."}),
}
_missing = set(OUTPUT_TABLES) - set(TABLE_DOCS)
_extra = set(TABLE_DOCS) - set(OUTPUT_TABLES)
assert not _missing and not _extra, f"Table docs out of date. Undocumented: {sorted(_missing)}; documented but not exported: {sorted(_extra)}"
for _table_name, (_description, _columns) in TABLE_DOCS.items():
    _undocumented = set(OUTPUT_TABLES[_table_name].columns) - set(_columns)
    _stale = set(_columns) - set(OUTPUT_TABLES[_table_name].columns)
    assert not _undocumented and not _stale, f"{_table_name}: undocumented columns {sorted(_undocumented)}, stale columns {sorted(_stale)}"

report_data_tables = "\n\n".join(
    f"### `{name}`\n\n{description}\n\nData sheet: `{name}.tsv`\n\n" + "\n".join(f"* **{col}**: {text}" for col, text in columns.items())
    for name, (description, columns) in TABLE_DOCS.items()
)

# %%
GUIDE_REPRODUCE_REF = "reproduce-v2"  # the tag of this repository that holds the hosted script
GUIDE_REPRODUCE_SECTION = reproduce_section(REPRODUCE_PUBLICATION, GUIDE_REPRODUCE_REF)  # "" unless the run was given a publication
INPUT_SOURCES = inputs.sources_markdown()  # where each input this report read came from, for the guide below

# %% [markdown] tags=["data-guide:introduction", "report_internal"]
# # Willow Run Pipeline Data and Methods Guide
#
# This guide accompanies “Willow Run Airport in the Deportation Pipeline.” It documents the sources, the construction of the Human Rights First flight extract, the definitions and methods behind each figure, and the columns of every exported data sheet for {WINDOW_START:%B %-d, %Y} through {WINDOW_END:%B %-d, %Y}. The main report presents the findings and their limits.
#
# Two points apply to everything below. The flight data give **dates and routes, not passengers**. The detention data give **facility book-in and book-out times, not the mode of transport**. The only link between them is a date match.

# %% [markdown] tags=["data-guide:sources", "report_internal"]
# ## Source data
#
# ### Where the input data came from
#
# The report read only the files listed below. The run's `manifest.json` records each file's SHA-256 and where it came from.
#
# {INPUT_SOURCES}
#
# **ICE detention stints (Deportation Data Project).** The `detention_stints` table has one row per stay at one facility. Fields used: `stay_ID` (person identifier plus the stay's first book-in time), `unique_identifier` (anonymized person identifier, which can change between data releases), `detention_facility_code`, `state`, `book_in_date_time`, `book_out_date_time`, `departed_date`, `departure_country`, and `duplicate_drop_row`. Rows flagged `duplicate_drop_row` and rows without a person identifier are dropped. Timestamps are precise to the minute (seconds are always zero) and are stored with Eastern-time offsets; some book-out values fall exactly at midnight more often than chance would suggest, so they are best read as dates with an unreliable time of day. The latest book-in in this run is {STAY_DATA_END:%B %-d, %Y}.
#
# **ICE facility locations.** `County Jails/Detention Utilization/facilities.csv` supplies facility names, cities and coordinates by detention facility code. Willow Run Airport's coordinates (about 42.238° N, 83.530° W) are the FAA record for `KYIP`.
#
# **Human Rights First ICE Flight Monitor extract.** Two CSV files in `data/yip/`, a daily calendar and a list of route segments, copied beside this guide in `source_inputs/` so that the exact version used is preserved. The CSV files were **assembled by an AI agent scraping the Flight Monitor's public website**, the [interactive dashboard](https://www.humanrightsfirst.org/ice-flight-monitor-interactive-dashboard) and its [reports page](https://www.humanrightsfirst.org/ice-flight-monitor). They are not an official data release from Human Rights First, and Human Rights First has not reviewed them. Because the dashboard can be revised after it is read, the extract is a snapshot of what the site displayed when it was scraped. The Flight Monitor is a Human Rights First project that continues Thomas Cartwright's tracking of ICE flights. See *How the Willow Run flight extract was produced and checked* below.
#
# **Aircraft visit records (Section 7).** Four sources, combined into one visit table that the notebook builds: a transcription of the Habeas Flight Watch dashboard's 30-day view for Willow Run (November 22 to December 20, retrieved December 22), the observer log of [CSC ICE Watch](https://www.shutthecamps.org/), the Coalition to Shut the Camps volunteer group (October 1 to December 20; volunteer names removed), ADS-B ground tracks from the adsb.lol Parquet mirror used as a check, and a December 2026 snapshot of the FAA aircraft registry for registered owner, model, seats and year built. Section 8 also cites a [Michigan Advance report of the January 21, 2026 Wayne County Airport Authority board meeting](https://www.yahoo.com/news/articles/advocates-demand-wayne-county-airport-120041393.html) and a [May 28, 2025 letter from House Homeland Security Committee Democrats to CSI Aviation](https://democrats-homeland.house.gov/imo/media/doc/2025-05-28-t-weh-letter_to_csi_aviation.pdf), which says ICE has spent over $1 billion on CSI Aviation's charter contracts; we quote the authority's chief executive from the news report and have not seen the board's recording or minutes. How they were combined and checked is described in *Aircraft visit records* below.
#
# **Habeas Flight Watch flight chains.** A manual data dump from [Habeas Flight Watch](https://habeasflightwatch.org/) dated December 22, 2026 (`KYIP-habeas-flight-chains-2026-12-22.csv`): chains of flights through Willow Run from November 2025 to December 2026 with takeoff, landing and ground times. It is the source for takeoff times in Section 3.1 and next stops in Section 4. See *Flight chains and takeoff times* below.
#
# **Census boundary files.** State outlines for the maps come from the Census Bureau's 2023 cartographic boundary file (1:20,000,000), converted to `data/geography/us_state_outlines_2023_20m.json` by `scripts/build_state_outlines.py`.

# %% [markdown] tags=["data-guide:flight-extract", "report_internal"]
# ## How the Willow Run flight extract was produced and checked
#
# The extract was assembled from the Human Rights First ICE Flight Monitor website (dashboard and reports pages). This section documents how it was built.
#
# ### What the extract contains
#
# * `yip_outbound_domestic_transfer_flights_by_day_2026.csv`: a complete daily calendar from {FLIGHT_EXTRACT_FIRST:%B %-d} through {FLIGHT_EXTRACT_LAST:%B %-d, %Y}, with the number of classified outbound domestic-transfer flight segments from Willow Run on each date (columns `date`, `outbound_domestic_transfer_flights`).
# * `yip_outbound_route_segments_by_day_2026.csv`: one row per outbound segment (`date`, `previous_city`, `departure_city`, `departure_airport`, `next_city`, `route_segment`, `flights`). `previous_city` is the city before Willow Run (YIP) in the flight chain, `next_city` the city after it, and `route_segment` the displayed chain, for example `Milwaukee, WI → Ypsilanti, MI → Alexandria, LA`.
# * Monthly totals, split by next stop (Alexandria, Harlingen, other), are counted from the segments file in this report.
#
# The files contain {seg_total} outbound segments from January 1 through {LAST_SEGMENT_DATE:%B %-d}, on {seg_dates} dates; {N_TWO_FLIGHT_DATES} dates have two outbound segments. The largest displayed next stop is Alexandria, Louisiana (143 of 180 segments), followed by Harlingen, Texas (14). The most common displayed chains are Milwaukee → Ypsilanti → Alexandria (62) and Alexandria → Ypsilanti → Alexandria (55).
#
# ### How the extract was collected
#
# The Flight Monitor dashboard is an embedded Power BI report, so there is no file to download; the extract is a transcription of what the dashboard displayed on the collection date. In outline:
#
# * **Scope.** The dashboard's `DOMESTIC TRANSFER | 2026` page, with the `Departure City` filter set to Ypsilanti, MI (Willow Run, YIP), for January 1 through November 30, 2026 (the dashboard showed “Data updated through” November 30, 2026). The other pages (total flights since 2020, deportation, forced third-country) were not used.
# * **Reading the dashboard.** For each date with at least one flight, the agent selected that date so the other panels filtered to it, then recorded every full route chain shown in the `Route Segment` panel (for example Milwaukee → Ypsilanti → Alexandria) with its count. Filters were cleared between dates and the Ypsilanti selection rechecked each time, because selections in this kind of report persist and can silently narrow the results.
# * **Turning chains into rows.** Each chain was split at the arrows. A row was kept only when a city follows Ypsilanti, which gives `previous_city` and `next_city`; a chain that ends at Ypsilanti is an arrival and was excluded. Every row has a count of one in this extract. The daily calendar (with zeros for days without flights) and the monthly summary are derived from those rows.
# * **Checks.** Before the files were accepted, the procedure required: valid fields in every row; route text that reproduces the previous and next city; one calendar row for every date; equal totals across the segment, daily and monthly files; destination groups that add up to each month; and two-flight days explained by the route rows. Monthly totals were also compared with Human Rights First's published reports, with differences recorded rather than adjusted away. The snapshot's control totals are 180 segments on 174 dates (six with two segments), 143 to Alexandria and 14 to Harlingen.
# * **Separate cross-check.** The passenger comparison with BTS T-100 data was done afterward and was not used to decide which rows belong in the extract.
# * **Provenance.** Each run is treated as a dated snapshot, since the dashboard can be revised after the fact; earlier snapshots are not overwritten.
#
# **What this means for use.** The extract depends on a person or agent correctly reading an interactive dashboard, so transcription errors and stale filters are the main risks. The checks above catch internal inconsistencies, not misreadings that are consistent, and no second independent collection exists. The extract has no tail numbers, flight numbers or times because the dashboard view did not expose them. A scrape is also only as complete as what the site displayed.
#
# ### Counting rules
#
# * A **segment** is one outbound leg from Willow Run inside a flight chain that the ICE Flight Monitor classified as a domestic transfer flight. Segments are not counts of people, and they do not by themselves prove that detainees were aboard the leg leaving YIP.
# * Bureau of Transportation Statistics (BTS) T-100 data report zero passengers on both YIP → Milwaukee segments in the twelve months through July 2026, and zero on the April 2026 YIP → Denver segment. These appear to be ferry or repositioning legs even though the broader chain was classified as an ICE transfer flight.
# * The extract requires a displayed segment *after* YIP, so it can omit an arrival whose route ends at YIP. Its 162 segments for January–October are three fewer than the 165 flights publicly reported “at Willow Run” for the same period. Two explanations are plausible and neither has been checked against the dashboard: that segment rule, and category scope. Human Rights First's headline counts cover three categories (domestic transfers, removals, and removal-related legs such as fuel stops and connections), counted as outbound legs, so the 165 may include legs the extract's “domestic transfer” label does not suggest, or the extract may itself hold all three categories.
# * This analysis counts a **flight day** as any date with at least one outbound segment.
# * Three measures stay separate in every output: flight chains involving YIP, outbound segments from YIP, and passenger segments reported from YIP. None is automatically a count of unique detainees.
#
# ### Passenger-count cross-check from BTS T-100
#
# The BTS T-100 Segment table is monthly, carrier-reported data with origin, destination, carrier, aircraft type, service class, departures performed, seats and passengers. It does not label a flight as ICE and has no flight date, so its best use here is to cross-check routes and obtain monthly passenger-segment totals once the Flight Monitor has identified the flight pattern. The preliminary cross-check used T-100 route pages ([AEX–YIP](https://eflight.com/routes/AEX-YIP) and [YIP–HRL](https://eflight.com/routes/YIP-HRL)), so it is route-page arithmetic and not yet a reproducible extract of the raw T-100 rows.
#
# For January–July 2026 the extract and T-100 align closely on the principal passenger routes:
#
# | Outbound route | Flight Monitor segments | T-100 passenger segments | Assessment |
# | --- | ---: | ---: | --- |
# | YIP → Alexandria (AEX) | 80 | 4,135 | Counts reconcile after subtracting the August–December 2025 portion from the 12-month YIP→AEX total. |
# | YIP → Harlingen (HRL) | 14 | 1,642 | Counts reconcile after separating three HRL→YIP flights and their 129 passengers from the January–July two-way totals. |
# | YIP → Indianapolis (IND) | 2 | 105 | One Eastern Air Express segment reported 79 passengers and one Air Wisconsin segment reported 26. |
# | YIP → State College (SCE) | 1 | 20 | The April Air Wisconsin outbound segment reported 20 passengers. |
# | YIP → Milwaukee (MKE) | 2 | 0 | Empty outbound repositioning segments. |
# | YIP → Denver (DEN) | 1 | 0 | Empty outbound repositioning segment; the reverse segment reported six passengers. |
#
# The four clearly passenger-carrying routes account for **at least 5,902 outbound passenger segments** from YIP in January–July 2026. This is not 5,902 unique people and not a detainee count: T-100's passenger field includes everyone aboard who is not flight or cabin crew (so it can include escorts or other non-crew personnel), and repeated transfers can count the same person more than once. Three January–July route groups remain unresolved: two displayed as Killeen, one as Miami and one as Richmond. The dashboard extract gives city labels rather than a verified destination-airport code, and the T-100 route pages do not isolate those dates cleanly.
#
# ### Comparison with the Flight Monitor's published reports
#
# The February 2026 report's origin-city and destination-city tables list Ypsilanti at 88 outbound and 79 inbound legs for all of 2025; these totals cover domestic transfers, removals and removal-related legs together. Its May-data report (the cover says June 2026) lists Ypsilanti at 12, 13, 15, 15 and 17 for January through May 2026; the extract has 12, 13, 14, 15 and 17, so March differs by one. Because the published figures cover all three categories and match the extract this closely, the extract may contain all three categories despite its file names. The cause of the March difference has not been investigated.
#
# ### How Human Rights First identifies and counts flights
#
# Human Rights First publishes only a short methodology ([ICE Flight Monitor](https://humanrightsfirst.org/ice-flight-monitor/), [interactive dashboard](https://www.humanrightsfirst.org/ice-flight-monitor-interactive-dashboard), and the methodology page at the end of each monthly report). Its February 2026 report says: “Identifying flights as ICE-related or otherwise associated with immigration enforcement requires a multi-layered process. ICE Flight Monitor analyzes aircraft registration numbers, recurring flight routes, patterns of operation, and known ICE detention center and destination locations,” and cross-references flight data with public records, media reports and observations from partner organizations. It collects data from “several open-source flight tracking platforms” without naming them, and notes that ICE carries out a small number of additional removals on commercial flights that the Monitor cannot see. It makes retroactive corrections after each report.
#
# Definitions given in the report: a *domestic transfer* (“shuffle”) is transport on ICE-chartered, military and Coast Guard aircraft “to and between immigration detention centers and deportation staging facilities”; a *removal flight* is “a single removal stop”; *removal-related* flights are connections, fuel stops and returns around international removals. City tables count outbound legs.
#
# **Not published:** the list of tail numbers or contractors treated as ICE flights, the tracking platforms, how blocked (LADD) registrations are handled, whether dates are UTC or local and departure or arrival, whether a chain of legs is one flight or several, and any downloadable per-flight data or citation terms. Reports from November 2026 say efforts to block flight information have made later months harder to compile; that is secondary reporting that has not been checked against Human Rights First's own text.
#
# ### Exploratory cross-check with aircraft tracking data
#
# Free aircraft-tracking data were used only to check whether the extract's flights correspond to real aircraft, not as a source for any figure in the report. Results are preliminary and the analysis is not part of this notebook.
#
# * **ADS-B Exchange free samples** (the first day of each month, 2026), compared with the extract's route chains: on seven of eight sampled flight days an aircraft arrived from the extract's previous city, operated by a contractor named in press reports (Air Wisconsin or CSI Aviation CRJ-200s, Eastern Air Express or Eastern 737s, CBG LLC E145s). The eighth day (February 1) did not match, and the next stop matched on only one of two days where it could be checked. The three sampled days with no listed flight showed none of these aircraft.
# * **Aircraft on days with no listed flight.** With the owner rule alone, a contractor-owned aircraft was near Willow Run on about 92–95% of listed flight days but also on about two-thirds of 30 randomly chosen days with no listed flight. The owners also fly other work, so aircraft presence does not by itself confirm an extract flight.
# * **Source coverage differs.** Free adsb.lol-derived data and OpenSky each missed some flight-day aircraft the other had (for example, an Eastern 737 on August 1 is in OpenSky and ADS-B Exchange but not in adsb.lol), and no source has ground-level coverage at Alexandria, Louisiana.
# * **Timing against detention records.** On four days the Michigan book-out and next-facility book-in times were compared with aircraft takeoff times. One day (March 1) fits a single aircraft; on three days the detention times and the aircraft do not agree. The time zone and lag conventions of the detention timestamps are not established.
#
# ### Source inventory and best use
#
# | Source | What it can establish | Main limitation | Priority |
# | --- | --- | --- | --- |
# | Human Rights First ICE Flight Monitor | ICE classification, route chain, flight pattern, historical daily activity | Dashboard data can be revised; the extract lacks tail number, flight number, exact times and passenger count | Primary classification source |
# | BTS T-100 Segment | Monthly route, carrier, aircraft, departures, seats, passenger segments | Monthly rather than daily; carrier-reported; not ICE-specific; excludes air taxis and can contain late or erroneous reports | Primary passenger-count cross-check |
# | ADS-B receiver networks (OpenSky, ADSB.lol/Exchange, PlaneTrack, map.flights) | Exact date and time, aircraft registration, flight number or call sign, observed route | Historical retention and coverage vary; blocked aircraft and receiver gaps; no passenger count | Primary flight-level verification |
# | FlightAware, Flightradar24, RadarBox, FlightStats | Historical flight tracks, call signs, scheduled and actual times, aircraft | Historical access may require payment; no reliable passenger count | Secondary flight-level verification |
# | Wayne County Airport Authority operational records | Landing and handling records, known federal activity reports, observation rules, possibly tail numbers and times | Requires the Authority to have retained the record; may need FOIA; manifests may not be held | Local official corroboration |
# | ICE/ERO Air Operations and charter records | Mission records, operators, manifests or passenger totals, routing, contracts | FOIA delay and exemptions; personal information redacted; manifest access uncertain | Best direct federal source |
# | Deportation Data Project removals table | Person-level removal events with departure date and port of departure | Removal is not the same as a domestic transfer; port values may be imprecise; the project's local copy lacks the removals table | Best person-level removal cross-check |
# | Habeas Flight Watch flight-chain file (manual data dump, 2026-12-22) | Takeoff, landing and ground times for each leg of flights through Willow Run, with tail, call sign and next stops, November 2025 to December 2026 | Coverage partial (102 of 174 extract flight days in 2026); provenance and completeness not documented; no passenger information | Primary source for takeoff times |
# | Habeas Flight Watch dashboard (30-day airport view) | Per-visit arrival and departure times to the minute, tail number, airports before and after; aircraft type, operator and call sign on a few rows | Transcribed from the page; no bulk download or API verified; 30 days is the widest window verified; drawn from ADS-B Exchange, FAA registrations and public observations, so not independent of those; a stay is an aircraft stop, not evidence of passengers | Primary visit record for the weeks it covers |
# | FAA aircraft registry (MASTER and ACFTREF files) | Registered owner, model, seats, year built, by N-number or ICAO hex | Current snapshot; registrant is often a lessor or trustee, not the operator; says nothing about where an aircraft flew | Aircraft identity context |
# | Local observer logs, photos, video and vehicle counts | Whether people boarded or exited at YIP; buses and vans; aircraft identity; visible loading | Incomplete observation; no authoritative passenger identity or count | Essential validation and context; the October to December log is used for visits before November 22 |
#
# ### Sources for the flight extract
#
# * Human Rights First, [ICE Flight Monitor interactive dashboard](https://www.humanrightsfirst.org/ice-flight-monitor-interactive-dashboard) and [reports and methodology](https://www.humanrightsfirst.org/ice-flight-monitor)
# * Bureau of Transportation Statistics, [T-100 tables](https://www.transtats.bts.gov/Tables.asp?QO_VQ=EEE)
# * Deportation Data Project, [ICE codebook](https://deportationdata.org/docs/ice/codebook.html)

# %% [markdown] tags=["data-guide:methods", "report_internal"]
# ## Methods
#
# **Window.** The analysis runs from {WINDOW_START:%B %-d, %Y} (the start of the flight extract) through {WINDOW_END:%B %-d, %Y}, the day before the latest detention book-in, so that the final day is complete. Flight counts in Question 1 use the full extract (through {FLIGHT_EXTRACT_LAST:%B %-d, %Y}); the person-level analysis stops where the detention data stop.
#
# **Transfers.** Within each stay, stints are ordered by book-in and book-out time. A *transfer* is a Michigan stint followed immediately by a stint in another state whose book-in is no more than {MAX_GAP_HOURS} hours after the Michigan book-out (and not before it). That gives {N_TRANSFERS_24H:,} transfers with a gap of up to 24 hours. The main definition keeps gaps of {MAX_GAP_HOURS} hours or less and drops transfers to {NEAR_STATES_TEXT}, which can be reached by road, leaving {N_TRANSFERS_MAIN:,}. Dates are the Michigan book-out date in Eastern time.
#
# **Flight days and the match.** A transfer is on a *flight day* when its book-out date has a listed outbound Willow Run segment. {N_TRANSFERS_ON_FLIGHT_DAYS:,} transfers ({N_PEOPLE_ON_FLIGHT_DAYS:,} people) fall on flight days. A *batch day* is a day on which {BATCH_MIN} or more people leave Michigan for distant states. Question 6 reports the share of batch days that are flight days, against the share of all days and of other days. The robustness table varies the batch size (10, 20, 40 people), the gap (6, 12, 24 hours) and the neighboring-state exclusion.
#
# **Departure and destination.** For each stay, `departed_date` and `departure_country` come from the stay's stint with the latest departure date. The days from leaving Michigan to departure are whole days from the book-out date to `departed_date`; departures dated before the transfer are treated as missing. The destination country is the value of the departure-country field, which we read as where the person was sent, not their citizenship; the field has not been checked against the codebook. A recorded departure is not necessarily a formal removal.
#
# **Sankey diagram.** Paths are counted over the four columns (Michigan facility, Willow Run, next facility, recorded destination). The seven largest next facilities are shown and the rest grouped; the four most common destination countries are shown, with `Other countries` and `No recorded departure`. Ribbon color is the Michigan origin throughout. The Willow Run node is hatched because it is the date match.
#
# **Maps.** Facilities are placed by their coordinates in an Albers equal-area projection. Line widths are proportional to the number of transfers; lines connect facilities through the airport and are not flight paths. Facilities with fewer than 25 transfers are not drawn.
#
# **What the data cannot show.** Who was on which aircraft, whether a transfer date is the takeoff date, whether a flight carried people from other states, hearings or legal representation, or whether a recorded departure was a formal removal. People without a person identifier, or whose next book-in is recorded more than {MAX_GAP_HOURS} hours later, are missed.{GUIDE_REPRODUCE_SECTION}

# %% [markdown] tags=["data-guide:predicting-loading", "report_internal"]
# ## Where do Willow Run ICE flight detainees come from? (method, Questions 3 and 3.1)
#
# **Origin facilities (Section 3).** The table counts far-state transfers on flight days (the transfers defined under Methods) by the Michigan facility of the stint being left. Distances are great-circle (straight-line) miles from the facility coordinates in `facilities.csv` to Willow Run (about 42.238 N, 83.530 W); they understate driving distances. A *group day* is a batch day, and a facility "takes part" when at least five people were booked out of it that day. The monthly stability figure uses all far-state transfers in months with at least 50 transfers. Only Michigan book-outs are observed, so people picked up elsewhere on the flight chain are not counted.
#
# **Departure times (Section 3.1).** The rest of this section documents the analysis behind Section 3.1. It asks how regularly groups leave Michigan facilities and at what times, so that observers could plan. It is a retrospective description, not a forecast.
#
# **Periods.** The *current* period is {CURRENT_START:%B %-d} through {WINDOW_END:%B %-d, %Y} ({cur_days} days, {cur_batch} batch days); the *earlier* period is {WINDOW_START:%B %-d} through the day before ({old_days} days, {old_batch} batch days). The split follows the month in which Wednesday batches became regular and the Texas-bound groups stopped; it is a judgment, and the month-by-month data sheet lets a reader see the transition. A *batch day* is a day with {BATCH_MIN} or more far-state transfers, as elsewhere.
#
# **Times.** A transfer's book-out time is the Michigan stint's `book_out_date_time`, converted to Eastern time. Book-out is a record time; nothing in the data says when a person was loaded onto a vehicle. Within a facility and day, the *day's book-out time* is the median over that facility's transfers, and facility-days with fewer than {WATCH_MIN} transfers are excluded from the time summaries. The "middle half" is the 25th to 75th percentile range of book-out times within a facility-day, summarized as a median across days.
#
# **Chance of seeing a batch.** A *watch* is a window of 2 or 4 hours starting at half-hour grid points from 5:00 to 13:00. A watch at North Lake "sees a batch" on a day when at least {WATCH_MIN} people are booked out of North Lake during the window. For each weekday active in the current period (at least half its days were batch days), the share of days on which that happens is computed over all days of that weekday in the current period, including days with no batch. Intervals are 80% credible intervals from a Beta posterior with a uniform prior, `Beta(1 + k, 1 + n - k)` for `k` events in `n` days. The pooled figure in the report combines the active weekdays; it quotes the start time that did best, which is chosen on the same days and is therefore optimistic. Starts and window lengths are not otherwise tuned. North Lake is used because it supplied {nl_share:.0%} of batch-day transfers in the current period and had book-outs on every batch day.
#
# **Weekday table.** Shares of days that were batch days, by period and weekday, with the same intervals. The Wednesday share is the clearest change (from the earlier to the current period); Monday, Friday and Saturday had no batch days in either period.
#
# **What changed over time.** The month-by-month data sheet gives batch days, people on batch days, median batch size, the Wednesday batch share, the Texas and North Lake shares of transfers, and the median book-out time. Group days became more frequent and smaller; Texas-bound transfers fell to zero after April; North Lake's share stayed at about 74% to 82%; the median book-out time moved by up to about an hour between months.
#
# **Beyond the detention data.** The detention records end in early August. The flight extract runs through November: {after_n} segments from {after_first:%B %-d}, {after_four:.0%} on Sundays, Tuesdays, Wednesdays or Thursdays. {recent_off} segments since July fell on a Monday, Friday or Saturday, days with no batch in the detention data. Flight days and batch days are matched only by date, and those flights have no detention counterpart in this analysis.
#
# **Limits.**
#
# * Book-out times may differ from loading times in an unknown way. Book-out to takeoff is measured with flight records (above); the book-out to book-in comparison did not reconcile (Appendix A), so book-in times should not be read as arrivals.
# * About {cur_days} days in the current period give roughly 13 to 14 days per weekday; the intervals are wide and should be read that way.
# * The chances are in-sample and have not been tested on later dates. A forward test needs observer logs of loading date, time, facility and number of vehicles.
# * Counts are of detention records, not vehicles, and do not say who was on any flight.

# %% [markdown] tags=["data-guide:aircraft-visits", "report_internal"]
# ## Aircraft visit records (method, Question 7)
#
# **Sources.** The visit table covers October 1 to December 20, 2026 and combines four sources.
#
# * **Habeas Flight Watch.** The public dashboard's 30-day airport view for Willow Run (`KYIP`), transcribed from the page on December 22, 2026 (24 stays, no further pages; five detail cards). Each row has the arrival and departure times to the minute in UTC, the airports before and after, and the displayed ground time. Aircraft type, operator and call signs come from the detail cards, so they are filled in on only five rows. The dashboard says it draws on public records including ADS-B Exchange, FAA registrations and observations from public areas, so it is not independent of ADS-B data. We did not find a public API or bulk download, and the site offers only 48-hour, 7-day and 30-day windows. The site's `robots.txt` asks crawlers not to index it, so we did not request other ranges. The first stay's departure was later than the page's stated retrieval time and is treated as reported; the record URLs in the file were generated from the page's link pattern and not individually checked, and we do not use them.
# * **The CSC ICE Watch observer log.** The log kept by [CSC ICE Watch](https://www.shutthecamps.org/), the Coalition to Shut the Camps volunteers who watch Willow Run (53 entries, October 1 to December 20): date, tail number, arrival and departure time, and the airports before and after, with the volunteers' names and notes removed. Times are as written and mix 12-hour and 24-hour formats. It is the visit source for October 1 to November 21.
# * **ADS-B (adsb.lol Parquet mirror).** Used as a check, not a source of visits: whether each logged tail was on the ground at the field that day (within 0.04 degrees of the field and at or below 100 feet) and how close its first and last ground rows were to the recorded times. The ground rows used (`kyip_adsb_ground_rows.csv`, with a notice file beside it) are an extract of the flight tracks that Root Geospatial publishes on [Source Cooperative](https://source.coop/root-geospatial/flight-tracks) from the [adsb.lol](https://www.adsb.lol/docs/open-data/historical) historical data. Contains information from adsb.lol and from the AeroWhere flight tracks of Root Geospatial, which are made available under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/); the extract is made available under the same license. Days can be added with `scripts/adsb_ground_extract.py` (see the script's header); only the days a file lacks are fetched.
# * **FAA aircraft registry.** The December 2026 snapshot (`MASTER.txt` and `ACFTREF.txt`), matched on N-number; 22 of 23 tails matched, and the other is a typo. It gives registered owner, model and seats.
#
# **Building the table.** Habeas rows are used as they are from November 22. Observer-log rows are used before that, with these corrections only, each flagged in the `notes` column of the visit table: the three October 1 rows are moved to the ADS-B times (the log is about two hours later on all three); one row whose logged arrival is after its logged departure takes its arrival from ADS-B; and two tail-number typos in December are replaced by the Habeas tail. Six very short stays (under 15 minutes) that ADS-B shows as about an hour longer are flagged but not changed. The `aircraft_group` column labels a visit "Alexandria shuttle" when the aircraft is a CRJ-200 with a tail ending AW or ZW, or when it flew to or from Alexandria on a Sunday, Tuesday, Wednesday or Thursday; U.S. Marshals (JPATS) aircraft are labeled from the registry owner. Typical times in the report use shuttle visits that began and ended on the same day with 15 minutes to 6 hours on the ground.
#
# **Checks.**
#
# * ADS-B found the logged tail on the ground at the field on 49 of 53 log rows (92.5 percent). Two of the four misses are probably one-digit typos in the log (N458AW for N468AW, and N468AW for N466AW, on days ADS-B shows the neighboring tail); the other two are Friday 737-family aircraft that adsb.lol did not show at all. One of those two (N595BP, December 18) is a typo for N959BP, which Habeas records on that visit.
# * Where the Habeas, log and ADS-B times can be compared, arrivals agree to within about a minute (ADS-B minus record: median +0.1 minutes for arrival and +0.8 for departure; 35 of 39 arrivals and 33 of 39 departures within 5 minutes). The log and Habeas agree to the minute on 10 of their 14 shared visits, which suggests the log's times were often taken from a tracking site. One log row (November 28) has a 12-hour slip.
# * Habeas has 10 visits that the log does not; the log has two rows that are typos for Habeas visits. The log skipped four expected shuttle days (November 12, December 6, 9 and 16), and ADS-B shows a shuttle tail at the field on all four.
# * The same tail seldom flies on consecutive logged days: of 31 runs, 24 were one day and the longest was four.
# * About 9 other airliners a day are on the ground at Willow Run (6 on days with no log entry), mostly MD-88s, DC-9s and 737s. Selecting aircraft by type would give many false matches; selecting by tail would not.
#
# **Reproducing it.** The notebook builds the visit table itself, in the cell "Aircraft visit ledger", from five saved tables: the Habeas 30-day stays, the observer log redacted (`scripts/redact_observer_log.py` makes it from the raw log, which has volunteers' names and is not published), the ADS-B ground rows at Willow Run (`scripts/adsb_ground_extract.py`, which also says how to add days; the check against the log is calculated in the notebook), the FAA registry entries for the tails, and the overrides file, a short list kept by hand with the reason for each row (three observer headcounts, two tail-number fixes, the October 1 times and the arrival-after-departure row). Times in the visit table are Eastern clock times, to the minute.
#
# **Limits.**
#
# * Registered owner is the registrant in the snapshot, not the operator. For example, Habeas lists CSI Aviation as the operator of N469AW, which the registry shows under a bank trustee.
# * The sources are not independent. The CSC ICE Watch log matches the Habeas record to the minute on most visits they share, which suggests many log times were copied from a tracking site. Habeas says it draws on ADS-B Exchange, FAA registrations and public observations, and the tracking sites rest on the same transponder signals, so agreement between them is a consistency check, not independent confirmation. Where records disagreed we used the Habeas record.
# * The aircraft records cover October to December and the detention records January to August, so the comparison of landing times with book-out times (Section 3.1) is a consistency check, not a measurement of any one trip.
# * Book-out to takeoff is now measured directly with the flight-chain file (next section). The earlier failure of a timing rule (Appendix A) came from not knowing which aircraft to use; the book-out to book-in gap (about 2.5 hours to Louisiana) is still hard to reconcile with a three-hour wait before takeoff and a flight of about two and a half hours, so we do not use book-in times.
# * The day-level checks do hold: all 10 days with a mostly Texas-bound batch have a listed Harlingen flight, and no batch was larger than the seats on the aircraft present (Appendix A).
# * The window is under three months, with a few days the observers did not log, and the fleet changed owners during it.
# * Of the 51 visits checked against ADS-B, 2 had a tail it did not see at the field; one looks like a typo. The CSC ICE Watch log has gaps. The ADS-B check read only each day's UTC file, so activity after about 8 p.m. Eastern is not covered. Headcounts in the observers' notes are not used in the report.

# %% [markdown] tags=["data-guide:flight-chains", "report_internal"]
# ## Flight chains and takeoff times (method, Question 3.1)
#
# **Source.** [Habeas Flight Watch](https://habeasflightwatch.org/), manual data dump, December 22, 2026, provided to us as `kyip.csv` and stored as `data/yip/KYIP-habeas-flight-chains-2026-12-22.csv` (copied to `source_inputs/`). We do not know how the project assembled it or what it was meant to cover.
#
# **Format.** One row per chain of flights ({n_chains} chains, {n_legs} legs, takeoffs from {chain_first:%B %-d, %Y} to {chain_last:%B %-d, %Y}). Each row starts with a call sign, a tail number and the starting airport, then repeats five columns for each leg: takeoff time, flight time, destination (ICAO code), landing time and time on the ground. Dates have no year in the leg columns, so the notebook takes the year from the row's year column and rolls a leg into the next year if its time is earlier than the one before. The first row's call sign cell reads `DATE`, which looks like a header slip, and {n_unknown_tail} chains have an unknown tail number. We use the file as given.
#
# **Time zone.** The times are UTC. Of the {n_ledger_dep} visit-table departures that match a departure in this file by tail and date, {n_ledger_within2} agree to within two minutes once converted to Eastern time. The others differ by {ledger_diffs} minutes; where the visit-table time came from the observers' log, ADS-B had already disputed it (Section 7 method).
#
# **Coverage.** The file is not complete. It has a departure from Willow Run on {n_dep_days_2026} days of 2026, against {n_extract_days} days with a flight in the Human Rights First extract; the two share {n_both_days} days. Coverage is thin in some months (for example {feb_file} days in February against {feb_ex} in the extract, and {oct_file} in October against {oct_ex}), and only {n_ledger_matched} of the {n_ledger_visits} visit-table visits appear by tail and date. Most Alexandria departures have no recorded next leg. Months with fewer than five departure days: {sparse_months}.
#
# **Book-out to takeoff.** For each group day (20 or more people booked out of Michigan on far-state transfers; see the Methods section) we take the median book-out time in Eastern time. We keep days where the file shows exactly one departure from Willow Run that Eastern date, and compute the hours from that median book-out to takeoff ({take_n} days). To judge how much of the result is chance, we pair each day's takeoff with the book-out time of a random other day (5,000 shuffles) and count the share of days that fall between two and four hours. The middle half of lags spans {lag_iqr:.1f} hours, against {shuffle_iqr:.1f} hours on average for the shuffles (5th percentile {shuffle_iqr_p5:.1f}), which is the main evidence that book-out time predicts takeoff time. The share of days between two and four hours is {share_2_4:.0%} against {shuffle_share:.0%} for the shuffles (95th percentile {shuffle_p95:.0%}); that share is the weaker comparison, because both times cluster in the morning and around midday and many random pairings also land in the window. The median lag is {lag_med:.1f} hours, and {cur_lag_med:.1f} hours since the current period began ({cur_lag_n} days). Days with two or more departures are left out because the file does not say which departure carried the group.
#
# **Departures and next stops.** The Harlingen departures ({hrl_n}) run from {hrl_first:%B %-d, %Y} to {hrl_last:%B %-d}, all on {hrl_days}. The data sheets `willow_run_flight_chain_departures_by_month` and `willow_run_flight_chain_onward_stops` list departures by month and the next two stops. **Call signs.** The operator timeline in Section 7 groups departures by the letters at the start of the call sign cell (TYSON, AWI, other) and counts departures by month in `willow_run_departures_by_call_sign`. A call sign is what the file lists, not a statement of who operated the flight; the one Eastern Air Express tail named in the text comes from the FAA registry. The file's first row has DATE in the call-sign cell and is counted as other.
#
# **Limits.**
#
# * The lag is measured on {take_n} of {take_batch_total} group days; days without a departure in the file, or with several, are not included, so it could miss a pattern on those days.
# * Book-out is a record time. A lag of about {lag_med:.1f} hours says when the plane leaves relative to the detention record, not when anyone was loaded.
# * The detention book-in at the next facility is much earlier than a landing three to four hours after book-out would allow (about 2.5 hours after book-out for Louisiana), so book-in times are not arrival times and we do not use them (Appendix A, experiment 6).
# * Who was on the plane is not in this file. Matching a group day to a takeoff is by date only.

# %% [markdown] tags=["data-guide:data-tables-heading", "report_internal"]
# ## Data sheets

# %% [markdown] tags=["data-guide:data-tables", "report_internal"]
# {report_data_tables}

# %% [markdown] tags=["data-guide:appendix-tried", "report_internal"]
# ## Appendix A: Aircraft-tracking work and why it fell short
#
# **Question.** Can public aircraft-tracking data tell us which aircraft left Willow Run (KYIP) on a flight day, and so tie a batch of Michigan transfers to a particular flight (and, through the aircraft, to a time of departure)? The date match in the main report needs only the flight extract. This appendix covers the attempt to go beyond the date. **Result for January to August: not established.** Day-level checks pass; aircraft identification and timing do not. For October to December the later observer log and Habeas record identify the aircraft directly (see the update at the end of this appendix and Section 7 of the report). Nothing here changes the main report's findings.
#
# **Join key.** The ICAO 24-bit hex address (`icao24`) that every ADS-B source reports is the same value as `MODE S CODE HEX` in the FAA registry file `MASTER.txt` (348 of 348 spot-checked aircraft agreed; compare in lowercase). The FAA file gives registered owner and aircraft model (`ACFTREF.txt`, seats). Caveats: the registered owner is often a lessor or trustee; the file is a current snapshot, so owners change (Air Wisconsin CRJ-200s were re-registered to CSI Aviation on 2026-05-02 and 05-06); ADS-B Exchange's `ownop` field is date-correct but only available in its samples.
#
# ### Sources tried
#
# | Source | What it gave | Limits found |
# | --- | --- | --- |
# | **adsb.lol via the Root Geospatial GeoParquet mirror** (Source Cooperative) | Daily flight tracks. The KYIP tile is `quadkey_z8=03022320`; files are at `https://data.source.coop/root-geospatial/flight-tracks/quadkey_z8=03022320/year=YYYY/month=M/day=D/flights-YYYY-MM-DD.parquet` (about 12.5 MB a day). Columns: `geometry` (x, y), `icao`, `r` (registration), `aircraft_type`, `desc`, `start_t`, `end_t`, `start_height_agl_ft`, `end_height_agl_ft`. Query with DuckDB and `httpfs` (column-pruned reads; no full download). ODbL license. | Misses some flights (N808TJ absent on 2026-08-01; about 5% on the days checked); no file for 2026-05-05 and 05-06; no low-altitude coverage near Alexandria, Louisiana. The raw alternative, daily adsb.lol `globe_history` release tarballs, is about 3.5 GB a day with no index. |
# | **OpenSky Network REST API** | Per-airport arrivals and departures with estimated origin and destination airports. OAuth2 client credentials. The fetch used a small script that is not kept in this repository; it cached 131 day-files (about 2.2 MB) outside it. | About 30 credits per call and about 4,000 credits a day; windows of at most 2 days. Estimated origins matched the extract's previous city on about 35 of 66 days. The fetch is incomplete: the quota was exhausted, and three no-listed-flight days (2026-01-09, 07-16, 07-19) and the control days were not fetched. The Trino historical interface needs separate approval. |
# | **ADS-B Exchange** | Free samples (`samples.adsbexchange.com`, operations and flights CSVs) for the 1st of each month, including date-correct owner/operator and a `faa_ladd` flag. | Only the 1st of each month; the paid historical archive is sold to enterprises on an annual basis. |
# | **FAA aircraft registry** | Owner, model, seats by `icao24` (see above). | Not a source of flights; snapshot, lessor names. |
# | **BTS T-100** | Monthly passengers by route. | Monthly route totals only; cannot be matched to days. Used in the main report only as a size check. |
# | **airplanes.live, adsb.fi** | None used. | airplanes.live needs a key and its plans are live-only; adsb.fi is live-only with non-commercial terms. |
#
# **LADD.** The FAA's Limiting Aircraft Data Displayed program lets owners ask that tracking sites hide an aircraft. ADS-B Exchange and adsb.lol do not honor it (the ADS-B Exchange samples carry the flag in `faa_ladd`), so LADD does not explain missing aircraft. Human Rights First does not say how it treats LADD aircraft.
#
# ### Experiments and results
#
# All experiments detect an aircraft "at KYIP" as position rows within 0.04 degrees of 42.2379 N, 83.5304 W, at or below 100 feet above ground, with at least 5 rows. "Takeoff" below means the aircraft's last such row, converted from UTC to Eastern; it is a proxy and was not validated against known takeoffs. "Airliner" means 40 or more seats in the FAA model table. Book-out is the median Michigan book-out time among that day's transfers.
#
# 1. **Owner-based presence.** Aircraft registered to the contractors' known owners (CSI Aviation, Eastern Air Express, CBG, UMB Bank trustee CRJs) were at KYIP on about 92 to 95 percent of flight days, but also on about 67 percent of 30 sampled days with no listed flight. Presence is not diagnostic. A broader owner pattern ("UMB BANK") matched 726 aircraft nationwide and was narrowed, but remained non-specific.
# 2. **Day-level checks (these hold up).**
#    * *Destination against next city.* On the 88 days with 10 or more transfers where the extract lists only Alexandria or Harlingen, the main destination state (Texas versus Louisiana or Mississippi) agrees with the listed next city on 99 percent of days, but a shuffled baseline gives 79 percent (99th percentile 85), so the headline number is mostly the base rate. The informative part: all 10 Texas-majority days list Harlingen, and none of the 77 Alexandria days is Texas-majority. Four days list another next city (Indianapolis on 2026-03-18 and 06-17, State College on 04-08, Richmond on 07-30) while every transfer went to Louisiana or Mississippi, which may be an unlisted flight or a connection.
#    * *Capacity.* On the 60 batch days with exactly one candidate aircraft, no batch exceeded the aircraft's seats (CRJ-200 and similar, 55 seats: median 30 transfers, maximum 41; 737, 149 seats: median 50, maximum 75). This is a necessary condition only.
#    * *Batch days without a listed flight.* 2026-01-09 (11 transfers), 07-16 (25) and 07-19 (24). Only cargo and charter airliners (USA Jet MD-88s and a 727, a Kalitta 737) appear at KYIP in the adsb.lol data. Possible explanations: a flight missing from the extract, a flight the tracking data missed, or another airport or road transport. Not resolved.
# 3. **Book-out to takeoff lag, first look (circular).** Using an aircraft list I chose from outside knowledge of the contractors, on the 60 single-candidate batch days the median lag from book-out to takeoff was 3.8 hours, with 77 percent of days between 3 and 5 hours against 43 percent for shuffled pairings (the shuffle pairs each day's book-out with another day's takeoff). Spread within destination facility was as tight as 0.3 to 0.5 hours. Because the list was hand-built and the window chosen after seeing the days, **this is exploratory and should not be cited as a finding.**
# 4. **Hold-out test (fails).** The rule was fixed before looking at test days: fit the lag per destination facility (pooled median if fewer than 5 days) on batch days before 2026-05-01 with exactly one candidate (38 days); a test day passes if exactly one candidate took off within 1 hour of book-out plus that lag. Test days: batch days from 2026-05-01 (42) and days with 8 to 19 transfers (6). With the hand-built list, 18 of 42 batch days passed, and the shuffled baseline passed about as often (42 percent in both), so the rule carried no information beyond chance. On 20 of the 42 days no listed aircraft was found at KYIP at all, because the fleet changed (owner names, tail numbers, and the CRJ re-registration; other airliners were present on those days).
# 5. **Owner-free versions (also fail).** Learning the operators from training days (at least 5 days in window and at least 60 percent of days present) found only two (Eastern Air Express, UMB Bank trustee), present on 3 of the 48 test days. Relaxing the thresholds after seeing the training table (not a clean test) gave exactly one match on 27 percent of days; among the 16 days where an operator aircraft was present, 81 percent matched against 62 percent in a shuffle. Learning individual tail numbers found none on 47 of 48 test days.
# 6. **Book-out to book-in timing (unresolved conflict).** On the 86 batch flight days, within a day the book-out to book-in gap is tight (middle half spans about 0.3 hours) and book-ins cluster within about an hour. The median gap is 2.5 hours for Louisiana and Mississippi and 4.5 hours for Texas, with large variation between days (standard deviation about 1.4 hours). A 2.5-hour median gap cannot be reconciled with a takeoff 3.8 hours after book-out followed by a flight of about 2.5 hours. At least one of these is wrong: the takeoff proxy or the aircraft chosen, the meaning of the book-out time (it may be a record time, not the departure from the facility), or the time zone of the book-in time (not documented). We do not know which.
# 7. **OpenSky route check.** Estimated origin airports confirmed the extract's previous city on about 35 of 66 days. Not usable as an answer key: an early comparison that treated OpenSky as the truth for the extract was circular and has been discarded, and no false-positive rate was measured because the control-day fetch did not run.
#
# ### Why it fell short
#
# 1. **Aircraft identity is the bottleneck (for January to August).** The tracking data show many aircraft; nothing in them says which one carried the batch. Owner names are the only handle and they are unstable (lessors, trustees, re-registration), and the fleet rotates tail numbers.
# 2. **Coverage is uneven.** The free aggregator data miss some flights and some days, and are poor at low altitude away from the Michigan receivers.
# 3. **The timestamps are not calibrated.** We do not know what book-out and book-in times mean operationally or the time zone convention of book-in times, and we have no ground-truth flight times to calibrate against.
# 4. **No ground truth.** The only known-answer checks were the extract itself (a curated list with an undocumented date convention) and OpenSky's estimates. Early results used both as answer keys, which overstated the matches.
#
# The scratch scripts used for these attempts (candidate matcher, lag extraction and similar) are not kept in this repository: they were untested, tied to local folders, and none produced a finding. The hold-out test was run inline; it is fully described above.
#
# ### Update: further records for October to December
#
# After the experiments above, two further records of which aircraft landed became available: the CSC ICE Watch observer log (October 1 to December 20) and the Habeas Flight Watch dashboard (November 22 to December 20). Their method and checks are described in "Aircraft visit records" above. What they changed:
#
# * **Aircraft identity is no longer the bottleneck for those months.** The visit table has the tail, times, airports and registered owner for each visit. ADS-B found the logged tail at the field on 92.5 percent of log rows, and about 100 percent for the shuttle once two typos are counted, so the free mirror's coverage of the shuttle is good for those months. It may miss some 737-family aircraft (N808TJ on 2026-08-01, and the November 6 and December 18 entries, though the second was a log typo).
# * **The takeoff proxy is accurate.** The last ground row of the aircraft agrees with Habeas and the log to about one minute, so the earlier 3.8-hour book-out lag was probably affected by the aircraft chosen or by what the book-out time means, not by the takeoff proxy.
# * **The fleet rotates faster than first thought.** Of 31 runs of the same tail on consecutive logged shuttle days, 24 were one day long; 17 shuttle tails flew in under three months. A tail learned from training days will mostly not be there on test days, which explains the failure of the tail-learning approach in experiment 5.
# * **Other aircraft use the field.** Visits by a U.S. Marshals (JPATS) 737 (N28252) and by 737s of Eastern Air Express (N959BP, N804TJ), which the flight extract does not list, show that more than one kind of operation passes through Willow Run. The Habeas record also has a Saturday visit (November 28) that the extract lacks, and the extract has no shuttle segment on October 7 although ADS-B confirms the aircraft landed.
# * **Flight chains (December 22 data dump).** The Habeas flight-chain file lists the takeoff of each departure it captured. On the group days with exactly one departure, takeoff followed book-out by a median of about 3.7 hours, and the middle half of lags spanned only about 0.7 hours, against about 2.6 hours when book-out times were paired with takeoffs from random other days (Section 3.1). This settles the question the hold-out test could not: the lag is real, and the earlier failures came from identifying the aircraft, not from the detention timestamps. The book-out to book-in conflict (experiment 6) is unchanged.
# * **What it does not change.** The records cover October to December and the detention records January to August, so the book-out to takeoff lag still cannot be tested on the same days, and the book-out to book-in conflict (experiment 6) is unresolved.

# %% [markdown] tags=["report_internal"]
# ## Internal: notes for the authors (not exported)
#
# ### What to try next
#
# Ordered by how much each is expected to help. Items 2 to 4 need little or no new data.
#
# 1. **Ask Habeas Flight Watch about the flight-chain file.** A request for history brought the December 22 data dump (`KYIP-habeas-flight-chains-2026-12-22.csv`). Ask how it was built, why it covers 102 of 174 extract flight days in 2026 (February and October are thin), whether fuller records exist, what the first row's call sign `DATE` is, and what the unknown-tail chains are. Meanwhile, repeat the 30-day dashboard capture at least every 30 days (the December 22 capture covers November 22 onward, so the next must happen by about January 20 to avoid a gap), merging on airport, tail and arrival time.
# 2. **Extend the takeoff-lag analysis once coverage improves.** With fuller flight records, repeat the book-out to takeoff comparison by facility and weekday, include days with several departures by matching destination, and test whether the lag differs for Texas-bound groups. Use the earlier hold-out design (fix the rule on early months, test on later ones, report the shuffled baseline).
# 3. **Ask Human Rights First** how it dates a flight (departure or arrival date, local or UTC), whether it publishes tail numbers, how it treats LADD aircraft, how its extract differs from the published monthly tables, and whether the dashboard covers segments that picked up people outside Michigan. Also ask why the extract has no segment for the shuttle landing on 2026-10-07 and why the Saturday 2026-11-28 visit is missing; Habeas and ADS-B show both.
# 4. **Resolve the time-zone and meaning of the detention timestamps.** Check the ICE codebook and documentation, and test against dates with a known flight, before reusing any timing result.
# 5. **OpenSky fetch (low priority).** The earlier fetch was not completed and now looks unlikely to add much, since the Habeas and observer records cover October to December. The one remaining use is the three days with no listed flight (2026-01-09, 07-16, 07-19), which could be fetched alone after the daily quota resets, with a short script against OpenSky's REST API. Do not treat OpenSky's route estimates as ground truth.
# 6. **Ask CSC ICE Watch** how they record tails and times (several times match a tracking site to the minute), and to keep the log going, filling in the observation column and headcounts. Dated photographs with a visible tail number remain the one truly independent check on the tracking records, and observed headcounts are the only source for how many people were on a flight.
# 7. **Fill coverage gaps.** An ADS-B receiver near the field (about $300) would give low-altitude and ground coverage for future dates only; check first whether a feeder already covers the airport. Historical days remain limited to the sources above.
# 8. **Join removals data by day and destination country**, if the ICE removals records include a departure date, to tie Alexandria and Harlingen batch days to removal days. This is a coarse, independent day-level join.
# 9. **Public-records requests** (later, outside current scope): Wayne County Airport Authority operations, ramp and landing fees, fuel sales and ground-handling records, and any noise-monitoring or flight-tracking system data. The Authority has said it does not have contracts with ICE and that agreements are between carriers and ICE, so records naming the carriers would matter more than airport contracts.
# 10. **Cross-check against other flight-count trackers** (for example Witness at the Border's monthly ICE Air statistics) as an independent check on the extract's monthly counts.
#
# **Open questions to carry forward:** why the three large batch days without a listed flight happened; whether the four days listing a next city other than Alexandria or Harlingen had a second flight; what book-out and book-in times mean; and whether the takeoff proxy is valid.
#
# ### Known gaps in the flight extract and next steps
#
# 1. Obtain or request the raw Human Rights First rows, including flight number or call sign, aircraft registration, exact airports, timestamps, operator and classification notes, and ask the questions listed above. The notes record how the extract is classified and checked, but not the scraper's individual steps (pages visited, selections, parsing). A scrape is also only as complete as what the site displayed; the raw rows would replace it.
# 2. Download the BTS T-100 Segment records for YIP for 2025–2026 and keep the raw carrier-reported rows, replacing the route-page arithmetic with a reproducible extract and extending the passenger analysis to the latest month.
# 3. Match each Flight Monitor row to ADS-B history by date, time, call sign and tail number, keeping a match-confidence field and retaining unmatched flights.
# 4. Add observer-confirmation fields: people seen boarding, people seen exiting, vehicle count and type, photo or video reference, and uncertainty.
#
# ### Questions for Human Rights First about the Flight Monitor
#
# What a “flight” is in the dashboard (one leg or a chain); the date and time zone convention; whether airport counts include arrivals and removal-related legs, and what the 165 counts; which tail numbers and contractors are classified as ICE and how non-ICE or empty legs by the same carriers are treated; how flights were counted after the November 2026 blocking; and whether a per-flight dataset, data dictionary and citation wording exist.
#
# ### Method lessons for the next attempt
#
# * Fix the rule on training days, then test on days it has not seen, with a shuffled baseline and control days with no listed flight.
# * Do not select aircraft by outside knowledge of the operators; learn them from the data or take them from an independent record (see What to try next).
# * Report each result with its chance baseline next to it.
#
# ### Citing the observer log
#
# Cite it as the CSC ICE Watch observer log, Coalition to Shut the Camps, https://www.shutthecamps.org/.

# %%
# Render after all calculations; the exporter writes the companion guide from these sections.
for section_name, section_text in render_tagged_markdown_cells(
    'data-guide', globals(), notebook_path=REPORT_TEMPLATE_NOTEBOOK_PATH,
):
    emit({"kind": "guide", "name": section_name, "text": section_text}, **{"text/markdown": section_text})

# %% [markdown] tags=["report_internal"]
# # Internal: Report final output

# %% tags=["report_internal"]
session.write(report, ANALYSIS_DIR, guide_stem='Willow_Run_Pipeline_Data_and_Methods_Guide')
print(f'Wrote {ANALYSIS_DIR / (report.slug + ".md")}')
