"""Build a visit ledger for Willow Run (KYIP): one row per aircraft stay, October 1 to December 20, 2026.

Precedence (the group starts from the Habeas Flight Watch record and corrects only clear errors):
  1. Habeas Flight Watch 30-day export (Nov 22 - Dec 20), times converted from UTC to Eastern.
  2. The observer log (Oct 1 - Nov 21), which for recent weeks matches Habeas to the minute.
  3. ADS-B (adsb.lol Parquet) check columns come from the earlier validation run; they flag, and correct only
     (a) a whole-day clock slip, and (b) a logged arrival later than the logged departure.
The FAA registry columns give the *registered* owner, which is often a lessor, not the operator.
Paths are the local working folders used when the file was written; edit them to reuse.
"""

from pathlib import Path

import pandas as pd

BASE = Path("/Users/sgifford/Documents/DeportationData/data")
SCRATCH = Path("/private/tmp/claude-501/s/346495369280/scratchpad")
HABEAS = BASE / "yip" / "KYIP-habeas-flight-watch-30d.csv"
LOG = SCRATCH / "yip_observer_log_parsed.csv"          # cleaned copy of the observer log (no names, no notes)
ADSB = SCRATCH / "adsb_validation" / "results.csv"
FAA = SCRATCH / "faa2" / "log_tails_registry.csv"
OUT = BASE / "yip" / "yip_visit_ledger_2026-10-01_to_2026-12-20.csv"

# Observer headcounts written in the log notes (approximate, by eye); keyed by (date, tail as confirmed by Habeas).
HEADCOUNTS = {("2026-12-08", "N464AW"): "about 7", ("2026-12-15", "N468AW"): "34", ("2026-12-18", "N959BP"): "about 83"}
# Log tails that Habeas contradicts for the same visit (log typo corrected to Habeas).
LOG_TAIL_FIXES = {("2026-12-17", "N468AW"): "N466AW", ("2026-12-18", "N595BP"): "N959BP"}

ET = "America/New_York"


def hours_to_ts(date: str, hour: float) -> pd.Timestamp | None:
    if pd.isna(hour):
        return None
    return pd.Timestamp(f"{date} 00:00").tz_localize(ET) + pd.Timedelta(hours=float(hour))


def main() -> None:
    habeas = pd.read_csv(HABEAS)
    for column in ("arrived_utc", "departed_utc"):
        habeas[column] = pd.to_datetime(habeas[column]).dt.tz_localize("UTC").dt.tz_convert(ET)
    log = pd.read_csv(LOG).rename(columns={"tail": "reg"})
    adsb = pd.read_csv(ADSB).rename(columns={"tail": "reg"})
    faa = pd.read_csv(FAA).rename(columns={"tail": "reg"})

    rows = []
    for r in habeas.itertuples():
        rows.append(dict(
            source="Habeas Flight Watch", reg=r.tail, arrival_et=r.arrived_utc, departure_et=r.departed_utc,
            from_airport=r.from_iata, to_airport=r.to_iata, aircraft_type_habeas=r.aircraft, operator_habeas=r.operator,
            call_sign_in=r.arrival_call_sign, call_sign_out=r.departure_call_sign, notes=""))
    habeas_first = habeas["arrived_utc"].min().strftime("%Y-%m-%d")
    for r in log[log["date"] < habeas_first].itertuples():
        arr, dep, note = hours_to_ts(r.date, r.arr_local_hour), hours_to_ts(r.date, r.dep_local_hour), ""
        match = adsb[(adsb["date"] == r.date) & (adsb["reg"] == r.reg)]
        if len(match) and r.date == "2026-10-01":
            # all three rows that day are 117-126 minutes later than ADS-B: a whole-day clock slip in the log
            first, last = match.iloc[0]["adsb_first_ground_h"], match.iloc[0]["adsb_last_ground_end_h"]
            arr, dep = hours_to_ts(r.date, first), hours_to_ts(r.date, last)
            note = "times corrected to ADS-B: log is about 2 hours later on all three rows that day"
        elif len(match) and pd.notna(r.dep_local_hour) and r.dep_local_hour < r.arr_local_hour and match.iloc[0]["found"] == "yes":
            arr = hours_to_ts(r.date, match.iloc[0]["adsb_first_ground_h"])
            note = "logged arrival is after logged departure; arrival taken from ADS-B"
        rows.append(dict(source="Observer log", reg=r.reg, arrival_et=arr, departure_et=dep, from_airport=r.from_airport, to_airport=r.to_airport,
                         aircraft_type_habeas=None, operator_habeas=None, call_sign_in=None, call_sign_out=None, notes=note))
    ledger = pd.DataFrame(rows)
    ledger["visit_date"] = ledger["arrival_et"].map(lambda t: t.strftime("%Y-%m-%d"))
    ledger["weekday"] = ledger["arrival_et"].map(lambda t: t.strftime("%a"))
    ledger["ground_hours"] = ((ledger["departure_et"] - ledger["arrival_et"]).dt.total_seconds() / 3600).round(2)
    ledger = ledger.merge(faa[["reg", "owner", "model", "seats", "cert_issue", "year"]].rename(columns={
        "owner": "registered_owner", "model": "faa_model", "seats": "faa_seats", "cert_issue": "faa_registered", "year": "faa_year_built"}), on="reg", how="left")
    ledger["faa_year_built"] = pd.to_numeric(ledger["faa_year_built"], errors="coerce").astype("Int64")
    # ADS-B check columns (tail seen at KYIP that day, and arrival/departure difference in minutes)
    check = adsb[["date", "reg", "found", "arr_err_min", "dep_err_min"]].rename(columns={
        "date": "visit_date", "found": "adsb_tail_seen", "arr_err_min": "adsb_minus_record_arrival_min", "dep_err_min": "adsb_minus_record_departure_min"})
    ledger = ledger.merge(check.drop_duplicates(["visit_date", "reg"]), on=["visit_date", "reg"], how="left")
    ledger["adsb_tail_seen"] = ledger["adsb_tail_seen"].fillna("not checked")
    # headcounts and log tail differences
    ledger["observed_people_estimate"] = [HEADCOUNTS.get((d, t), "") for d, t in zip(ledger["visit_date"], ledger["reg"])]
    fixed = {(d, new): old for (d, old), new in LOG_TAIL_FIXES.items()}
    for index, row in ledger.iterrows():
        old = fixed.get((row["visit_date"], row["reg"]))
        if old:
            ledger.at[index, "notes"] = f"observer log has {old} for this visit; Habeas record used"
    # flag short stays that ADS-B shows as longer
    short = (ledger["ground_hours"] < 0.25) & (ledger["adsb_minus_record_departure_min"].abs() > 45)
    ledger.loc[short, "notes"] = (ledger.loc[short, "notes"] + "; " + "record shows a stay under 15 minutes, ADS-B shows the aircraft on the ground about an hour longer").str.lstrip("; ")
    ledger["arrival_et"] = ledger["arrival_et"].map(lambda t: t.strftime("%Y-%m-%d %H:%M"))
    ledger["departure_et"] = ledger["departure_et"].map(lambda t: "" if pd.isna(t) else t.strftime("%Y-%m-%d %H:%M"))
    columns = ["visit_date", "weekday", "reg", "arrival_et", "departure_et", "ground_hours", "from_airport", "to_airport", "source",
               "faa_model", "faa_seats", "faa_year_built", "registered_owner", "faa_registered", "aircraft_type_habeas", "operator_habeas",
               "call_sign_in", "call_sign_out", "adsb_tail_seen", "adsb_minus_record_arrival_min", "adsb_minus_record_departure_min",
               "observed_people_estimate", "notes"]
    ledger = ledger.sort_values(["arrival_et", "reg"])[columns].rename(columns={"reg": "tail"})
    ledger.to_csv(OUT, index=False)
    print(f"{len(ledger)} visits written to {OUT}")
    print(ledger.groupby("source").size().to_dict())


if __name__ == "__main__":
    main()
