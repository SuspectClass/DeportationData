"""Shared constants for rendering the Willow Run report (used by the notebook and the baseline adapter)."""

REPORT_STEM = "ANALYSIS-WILLOW-RUN"
EXPORTS_SUBDIR = "analysis-willow-run"

# Alt text for each report figure, keyed by PNG file name.
FIGURE_ALT: dict[str, str] = {
    "willow_run_flights_by_month.png": "Monthly outbound ICE flight segments from Willow Run Airport in 2026, by next stop, and flight days by weekday",
    "willow_run_michigan_transfers_and_flights.png": "Daily number of people leaving Michigan detention for distant states, stacked by facility, above a strip marking Willow Run flight days",
    "willow_run_pipeline_map.png": "Map of transfers from Michigan facilities through Willow Run Airport to detention facilities in Louisiana, Mississippi and Texas, with a Michigan close-up",
    "willow_run_pipeline_sankey.png": "Sankey diagram following transfers from Michigan facilities through Willow Run Airport to the next facility and the recorded destination country",
    "willow_run_days_to_departure.png": "Distribution of days from leaving Michigan to a recorded departure from the United States, and the most common recorded destination countries",
    "willow_run_aircraft_visits.png": "Timeline of aircraft visits to Willow Run from October to December 2026, one bar per visit across the day, showing the regular morning Alexandria shuttle and a few irregular visits by other aircraft",
    "willow_run_operators.png": "Stacked bars of monthly departures from Willow Run by call sign: TYSON from November 2025 to March 2026, then AWI from March 2026 onward",
    "willow_run_takeoff_lag.png": "Histogram of the hours between the median book-out time on a group day and the takeoff time of the Willow Run flight that day, concentrated between three and four hours",
    "willow_run_origin_facilities.png": "Bar chart of people leaving each of the main Michigan detention facilities for distant states on flight days, with each facility's distance from Willow Run and the share of large-group days it took part in",
    "willow_run_batch_calendar.png": "Calendar strip of days from January to early August 2026, showing which days had 20 or more people leaving Michigan detention for distant states, with a marker for listed Willow Run flights",
    "willow_run_watch_window_chances.png": "For Sundays, Tuesdays, Wednesdays and Thursdays since May 1, the share of days on which at least five people were booked out of North Lake during a 2-hour or 4-hour watch, by start time",
    "willow_run_book_out_times.png": "Dots showing the median book-out time on each day with a batch, for North Lake and Calhoun County since May 1 and for North Lake in earlier months",
    "willow_run_match_rate.png": "Share of days with a Willow Run flight for all days, days with few transfers, and days with 20 or more people leaving Michigan",
}
