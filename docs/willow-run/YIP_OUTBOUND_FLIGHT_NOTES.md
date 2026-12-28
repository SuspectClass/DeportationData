# YIP outbound ICE-flight source notes

## Current extract

The Human Rights First ICE Flight Monitor extract currently supports two local files:

- `yip_outbound_domestic_transfer_flights_by_day_2026.csv`: a complete daily calendar from January 1 through November 30, 2026, with the number of classified outbound domestic-transfer flight segments from Willow Run on each date.
- `yip_outbound_route_segments_by_day_2026.csv`: one row per outbound segment, including the city before YIP, the city after YIP, and the displayed route chain.

The files contain 180 outbound segments from January 1 through November 29, occurring on 174 dates. Six dates have two outbound segments. Monthly totals are in `yip_outbound_monthly_summary_2026.csv`.

The largest displayed next stop is Alexandria, Louisiana (143 of 180 segments), followed by Harlingen, Texas (14). The most common displayed route chains are Milwaukee → Ypsilanti → Alexandria (62) and Alexandria → Ypsilanti → Alexandria (55).

## Reproducible SOP: rebuild the YIP outbound-flight extract

This procedure documents how to recreate the three CSV files from the public Human Rights First dashboard. It is written for either a human researcher or an agent with browser access. The dashboard is an embedded Power BI report and can be revised retroactively, so every run should be treated as a dated snapshot rather than an immutable source release.

### 1. Set the scope before collecting anything

- **Source page:** Human Rights First, [ICE Flight Monitor Interactive Dashboard](https://www.humanrightsfirst.org/ice-flight-monitor-interactive-dashboard).
- **Dashboard page:** `DOMESTIC TRANSFER | 2026`.
- **Location/direction:** flights for which the dashboard's `Departure City` is `Ypsilanti, MI` (Willow Run Airport, `YIP`). Do not count a route that ends at Ypsilanti unless the route also shows a subsequent stop after Ypsilanti.
- **Time window for the current files:** January 1 through November 30, 2026. The dashboard displayed “Data updated through Monday, November 30, 2026” when this procedure was documented.
- **Unit:** an outbound leg after Ypsilanti within a route chain that the Flight Monitor classified as a domestic transfer. This is not a passenger, person, detainee, or unique-flight-chain count.

Record the collection date, the dashboard's displayed “Data updated through” date, the selected dashboard page, location, months, and any anomalies in the notes for every refresh.

### 2. Select and verify the dashboard filters

1. Open the source page and wait for the embedded Power BI report to finish loading.
2. Select the `DOMESTIC TRANSFER | 2026` page. Do not use `TOTAL FLIGHTS | 2020 - YTD`, `DEPORTATION | 2026`, or `FORCED THIRD COUNTRY`.
3. Clear all existing filters.
4. In the `Departure City` location control, select only `Ypsilanti, MI`.
5. Select the target month or months. For the current extract, that is January through November 2026.
6. Confirm that the page still identifies the active location as Ypsilanti before transcribing any values. Power BI cross-filters persist, so an old date, route, or map selection can silently narrow the results.

For an agent reading the page through the browser DOM, enter the embedded report frame first. The useful accessible controls are a listbox named `Month`, a listbox named `Departure City`, a listbox named `Route Segment`, and calendar buttons whose names follow the pattern `January 2026, day 1. # Flights: 1.` The Power BI DOM sometimes exposes both a truncated label and its full accessible label, or repeats the same option text; retain the full route string and deduplicate consecutive identical options.

### 3. Collect the date-and-route rows

For each selected month:

1. Read the calendar after the Ypsilanti departure filter is active. Record every date with one or more flights. Retain zero-flight dates for the later daily calendar, but they do not produce route rows.
2. Select one nonzero date at a time so the other visuals cross-filter to that day.
3. Read every full value in the `Route Segment` visual and its displayed flight count. Do not rely on the map or a visually truncated route label.
4. Remove the date selection before moving to the next date. Recheck that `Ypsilanti, MI` remains the only departure-city selection.
5. Preserve the displayed route text exactly, including the order of cities and the Unicode arrow (`→`).

Parse each route by splitting it on `→` and trimming whitespace. Find `Ypsilanti, MI` in the ordered city list:

- `previous_city` is the city immediately before Ypsilanti, or blank if Ypsilanti is the first displayed city.
- `departure_city` is always `Ypsilanti, MI`.
- `departure_airport` is `YIP`.
- `next_city` is the city immediately after Ypsilanti.
- `route_segment` is the full displayed chain.
- `flights` is the count displayed for that date-and-route combination. In the current extract every row has `flights = 1`; if a future dashboard view reports two identical route chains on the same day, keep one row with `flights = 2` rather than inventing distinctions that the source does not provide.

Exclude a displayed chain if Ypsilanti has no following city. Such a row documents an arrival at YIP, not an outbound YIP segment. If a route contains Ypsilanti more than once, create one record for each occurrence that has a following city and flag it for manual review.

Write the result to `yip_outbound_route_segments_by_day_2026.csv` with this exact column order:

```text
date,previous_city,departure_city,departure_airport,next_city,route_segment,flights
```

Use ISO dates (`YYYY-MM-DD`), UTF-8, RFC 4180-compatible CSV quoting, and stable sorting by date and then route text.

### 4. Build the derived daily and monthly files

Create `yip_outbound_domestic_transfer_flights_by_day_2026.csv` as a complete calendar, including dates with zero outbound segments. For each date, sum `flights` across the route rows. Use this schema:

```text
date,outbound_domestic_transfer_flights
```

Create `yip_outbound_monthly_summary_2026.csv` by grouping the route rows by calendar month. Use this schema:

```text
month,outbound_transfer_flights,to_alexandria_la,to_harlingen_tx,to_other_destinations
```

`outbound_transfer_flights` is the monthly sum of `flights`; the destination columns are based on `next_city`. `to_other_destinations` must equal the monthly total minus the Alexandria and Harlingen columns.

### 5. Run the validation checks

Do not publish or replace an earlier extract until all of these checks pass:

- Every route row has an ISO date, `departure_city = Ypsilanti, MI`, `departure_airport = YIP`, a nonblank `next_city`, and a positive integer `flights` value.
- Splitting `route_segment` on `→` reproduces `previous_city` and `next_city` under the rules above.
- The daily file contains exactly one row for every calendar date in the stated window, including zeroes.
- The sum of `flights` in the route file equals the sum of the daily counts and the sum of the monthly totals.
- The monthly destination categories add back to the monthly total.
- Dates with a daily total greater than one have enough route rows, or route-row `flights` values, to explain the total.
- Compare monthly results with the Flight Monitor's published reports and record discrepancies rather than silently changing the extract to force agreement.

For the current snapshot, the expected control totals are 180 outbound segments on 174 dates, six dates with two segments, 143 segments whose next city is Alexandria, and 14 whose next city is Harlingen. The monthly totals are 12, 13, 14, 15, 17, 14, 19, 21, 19, 18, and 18 for January through November, respectively. These are checksums for this snapshot, not values to hard-code into a future refresh.

### 6. Reproduce the passenger-count cross-check separately

The passenger analysis is a second step and must never be used to decide whether a row belongs in the Flight Monitor extract.

The preliminary cross-check in this file used T-100 route renderings for the airport pairs identified in the dashboard. For each next city, identify and verify the actual destination airport code, keep only the outbound direction from `YIP`, and sum the reported `PASSENGERS` field for the months in scope. Where a route page presents a rolling 12-month or two-way total, subtract the out-of-window months and the reverse-direction rows explicitly. Preserve that arithmetic. For example, the Harlingen calculation removes three `HRL → YIP` flights and their 129 passengers from the January–July two-way total.

For a production refresh, replace the route-page arithmetic with a saved download from the official BTS T-100 Segment table. Retain at least year, month, carrier, origin airport, destination airport, aircraft type, service class, departures performed, seats, and passengers. Filter `ORIGIN = YIP`, match by month, airport pair, carrier, and aircraft where possible, and classify each matched route-month as passenger-carrying, reported empty, or unresolved. T-100 has no operating date and does not identify ICE missions, so it cannot establish which particular dashboard flight carried the reported passengers.

### 7. Preserve provenance and uncertainty

Keep the raw or source-facing capture used for each refresh whenever the interface permits it, along with the three derived CSVs and these notes. Never overwrite a prior snapshot without preserving its collection date. Report the following measures separately in every analysis:

1. flight chains or movements associated with YIP;
2. outbound domestic-transfer segments after YIP;
3. T-100 passenger segments from YIP; and
4. unique people or detainees, if a separate person-level source supports that measure.

Do not convert one measure into another. A dashboard-classified transfer chain may contain an empty ferry leg; a T-100 passenger total may include escorts and repeated movements of the same person; and an arrival at YIP is not an outbound segment.

## Notes & Methods language for a results document

The following text is suitable for a public-facing Notes & Methods section and can be shortened to fit the final publication:

> **Willow Run flight data.** We assembled a dated extract from the public Human Rights First ICE Flight Monitor interactive dashboard, using its 2026 domestic-transfer view and filtering the departure city to Ypsilanti, Michigan (Willow Run Airport, YIP). For every nonzero date, we recorded each full route chain displayed by the dashboard and retained a row only when Ypsilanti was followed by another city. We treated that following leg as an outbound YIP segment. We then created a complete daily calendar, including zero-flight dates, and monthly destination summaries. The resulting files are a transcription of what the dashboard displayed when collected, not an official data release from Human Rights First. The Flight Monitor notes that its identifications are assembled from multiple sources and may be revised retroactively.
>
> **What the flight count means.** A flight in this analysis is an outbound segment within a route chain that the Flight Monitor classified as a domestic transfer. It is not a count of people, unique detainees, or complete flight chains, and it does not by itself prove that passengers were aboard the leg leaving YIP. A route ending at Ypsilanti was excluded because it represents an arrival rather than an outbound segment. If two different outbound route segments occurred on the same date, both were counted.
>
> **Passenger cross-check.** We compared the dashboard-identified airport pairs with monthly carrier-reported passenger data from the U.S. Department of Transportation's Bureau of Transportation Statistics T-100 Segment table. T-100 reports origin, destination, carrier, aircraft, departures, seats, and passengers, but not the individual operating date or whether a flight was an ICE mission. We therefore used T-100 only as a route-level and month-level cross-check. A T-100 passenger segment is one person's travel on one nonstop leg; it is not necessarily a unique person or a detainee, and the field can include escorts or other non-crew personnel. Repeated transfers can count the same person more than once. Zero-passenger T-100 legs were retained as evidence of possible ferry or repositioning movements rather than being treated as missing data.
>
> **Limitations and reconciliation.** The dashboard is dynamic, and later revisions may change historical results. Its city labels do not always identify the exact airport, while T-100 is monthly and carrier-reported and does not cover every type of operator. We retained unresolved city-to-airport matches as unresolved rather than assigning an airport by assumption. We also kept three measures distinct: flight activity associated with Willow Run, outbound segments from Willow Run, and reported passenger segments. Differences among those measures are expected and should not be resolved by treating them as interchangeable.

## Important counting distinction

These are outbound flight **segments in flight chains that the ICE Flight Monitor classified as domestic transfer flights**. They are not counts of people, and they do not by themselves prove that detainees were aboard the segment leaving YIP.

That distinction matters. Bureau of Transportation Statistics T-100 data report zero passengers on both YIP → Milwaukee segments in the twelve months through July 2026, and zero passengers on the April 2026 YIP → Denver segment. Those appear to be ferry or repositioning legs even though the broader flight chain was classified as an ICE transfer flight.

The 162 outbound segments in this extract for January–October are three fewer than the 165 domestic transfer flights publicly reported “at Willow Run” for the same period. The most likely explanation is scope: the public number counts flight movements or flight chains associated with YIP, while this extract requires a displayed segment after YIP and can omit an arrival whose route ends at YIP. This remains a working explanation until the underlying dashboard export is checked directly.

## Passenger-count cross-check from BTS T-100

The official BTS T-100 Segment table is monthly carrier-reported data. It includes origin, destination, carrier, aircraft type, service class, departures performed, seats, and passengers. It does not label a flight as ICE and does not provide a flight date. The best use here is to cross-check routes and obtain monthly passenger-segment totals after ICE Flight Monitor has identified the relevant flight pattern.

For January–July 2026, the ICE Flight Monitor extract and T-100 align closely on the principal passenger routes:

| Outbound route | ICE Flight Monitor segments | T-100 passenger segments | Assessment |
| --- | ---: | ---: | --- |
| YIP → Alexandria (AEX) | 80 | 4,135 | Counts reconcile after subtracting the August–December 2025 portion from the 12-month YIP→AEX total. |
| YIP → Harlingen (HRL) | 14 | 1,642 | Counts reconcile after separating three HRL→YIP flights and their 129 passengers from the January–July two-way totals. |
| YIP → Indianapolis (IND) | 2 | 105 | One Eastern Air Express segment reported 79 passengers and one Air Wisconsin segment reported 26. |
| YIP → State College (SCE) | 1 | 20 | The April Air Wisconsin outbound segment reported 20 passengers. |
| YIP → Milwaukee (MKE) | 2 | 0 | Empty outbound repositioning segments. |
| YIP → Denver (DEN) | 1 | 0 | Empty outbound repositioning segment; the reverse segment reported six passengers. |

The four clearly passenger-carrying matched routes therefore account for **at least 5,902 outbound passenger segments** from YIP in January–July 2026. This is not 5,902 unique people and not a detainee count. T-100's passenger field includes everyone aboard who is not flight or cabin crew, so it can include escorts or other non-crew personnel. Repeated transfers can also count the same person more than once.

Three January–July route groups remain unresolved in the passenger cross-check: two displayed as Killeen, one displayed as Miami, and one displayed as Richmond. The dashboard extract provides city labels rather than a verified destination-airport code, and the T-100 route pages do not isolate those dates cleanly.

## Source inventory and best use

| Source | What it can establish | Main limitation | Priority |
| --- | --- | --- | --- |
| Human Rights First ICE Flight Monitor | ICE classification, route chain, flight pattern, historical daily activity | Dashboard data can be revised; current extract lacks tail number, flight number, exact times, and passenger count | Primary classification source |
| BTS T-100 Segment | Monthly route, carrier, aircraft, departures, seats, passenger segments | Monthly rather than daily; carrier-reported; not ICE-specific; excludes air taxis and can contain late or erroneous reports | Primary passenger-count cross-check |
| ADS-B receiver networks (OpenSky, ADSB.lol/Exchange, PlaneTrack, map.flights) | Exact date/time, aircraft registration, flight number/call sign, observed route | Historical retention and coverage vary; blocked aircraft and receiver gaps; no passenger count | Primary flight-level verification |
| FlightAware, Flightradar24, RadarBox, FlightStats | Historical flight tracks, call signs, scheduled/actual times, aircraft | Historical access may require payment; no reliable passenger count | Secondary flight-level verification |
| Wayne County Airport Authority operational records | Landing/handling records, known federal activity reports, observation rules, potentially tail numbers and times | Requires the Authority to retain the relevant record; may need FOIA; passenger manifests may not be held | Local official corroboration |
| ICE/ERO Air Operations records and charter records | Mission records, operators, manifests or passenger totals, routing, contracts | FOIA delay and exemptions; personally identifying information will be redacted; manifest access uncertain | Best direct federal source |
| Deportation Data Project removals table | Person-level removal events with departure date and port of departure | Removal is not the same as a domestic transfer; port values may be imprecise; current local project copy lacks the removals table | Best person-level removal cross-check |
| Local observer logs, photos, video, and vehicle counts | Whether people boarded or exited at YIP; buses/vans; aircraft identity; visible loading | Incomplete observation and no authoritative passenger identity/count | Essential validation and context |

## Recommended next steps

1. Obtain or request the raw Human Rights First rows, including flight number/call sign, aircraft registration, exact airports, timestamps, operator, and classification notes.
2. Download the BTS T-100 Segment records for YIP for 2025–2026 and preserve the raw carrier-reported rows locally. This will replace the current route-page arithmetic with a reproducible extract and extend the passenger analysis through the latest available month.
3. Match each ICE Flight Monitor row to ADS-B history by date, time, call sign, and tail number. Keep a match-confidence field and retain unmatched flights.
4. Add observer-confirmation fields: people seen boarding, people seen exiting, vehicle count/type, photo/video reference, and uncertainty.
5. Keep three measures separate in every output: flight chains involving YIP, outbound segments from YIP, and passenger segments reported from YIP. None is automatically a count of unique detainees.

## Sources

- Human Rights First, ICE Flight Monitor interactive dashboard and methodology: https://www.humanrightsfirst.org/ice-flight-monitor-interactive-dashboard
- Human Rights First, ICE Flight Monitor reports and methodology: https://www.humanrightsfirst.org/ice-flight-monitor
- Bureau of Transportation Statistics, T-100 tables: https://www.transtats.bts.gov/Tables.asp?QO_VQ=EEE
- Bureau of Transportation Statistics, T-100 Segment fields: https://www.transtats.bts.gov/DL_SelectFields.aspx?QO_fu146_anzr=Nv4+Pn44vr45&gnoyr_VQ=FMG
- Deportation Data Project ICE codebook: https://deportationdata.org/docs/ice/codebook.html
- T-100 route rendering used for the preliminary cross-check: https://eflight.com/routes/AEX-YIP and https://eflight.com/routes/YIP-HRL
