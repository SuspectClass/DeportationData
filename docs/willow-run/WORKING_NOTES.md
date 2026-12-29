# Willow Run working notes

Cross-checks, experiments, open questions and next steps that are not part of the published report or its Data and Methods Guide. Taken from `willow_run_pipeline_report.py` on December 29, 2026 (commit `b3ef2e04`). The findings have not been rechecked since, and "Section" numbers are those of the report.

## How Human Rights First counts flights: what is not published

**Not published:** the list of tail numbers or contractors treated as ICE flights, the tracking platforms, how blocked (LADD) registrations are handled, whether dates are UTC or local and departure or arrival, whether a chain of legs is one flight or several, and any downloadable per-flight data or citation terms. Reports from November 2026 say efforts to block flight information have made later months harder to compile; that is secondary reporting that has not been checked against Human Rights First's own text.

## Cross-checks of the flight extract

* **Separate cross-check.** The passenger comparison with BTS T-100 data was done afterward and was not used to decide which rows belong in the extract.

### Passenger-count cross-check from BTS T-100

The BTS T-100 Segment table is monthly, carrier-reported data with origin, destination, carrier, aircraft type, service class, departures performed, seats and passengers. It does not label a flight as ICE and has no flight date, so its best use here is to cross-check routes and obtain monthly passenger-segment totals once the Flight Monitor has identified the flight pattern. The preliminary cross-check used T-100 route pages ([AEX–YIP](https://eflight.com/routes/AEX-YIP) and [YIP–HRL](https://eflight.com/routes/YIP-HRL)), so it is route-page arithmetic and not yet a reproducible extract of the raw T-100 rows.

For January–July 2026 the extract and T-100 align closely on the principal passenger routes:

| Outbound route | Flight Monitor segments | T-100 passenger segments | Assessment |
| --- | ---: | ---: | --- |
| YIP → Alexandria (AEX) | 80 | 4,135 | Counts reconcile after subtracting the August–December 2025 portion from the 12-month YIP→AEX total. |
| YIP → Harlingen (HRL) | 14 | 1,642 | Counts reconcile after separating three HRL→YIP flights and their 129 passengers from the January–July two-way totals. |
| YIP → Indianapolis (IND) | 2 | 105 | One Eastern Air Express segment reported 79 passengers and one Air Wisconsin segment reported 26. |
| YIP → State College (SCE) | 1 | 20 | The April Air Wisconsin outbound segment reported 20 passengers. |
| YIP → Milwaukee (MKE) | 2 | 0 | Empty outbound repositioning segments. |
| YIP → Denver (DEN) | 1 | 0 | Empty outbound repositioning segment; the reverse segment reported six passengers. |

The four clearly passenger-carrying routes account for **at least 5,902 outbound passenger segments** from YIP in January–July 2026. This is not 5,902 unique people and not a detainee count: T-100's passenger field includes everyone aboard who is not flight or cabin crew (so it can include escorts or other non-crew personnel), and repeated transfers can count the same person more than once. Three January–July route groups remain unresolved: two displayed as Killeen, one as Miami and one as Richmond. The dashboard extract gives city labels rather than a verified destination-airport code, and the T-100 route pages do not isolate those dates cleanly.

### Comparison with the Flight Monitor's published reports

The February 2026 report's origin-city and destination-city tables list Ypsilanti at 88 outbound and 79 inbound legs for all of 2025; these totals cover domestic transfers, removals and removal-related legs together. Its May-data report (the cover says June 2026) lists Ypsilanti at 12, 13, 15, 15 and 17 for January through May 2026; the extract has 12, 13, 14, 15 and 17, so March differs by one. Because the published figures cover all three categories and match the extract this closely, the extract may contain all three categories despite its file names. The cause of the March difference has not been investigated.

### Exploratory cross-check with aircraft tracking data

Free aircraft-tracking data were used only to check whether the extract's flights correspond to real aircraft, not as a source for any figure in the report. Results are preliminary and the analysis is not part of this notebook.

* **ADS-B Exchange free samples** (the first day of each month, 2026), compared with the extract's route chains: on seven of eight sampled flight days an aircraft arrived from the extract's previous city, operated by a contractor named in press reports (Air Wisconsin or CSI Aviation CRJ-200s, Eastern Air Express or Eastern 737s, CBG LLC E145s). The eighth day (February 1) did not match, and the next stop matched on only one of two days where it could be checked. The three sampled days with no listed flight showed none of these aircraft.
* **Aircraft on days with no listed flight.** With the owner rule alone, a contractor-owned aircraft was near Willow Run on about 92–95% of listed flight days but also on about two-thirds of 30 randomly chosen days with no listed flight. The owners also fly other work, so aircraft presence does not by itself confirm an extract flight.
* **Source coverage differs.** Free adsb.lol-derived data and OpenSky each missed some flight-day aircraft the other had (for example, an Eastern 737 on August 1 is in OpenSky and ADS-B Exchange but not in adsb.lol), and no source has ground-level coverage at Alexandria, Louisiana.
* **Timing against detention records.** On four days the Michigan book-out and next-facility book-in times were compared with aircraft takeoff times. One day (March 1) fits a single aircraft; on three days the detention times and the aircraft do not agree. The time zone and lag conventions of the detention timestamps are not established.

### Source inventory and best use

| Source | What it can establish | Main limitation | Priority |
| --- | --- | --- | --- |
| Human Rights First ICE Flight Monitor | ICE classification, route chain, flight pattern, historical daily activity | Dashboard data can be revised; the extract lacks tail number, flight number, exact times and passenger count | Primary classification source |
| BTS T-100 Segment | Monthly route, carrier, aircraft, departures, seats, passenger segments | Monthly rather than daily; carrier-reported; not ICE-specific; excludes air taxis and can contain late or erroneous reports | Primary passenger-count cross-check |
| ADS-B receiver networks (OpenSky, ADSB.lol/Exchange, PlaneTrack, map.flights) | Exact date and time, aircraft registration, flight number or call sign, observed route | Historical retention and coverage vary; blocked aircraft and receiver gaps; no passenger count | Primary flight-level verification |
| FlightAware, Flightradar24, RadarBox, FlightStats | Historical flight tracks, call signs, scheduled and actual times, aircraft | Historical access may require payment; no reliable passenger count | Secondary flight-level verification |
| Wayne County Airport Authority operational records | Landing and handling records, known federal activity reports, observation rules, possibly tail numbers and times | Requires the Authority to have retained the record; may need FOIA; manifests may not be held | Local official corroboration |
| ICE/ERO Air Operations and charter records | Mission records, operators, manifests or passenger totals, routing, contracts | FOIA delay and exemptions; personal information redacted; manifest access uncertain | Best direct federal source |
| Deportation Data Project removals table | Person-level removal events with departure date and port of departure | Removal is not the same as a domestic transfer; port values may be imprecise; the project's local copy lacks the removals table | Best person-level removal cross-check |
| Habeas Flight Watch flight-chain file (manual data dump, 2026-12-22) | Takeoff, landing and ground times for each leg of flights through Willow Run, with tail, call sign and next stops, November 2025 to December 2026 | Coverage partial (102 of 174 extract flight days in 2026); provenance and completeness not documented; no passenger information | Primary source for takeoff times |
| Habeas Flight Watch dashboard (30-day airport view) | Per-visit arrival and departure times to the minute, tail number, airports before and after; aircraft type, operator and call sign on a few rows | Transcribed from the page; no bulk download or API verified; 30 days is the widest window verified; drawn from ADS-B Exchange, FAA registrations and public observations, so not independent of those; a stay is an aircraft stop, not evidence of passengers | Primary visit record for the weeks it covers |
| FAA aircraft registry (MASTER and ACFTREF files) | Registered owner, model, seats, year built, by N-number or ICAO hex | Current snapshot; registrant is often a lessor or trustee, not the operator; says nothing about where an aircraft flew | Aircraft identity context |
| Local observer logs, photos, video and vehicle counts | Whether people boarded or exited at YIP; buses and vans; aircraft identity; visible loading | Incomplete observation; no authoritative passenger identity or count | Essential validation and context; the October to December log is used for visits before November 22 |

## Day-level checks against aircraft

* The day-level checks do hold: all 10 days with a mostly Texas-bound batch have a listed Harlingen flight, and no batch was larger than the seats on the aircraft present (see "Aircraft-tracking work" below).

## Aircraft-tracking work and why it fell short

**Question.** Can public aircraft-tracking data tell us which aircraft left Willow Run (KYIP) on a flight day, and so tie a batch of Michigan transfers to a particular flight (and, through the aircraft, to a time of departure)? The date match in the main report needs only the flight extract. This section covers the attempt to go beyond the date. **Result for January to August: not established.** Day-level checks pass; aircraft identification and timing do not. For October to December the later observer log and Habeas record identify the aircraft directly (see the update at the end of this section and Section 7 of the report). Nothing here changes the main report's findings.

**Join key.** The ICAO 24-bit hex address (`icao24`) that every ADS-B source reports is the same value as `MODE S CODE HEX` in the FAA registry file `MASTER.txt` (348 of 348 spot-checked aircraft agreed; compare in lowercase). The FAA file gives registered owner and aircraft model (`ACFTREF.txt`, seats). Caveats: the registered owner is often a lessor or trustee; the file is a current snapshot, so owners change (Air Wisconsin CRJ-200s were re-registered to CSI Aviation on 2026-05-02 and 05-06); ADS-B Exchange's `ownop` field is date-correct but only available in its samples.

### Sources tried

| Source | What it gave | Limits found |
| --- | --- | --- |
| **adsb.lol via the Root Geospatial GeoParquet mirror** (Source Cooperative) | Daily flight tracks. The KYIP tile is `quadkey_z8=03022320`; files are at `https://data.source.coop/root-geospatial/flight-tracks/quadkey_z8=03022320/year=YYYY/month=M/day=D/flights-YYYY-MM-DD.parquet` (about 12.5 MB a day). Columns: `geometry` (x, y), `icao`, `r` (registration), `aircraft_type`, `desc`, `start_t`, `end_t`, `start_height_agl_ft`, `end_height_agl_ft`. Query with DuckDB and `httpfs` (column-pruned reads; no full download). ODbL license. | Misses some flights (N808TJ absent on 2026-08-01; about 5% on the days checked); no file for 2026-05-05 and 05-06; no low-altitude coverage near Alexandria, Louisiana. The raw alternative, daily adsb.lol `globe_history` release tarballs, is about 3.5 GB a day with no index. |
| **OpenSky Network REST API** | Per-airport arrivals and departures with estimated origin and destination airports. OAuth2 client credentials. The fetch used a small script that is not kept in this repository; it cached 131 day-files (about 2.2 MB) outside it. | About 30 credits per call and about 4,000 credits a day; windows of at most 2 days. Estimated origins matched the extract's previous city on about 35 of 66 days. The fetch is incomplete: the quota was exhausted, and three no-listed-flight days (2026-01-09, 07-16, 07-19) and the control days were not fetched. The Trino historical interface needs separate approval. |
| **ADS-B Exchange** | Free samples (`samples.adsbexchange.com`, operations and flights CSVs) for the 1st of each month, including date-correct owner/operator and a `faa_ladd` flag. | Only the 1st of each month; the paid historical archive is sold to enterprises on an annual basis. |
| **FAA aircraft registry** | Owner, model, seats by `icao24` (see above). | Not a source of flights; snapshot, lessor names. |
| **BTS T-100** | Monthly passengers by route. | Monthly route totals only; cannot be matched to days. Used in the main report only as a size check. |
| **airplanes.live, adsb.fi** | None used. | airplanes.live needs a key and its plans are live-only; adsb.fi is live-only with non-commercial terms. |

**LADD.** The FAA's Limiting Aircraft Data Displayed program lets owners ask that tracking sites hide an aircraft. ADS-B Exchange and adsb.lol do not honor it (the ADS-B Exchange samples carry the flag in `faa_ladd`), so LADD does not explain missing aircraft. Human Rights First does not say how it treats LADD aircraft.

### Experiments and results

All experiments detect an aircraft "at KYIP" as position rows within 0.04 degrees of 42.2379 N, 83.5304 W, at or below 100 feet above ground, with at least 5 rows. "Takeoff" below means the aircraft's last such row, converted from UTC to Eastern; it is a proxy and was not validated against known takeoffs. "Airliner" means 40 or more seats in the FAA model table. Book-out is the median Michigan book-out time among that day's transfers.

1. **Owner-based presence.** Aircraft registered to the contractors' known owners (CSI Aviation, Eastern Air Express, CBG, UMB Bank trustee CRJs) were at KYIP on about 92 to 95 percent of flight days, but also on about 67 percent of 30 sampled days with no listed flight. Presence is not diagnostic. A broader owner pattern ("UMB BANK") matched 726 aircraft nationwide and was narrowed, but remained non-specific.
2. **Day-level checks (these hold up).**
   * *Destination against next city.* On the 88 days with 10 or more transfers where the extract lists only Alexandria or Harlingen, the main destination state (Texas versus Louisiana or Mississippi) agrees with the listed next city on 99 percent of days, but a shuffled baseline gives 79 percent (99th percentile 85), so the headline number is mostly the base rate. The informative part: all 10 Texas-majority days list Harlingen, and none of the 77 Alexandria days is Texas-majority. Four days list another next city (Indianapolis on 2026-03-18 and 06-17, State College on 04-08, Richmond on 07-30) while every transfer went to Louisiana or Mississippi, which may be an unlisted flight or a connection.
   * *Capacity.* On the 60 batch days with exactly one candidate aircraft, no batch exceeded the aircraft's seats (CRJ-200 and similar, 55 seats: median 30 transfers, maximum 41; 737, 149 seats: median 50, maximum 75). This is a necessary condition only.
   * *Batch days without a listed flight.* 2026-01-09 (11 transfers), 07-16 (25) and 07-19 (24). Only cargo and charter airliners (USA Jet MD-88s and a 727, a Kalitta 737) appear at KYIP in the adsb.lol data. Possible explanations: a flight missing from the extract, a flight the tracking data missed, or another airport or road transport. Not resolved.
3. **Book-out to takeoff lag, first look (circular).** Using an aircraft list I chose from outside knowledge of the contractors, on the 60 single-candidate batch days the median lag from book-out to takeoff was 3.8 hours, with 77 percent of days between 3 and 5 hours against 43 percent for shuffled pairings (the shuffle pairs each day's book-out with another day's takeoff). Spread within destination facility was as tight as 0.3 to 0.5 hours. Because the list was hand-built and the window chosen after seeing the days, **this is exploratory and should not be cited as a finding.**
4. **Hold-out test (fails).** The rule was fixed before looking at test days: fit the lag per destination facility (pooled median if fewer than 5 days) on batch days before 2026-05-01 with exactly one candidate (38 days); a test day passes if exactly one candidate took off within 1 hour of book-out plus that lag. Test days: batch days from 2026-05-01 (42) and days with 8 to 19 transfers (6). With the hand-built list, 18 of 42 batch days passed, and the shuffled baseline passed about as often (42 percent in both), so the rule carried no information beyond chance. On 20 of the 42 days no listed aircraft was found at KYIP at all, because the fleet changed (owner names, tail numbers, and the CRJ re-registration; other airliners were present on those days).
5. **Owner-free versions (also fail).** Learning the operators from training days (at least 5 days in window and at least 60 percent of days present) found only two (Eastern Air Express, UMB Bank trustee), present on 3 of the 48 test days. Relaxing the thresholds after seeing the training table (not a clean test) gave exactly one match on 27 percent of days; among the 16 days where an operator aircraft was present, 81 percent matched against 62 percent in a shuffle. Learning individual tail numbers found none on 47 of 48 test days.
6. **Book-out to book-in timing (unresolved conflict).** On the 86 batch flight days, within a day the book-out to book-in gap is tight (middle half spans about 0.3 hours) and book-ins cluster within about an hour. The median gap is 2.5 hours for Louisiana and Mississippi and 4.5 hours for Texas, with large variation between days (standard deviation about 1.4 hours). A 2.5-hour median gap cannot be reconciled with a takeoff 3.8 hours after book-out followed by a flight of about 2.5 hours. At least one of these is wrong: the takeoff proxy or the aircraft chosen, the meaning of the book-out time (it may be a record time, not the departure from the facility), or the time zone of the book-in time (not documented). We do not know which.
7. **OpenSky route check.** Estimated origin airports confirmed the extract's previous city on about 35 of 66 days. Not usable as an answer key: an early comparison that treated OpenSky as the truth for the extract was circular and has been discarded, and no false-positive rate was measured because the control-day fetch did not run.

### Why it fell short

1. **Aircraft identity is the bottleneck (for January to August).** The tracking data show many aircraft; nothing in them says which one carried the batch. Owner names are the only handle and they are unstable (lessors, trustees, re-registration), and the fleet rotates tail numbers.
2. **Coverage is uneven.** The free aggregator data miss some flights and some days, and are poor at low altitude away from the Michigan receivers.
3. **The timestamps are not calibrated.** We do not know what book-out and book-in times mean operationally or the time zone convention of book-in times, and we have no ground-truth flight times to calibrate against.
4. **No ground truth.** The only known-answer checks were the extract itself (a curated list with an undocumented date convention) and OpenSky's estimates. Early results used both as answer keys, which overstated the matches.

The scratch scripts used for these attempts (candidate matcher, lag extraction and similar) are not kept in this repository: they were untested, tied to local folders, and none produced a finding. The hold-out test was run inline; it is fully described above.

### Update: further records for October to December

After the experiments above, two further records of which aircraft landed became available: the CSC ICE Watch observer log (October 1 to December 20) and the Habeas Flight Watch dashboard (November 22 to December 20). Their method and checks are described in "Aircraft visit records" in the Data and Methods Guide. What they changed:

* **Aircraft identity is no longer the bottleneck for those months.** The visit table has the tail, times, airports and registered owner for each visit. ADS-B found the logged tail at the field on 92.5 percent of log rows, and about 100 percent for the shuttle once two typos are counted, so the free mirror's coverage of the shuttle is good for those months. It may miss some 737-family aircraft (N808TJ on 2026-08-01, and the November 6 and December 18 entries, though the second was a log typo).
* **The takeoff proxy is accurate.** The last ground row of the aircraft agrees with Habeas and the log to about one minute, so the earlier 3.8-hour book-out lag was probably affected by the aircraft chosen or by what the book-out time means, not by the takeoff proxy.
* **The fleet rotates faster than first thought.** Of 31 runs of the same tail on consecutive logged shuttle days, 24 were one day long; 17 shuttle tails flew in under three months. A tail learned from training days will mostly not be there on test days, which explains the failure of the tail-learning approach in experiment 5.
* **Other aircraft use the field.** Visits by a U.S. Marshals (JPATS) 737 (N28252) and by 737s of Eastern Air Express (N959BP, N804TJ), which the flight extract does not list, show that more than one kind of operation passes through Willow Run. The Habeas record also has a Saturday visit (November 28) that the extract lacks, and the extract has no shuttle segment on October 7 although ADS-B confirms the aircraft landed.
* **Flight chains (December 22 data dump).** The Habeas flight-chain file lists the takeoff of each departure it captured. On the group days with exactly one departure, takeoff followed book-out by a median of about 3.7 hours, and the middle half of lags spanned only about 0.7 hours, against about 2.6 hours when book-out times were paired with takeoffs from random other days (Section 3.1). This settles the question the hold-out test could not: the lag is real, and the earlier failures came from identifying the aircraft, not from the detention timestamps. The book-out to book-in conflict (experiment 6) is unchanged.
* **What it does not change.** The records cover October to December and the detention records January to August, so the book-out to takeoff lag still cannot be tested on the same days, and the book-out to book-in conflict (experiment 6) is unresolved.

## Notes and next steps

### What to try next

Ordered by how much each is expected to help. Items 2 to 4 need little or no new data.

1. **Ask Habeas Flight Watch about the flight-chain file.** A request for history brought the December 22 data dump (`KYIP-habeas-flight-chains-2026-12-22.csv`). Ask how it was built, why it covers 102 of 174 extract flight days in 2026 (February and October are thin), whether fuller records exist, what the first row's call sign `DATE` is, and what the unknown-tail chains are. Meanwhile, repeat the 30-day dashboard capture at least every 30 days (the December 22 capture covers November 22 onward, so the next must happen by about January 20 to avoid a gap), merging on airport, tail and arrival time.
2. **Extend the takeoff-lag analysis once coverage improves.** With fuller flight records, repeat the book-out to takeoff comparison by facility and weekday, include days with several departures by matching destination, and test whether the lag differs for Texas-bound groups. Use the earlier hold-out design (fix the rule on early months, test on later ones, report the shuffled baseline).
3. **Ask Human Rights First** how it dates a flight (departure or arrival date, local or UTC), whether it publishes tail numbers, how it treats LADD aircraft, how its extract differs from the published monthly tables, and whether the dashboard covers segments that picked up people outside Michigan. Also ask why the extract has no segment for the shuttle landing on 2026-10-07 and why the Saturday 2026-11-28 visit is missing; Habeas and ADS-B show both.
4. **Resolve the time-zone and meaning of the detention timestamps.** Check the ICE codebook and documentation, and test against dates with a known flight, before reusing any timing result.
5. **OpenSky fetch (low priority).** The earlier fetch was not completed and now looks unlikely to add much, since the Habeas and observer records cover October to December. The one remaining use is the three days with no listed flight (2026-01-09, 07-16, 07-19), which could be fetched alone after the daily quota resets, with a short script against OpenSky's REST API. Do not treat OpenSky's route estimates as ground truth.
6. **Ask CSC ICE Watch** how they record tails and times (several times match a tracking site to the minute), and to keep the log going, filling in the observation column and headcounts. Dated photographs with a visible tail number remain the one truly independent check on the tracking records, and observed headcounts are the only source for how many people were on a flight.
7. **Fill coverage gaps.** An ADS-B receiver near the field (about $300) would give low-altitude and ground coverage for future dates only; check first whether a feeder already covers the airport. Historical days remain limited to the sources above.
8. **Join removals data by day and destination country**, if the ICE removals records include a departure date, to tie Alexandria and Harlingen batch days to removal days. This is a coarse, independent day-level join.
9. **Public-records requests** (later, outside current scope): Wayne County Airport Authority operations, ramp and landing fees, fuel sales and ground-handling records, and any noise-monitoring or flight-tracking system data. The Authority has said it does not have contracts with ICE and that agreements are between carriers and ICE, so records naming the carriers would matter more than airport contracts.
10. **Cross-check against other flight-count trackers** (for example Witness at the Border's monthly ICE Air statistics) as an independent check on the extract's monthly counts.

**Open questions to carry forward:** why the three large batch days without a listed flight happened; whether the four days listing a next city other than Alexandria or Harlingen had a second flight; what book-out and book-in times mean; and whether the takeoff proxy is valid.

### Known gaps in the flight extract and next steps

1. Obtain or request the raw Human Rights First rows, including flight number or call sign, aircraft registration, exact airports, timestamps, operator and classification notes, and ask the questions listed above. The notes record how the extract is classified and checked, but not the scraper's individual steps (pages visited, selections, parsing). A scrape is also only as complete as what the site displayed; the raw rows would replace it.
2. Download the BTS T-100 Segment records for YIP for 2025–2026 and keep the raw carrier-reported rows, replacing the route-page arithmetic with a reproducible extract and extending the passenger analysis to the latest month.
3. Match each Flight Monitor row to ADS-B history by date, time, call sign and tail number, keeping a match-confidence field and retaining unmatched flights.
4. Add observer-confirmation fields: people seen boarding, people seen exiting, vehicle count and type, photo or video reference, and uncertainty.

### Questions for Human Rights First about the Flight Monitor

What a “flight” is in the dashboard (one leg or a chain); the date and time zone convention; whether airport counts include arrivals and removal-related legs, and what the 165 counts; which tail numbers and contractors are classified as ICE and how non-ICE or empty legs by the same carriers are treated; how flights were counted after the November 2026 blocking; and whether a per-flight dataset, data dictionary and citation wording exist.

### Method lessons for the next attempt

* Fix the rule on training days, then test on days it has not seen, with a shuffled baseline and control days with no listed flight.
* Do not select aircraft by outside knowledge of the operators; learn them from the data or take them from an independent record (see What to try next).
* Report each result with its chance baseline next to it.

### Citing the observer log

Cite it as the CSC ICE Watch observer log, Coalition to Shut the Camps, https://www.shutthecamps.org/.
