# Willow Run Airport investigation

## Question

Can the current project data count people deported through Willow Run Airport, especially for January 2025 through the latest complete month?

The answer from the files currently available is no. The project contains departure-related fields, but it does not contain a removals or flight table with a verified Willow Run identifier.

## Where we looked

We inspected the five core Parquet files in `../parquet`:

- `arrests-latest.parquet`
- `detainers-latest.parquet`
- `detention-stays-latest.parquet`
- `detention-stints-latest.parquet`
- `joined-arrests-detention-stays-latest.parquet`

We also searched the County Jails directory and its archive, including the detention spreadsheets, Stata files, facility files, Michigan population files, FOIA documents, inspection reports, and the ZIP archive at the project root. No separate removals, flights, airport movements, or Willow Run files were present.

We reviewed the project [README](README.md), the [Pax implementation plan](PAX_QUESTIONS_IMPLEMENTATION_PLAN.md), the local ICE codebook link at `County Jails/Detention Utilization /ICE Data Code Book Link.docx`, and the Deportation Data Project's [ICE codebook](https://deportationdata.org/docs/ice/codebook.html), [data documentation](https://deportationdata.org/data/ice.html), and [ICE data introduction](https://deportationdata.org/docs/ice/ice-data-preprint.pdf).

For airport and port identities, we checked the FAA pages for [Willow Run](https://www.faa.gov/flight_deck/yip) and [Oakland County International Airport](https://www.faa.gov/flight_deck/ptk), the Oakland County airport page, the [ICE designated ports list](https://www.ice.gov/doclib/nseers/BLISTOFP.pdf), and the [Census Schedule D port-code table](https://www.census.gov/foreign-trade/schedules/d/distcode.html).

## Fields and schema findings

The arrests, stays, stints, and joined arrest/stay files contain `departed_date` and `departure_country`, but none contains `port_of_departure`, an airport code, a flight identifier, or a field naming Willow Run.

`detainers-latest.parquet` is the only local core file with `port_of_departure`. It also contains:

- `departed_date`
- `departure_country`
- `unique_identifier`
- `duplicate_drop_row`
- `detainer_lift_reason`
- `detention_facility` and `detention_facility_code`
- `detainer_prepare_date`

The field is useful for a source audit, but detainers are requests to local, state, and federal jails or prisons. A detainer row is not a removal event. The Deportation Data Project documentation describes the removals table separately: one row per ICE deportation, with `Port of Departure` as the final place from which the person was deported and `Departed Date` as the actual departure/deportation date.

The current detainer Parquet has 740,601 rows. `port_of_departure` is populated for 240,387 rows and identifies 201,791 people. Those are detainer records with a departure field, not a verified removals cohort. The local detainer data has a maximum `departed_date` of August 5, 2026; July 2026 is the latest complete month for the requested analysis period.

## Airport labels and codes found

No local `port_of_departure` value contains `WILLOW`, `YIP`, `KYIP`, `WAYNE`, or `ROMULUS`.

The relevant local values are:

| `port_of_departure` value | Rows | Distinct identified people | Date range |
| --- | ---: | ---: | --- |
| `DETROIT, MI, POE` | 191 | 149 | 2023-01-25–2026-08-04 |
| `DETROIT, MI (AIRPORT), POE` | 65 | 51 | 2022-11-10–2026-07-07 |
| `OAKLAND COUNTY INTERNATIONAL AIRPORT - USER FEE` | 57 | 54 | 2023-02-23–2026-05-13 |

For January 2025 through July 2026, the Detroit labels contain 181 rows and 143 identified people, or 175 rows and 142 people after excluding rows marked `duplicate_drop_row`. The Oakland County airport label contains 51 rows and 49 identified people, unchanged by that duplicate filter.

The Oakland County label is Oakland County International Airport, FAA/IATA `PTK`, in Pontiac/Waterford. It is not Willow Run. The official port-code references distinguish:

- `3807`: Detroit Metro Airport
- `3881`: Oakland/Pontiac Airport
- `3882`: Willow Run Airport, Ypsilanti

Willow Run's aviation identifiers are `YIP` and `KYIP`. The current local data has no `3882`, `YIP`, or `KYIP` field or value, so neither Detroit label nor the Oakland County label can be recoded as Willow Run.

## Why the detainer field cannot answer the question by itself

The Detroit subset includes multiple `detainer_lift_reason` values, including `Booked into Detention`, `Superseding - New Form Issued`, `Detainer Declined by LEA`, `Prosecutorial Discretion`, and `Not Amenable to Removal`. This is evidence that the table is tracking detainer requests and their outcomes. It does not show that every row represents a deportation through the named port, or that the detainer caused the departure.

The Deportation Data Project also warns that its codebook is a work in progress and that recent removals releases have reliability concerns. `unique_identifier` is an anonymized A-number-based person identifier, so counts of people must exclude or separately report rows without identifiers. Repeated removals can produce more than one removal row for one person; event counts and person counts must therefore be reported separately.

## Recommendation for Pax's analysis

The notebook should make this a source-feasibility result before presenting a chart:

1. Show a small source-assessment table listing each local dataset, whether it has `port_of_departure`, whether it has an airport-code field, whether it contains a Willow Run/YIP match, and whether it represents removals or another event type.
2. Report the exact zero-match result for `WILLOW`, `YIP`, `KYIP`, `WAYNE`, and `ROMULUS` in the local core data.
3. Identify the Oakland County International Airport value as `PTK`, and keep it separate from Willow Run.
4. Do not call Detroit-labeled records Willow Run departures. They may refer to Detroit Metro or another Detroit port label, and the local value does not identify the airport precisely enough.
5. Do not produce a zero-valued Willow Run chart. A zero here would mean “no matching value in the available files,” not “no deportations occurred.”

If Pax can provide a removals extract, ICE flight manifest, airport movement log, FOIA release, or a crosswalk from the local port labels to official port codes, the analysis becomes feasible. The minimum useful removals source needs `unique_identifier`, `departed_date`, a departure-port name or code, and enough metadata to distinguish removals from domestic transfers or other movements. A flight-only source can count flights, but it cannot count people unless it contains passenger-level records or a reliable passenger manifest.

With a suitable removals source, the notebook should verify the exact raw values for Willow Run or port code `3882`, restrict dates using actual `departed_date`, and report both removal events (`COUNT(*)`) and distinct identified people (`COUNT(DISTINCT unique_identifier)`). It should include missing-ID counts, duplicate sensitivity, monthly totals, and a note about whether the source is complete or only a subset of all ICE departures.

