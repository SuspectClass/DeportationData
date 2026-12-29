# SOP: the Michigan detainer agency file

`data/geography/mi_detainer_agencies.csv` assigns each Michigan facility code in ICE's detainer records to an
agency, an agency type and a county, and says whether it is compared. The Michigan and Oakland vs. Washtenaw
detainer reports group requests by it.

It is built by `deportation/generate_mi_detainer_agencies.py`: rules on the facility's name and city, plus the
exceptions in `data/geography/mi_detainer_agency_overrides.csv`, for the cases the rules get wrong. Change the rules
or the exceptions, not the file. Both files are data: they live under the data folder, not in Git.

## When to update

When a new ICE release has a facility code the file lacks. Both reports stop with
`Facility codes missing from the agency reference file` and list the codes.

## Steps

1. See what a rebuild would change: `poetry run poe generate-mi-detainer-agencies`
2. Check every new code and every changed value (see below).
3. Where the rules get one wrong, add a row to the exceptions file with its reason, and repeat from step 1.
4. Write the file: `poetry run poe generate-mi-detainer-agencies --write`
5. In `data/input_sources.csv`, update the file's `sha256` (`shasum -a 256 <file>`) and `captured_utc`.
6. Run both reports and compare them with the earlier ones. Explain any change in their numbers.
7. Add a line under "Reviews" below.

Rows keep their order, new codes are added at the end, and a code that has left the data keeps its row.

## Exceptions file

| `key_type` | `key` | Other columns |
| :--- | :--- | :--- |
| `facility` | ICE facility code | `agency_name`, `agency_type` and `county` replace what the rules give; blank leaves it; `county` of `none` clears it |
| `city` | ICE's city name, capital letters only | `county` is where to look that city up |

`reason` is required. Agency types are `county_jail_sheriff`, `municipal_police`, `state_police` (all compared),
`state_corrections`, `federal_or_contract` and `unresolved` (not compared).

## Review checklist

A person or an AI agent may review. Record which.

- **Type:** is it really a local agency? Names alone mislead: ICE hold rooms, state prisons called "regional",
  and local lockups called "detention center".
- **County:** does it match the facility's city, especially for townships and places in two counties?
- **Same agency:** are codes for one agency grouped under one `agency_name`?
- **Look it up** when the name does not settle it. Mark it `unresolved` if the sources disagree.

## Reviews

| Date | Reviewer | Scope | Result |
| :--- | :--- | :--- | :--- |
| 2026-12-29 | AI agent (Claude) | All 161 codes: type, county and grouping, from names and cities; web searches for the doubtful ones | Counties and grouping look right. Some agency types to be corrected |
| 2026-12-29 | AI agent (Claude) | Those agency types | Corrected: Detroit Detention Center, two holdrooms, Chippewa Regional, North Lake |
