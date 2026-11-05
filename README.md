# ICE Deportation & Detention Data Analysis

Jupyter notebooks and Python analysis tools for exploring administrative immigration enforcement, detainer requests, and detention operations using the [Deportation Data Project](https://deportationdata.org) core datasets.

---

## Table of Contents
- [Datasets](#datasets)
- [Obtaining and placing input data](#obtaining-and-placing-input-data)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Notebook Contents](#notebook-contents)
- [Reusable Library (`deportation`)](#reusable-library-deportation)
- [Spreadsheet Exports](#spreadsheet-exports)
- [Running Tests](#running-tests)
- [References](#references)

---

## Datasets

The analysis queries the five core Parquet datasets located in `../parquet`:

| Dataset File | Description | Records | Date Coverage |
| :--- | :--- | :--- | :--- |
| `arrests-latest.parquet` | ICE administrative arrests | ~896,393 | Oct 2022 – Aug 2026 |
| `detainers-latest.parquet` | Detainer requests to state/local jails | ~740,601 | Oct 2022 – Aug 2026 |
| `detention-stays-latest.parquet` | Continuous detention stays (de-duplicated) | ~1,264,756 | May 2004 – Aug 2026 |
| `detention-stints-latest.parquet` | Facility-specific stints and transfers | ~3,202,317 | May 2004 – Aug 2026 |
| `joined-arrests-detention-stays-latest.parquet` | Arrests linked to subsequent detention stays | ~886,369 | Oct 2022 – Aug 2026 |

---

## Obtaining and placing input data

Download the processed ICE files from the [Deportation Data Project ICE data
page](https://deportationdata.org/data/processed/ice). The page provides a
Parquet download (usually as a ZIP archive), and links to the [ICE core data
codebook](https://deportationdata.org/docs/ice/codebook.html). Unzip the five
files listed above into:

```text
/Users/sgifford/Documents/DeportationData/parquet/
```

Keep the filenames exactly as shown in the Datasets table. The code does not
include copies of these large source files and does not recreate them; they
are the processed source data supplied by the Deportation Data Project. If the
project publishes a newer release, download its corresponding five files and
update the inventory dates after checking the schema against the codebook.

The notebook also expects these smaller local reference inputs:

```text
data/ice_criminal_offense_levels_business_rules.tsv
data/geography/us_place_to_county_2020_mcdc.csv
data/geography/mi_place_aliases.csv
data/geography/census_gazetteer_2025/2025_gaz_place_26.txt
data/geography/census_gazetteer_2025/2025_gaz_counties_26.txt
```

The geography files are the downloaded Census/Missouri Census Data Center
references described later in this README; the aliases file is maintained for
this project. The offense TSV is the local tab-separated version of the ICE
offense-level business-rules crosswalk. For the Pax population analysis, also
place the County Jails utilization source at:

```text
County Jails/Detention Utilization /michigan.csv
```

That utilization file is an external local input and cannot be regenerated
from the Deportation Data Project files. The notebook validates every required
path before opening DuckDB and raises an error listing the missing paths and
the download location. The TSV spreadsheet extracts and `exports/EXPORTS.docx`
are generated outputs; rerun the notebook's export cells to recreate them.


## Quick Start

### 1. Install dependencies

Install the locked Python dependencies with [Poetry](https://python-poetry.org/):

```bash
cd /Users/sgifford/Documents/DeportationData/code
poetry config virtualenvs.in-project true --local
poetry sync
```

The committed `poetry.lock` pins the resolved dependency versions. Run project
commands with `poetry run`; there is no need to activate `.venv` manually.
Register the Poetry environment as a Jupyter kernel if it is not already
available:

```bash
poetry run python -m ipykernel install --user \
  --name deportationdata \
  --display-name "Python (DeportationData)"
```

Pandoc is a system dependency used by the notebook to convert
[`EXPORTS.md`](EXPORTS.md) into `exports/EXPORTS.docx`. It is not installed by
pip; on macOS with Homebrew, install it with:

```bash
brew install pandoc
```

The project does not use a separate `exports.txt` dependency file. The
spreadsheet export definitions and conventions are documented in
[`EXPORTS.md`](EXPORTS.md).

### 2. Create or sync the working notebook

The tracked source of truth is [`deportation_data_analysis.py`](deportation_data_analysis.py), in Jupytext percent format. The paired `.ipynb` is a local working copy and is ignored by Git. Create it after a clean checkout with:

```bash
poetry run jupytext --to ipynb --output deportation_data_analysis.ipynb \
  deportation_data_analysis.py
```

If you edit cells in the notebook UI, sync the changes back to the tracked text
source before committing:

```bash
poetry run jupytext --sync deportation_data_analysis.py
```

### 3. Launch Jupyter
```bash
poetry run jupyter lab
# or:
poetry run jupyter notebook deportation_data_analysis.ipynb
```
Select the **`Python (DeportationData)`** kernel in your notebook runner.

### 4. Headless notebook execution

After materializing the local `.ipynb`, execute to a temporary output path:

```bash
poetry run jupyter nbconvert --to notebook --execute \
  deportation_data_analysis.ipynb \
  --output /private/tmp/deportation_oakland_verified.ipynb \
  --ExecutePreprocessor.timeout=300
```

This runs the notebook's export cells and writes the TSVs to the project-level
`exports/` directory. Jupyter starts a local kernel using a loopback socket;
restricted execution environments may need permission to create that socket.

---

## Project Structure

```text
/Users/sgifford/Documents/DeportationData/
├── County Jails/                     # Local reports, FOIA files, and inspection documents
├── parquet/                          # Core Parquet datasets (read-only data layer)
├── exports/                          # Denormalized TSV extracts for spreadsheet review
└── code/                             # Code repository (mirrors NoviDems pattern)
    ├── .venv/                        # Dedicated Python 3.14 virtual environment
    ├── .gitignore                    # Data, venv, and cache exclusions
    ├── pyproject.toml                # Poetry dependencies and tool configuration
    ├── poetry.lock                   # Locked dependency versions
    ├── README.md                     # Project documentation
    ├── EXPORTS.md                    # Spreadsheet export reference
    ├── deportation_data_analysis.py  # Tracked Jupytext percent source
    ├── deportation_data_analysis.ipynb # Local generated notebook (ignored)
    ├── deportation/                  # Reusable library package
    │   ├── __init__.py               # Top-level exports
    │   ├── config.py                 # Paths, codebook mappings, constants
    │   ├── db.py                     # DuckDB in-memory query engine over Parquet
    │   ├── analysis.py               # Pre-built aggregations and table formatters
    │   ├── journeys.py               # Arrest-linked stops, flows, routes, and stage summaries
    │   ├── origins.py                # Place-to-county matching and origin classifications
    │   ├── lag.py                    # Same-stay county-jail-to-North-Lake intervals
    │   ├── population.py             # Daily population coverage and completeness audits
    │   ├── pax.py                    # Pax Questions facility cohorts and paths
    │   ├── baseline_runner.py        # Shared notebook capture and comparison workflow
    │   └── baseline_adapter.py      # DeportationData paths and mirror behavior
    ├── scripts/
    │   └── notebook_baseline.py      # Compatibility entry point
    └── tests/
        └── test_deportation.py       # Pytest unit test suite
```

---

## Notebook Contents

The main analysis source [`deportation_data_analysis.py`](deportation_data_analysis.py) provides seven structured analysis modules. Jupytext materializes it as a local `deportation_data_analysis.ipynb` for notebook editing and execution.

1. **Dataset Inventory & Verification**: Row counts, unique individuals (`unique_identifier`), date ranges, and file sizes.
2. **ICE Administrative Arrests**: Monthly trends (2022–2026), criminality breakdown (Convicted vs. Pending vs. Non-criminal violator), apprehension methods (Custodial, At-Large, 287(g)), and top states.
3. **ICE Detainer Requests**: Detainer issuance by threat level and top receiving correctional facilities.
4. **Detention Stays & Transfers**: Confinement duration distribution (`stay_length_days`), transfer dynamics (`n_stints`), and top national detention facilities.
5. **The Arrest-to-Detention Pipeline**: Detention rates following arrest across criminality and apprehension programs.
6. **Michigan & Calhoun County Focus**: Exploration of Michigan detention facilities, with a deep dive into the Calhoun County Jail in Battle Creek, MI.
7. **Oakland County**: City-based arrest cohort, arrest-linked journey data, a configurable Sankey diagram, ranked routes, jail-specific summaries, detainers, and the planned **Pax Questions** subsection.

### Pax Questions

The **7. Oakland County → Pax Questions** subsection contains the current
analysis of Oakland Jail starts, origins of people entering the four assumed
county ICE jails (Calhoun, Monroe, St. Clair, and Chippewa), Willow Run
departures, time from county jail to North Lake, and county-jail capacity
contribution. Each question has its own notebook subsection. The Oakland
Jail-start, four-county-origin, county-jail-to-North-Lake lag, and detention-capacity
questions have executable first-pass cells; the Willow Run question retains
source-gap documentation.

The main period is January 2025 through each source's latest complete usable
month, with earlier context. Arrest location is the assumed origin geography;
previous detention location is separate. The wider network analyses do not
inherit the Oakland city filter. North Lake's reported 1,800 figure remains an
unverified question, and Willow Run counts require an additional suitable
departure-location source. The plan defines proposed tables/charts, reusable
functions, counting rules, source checks, and acceptance criteria for an agent
to implement. The first reusable Pax Questions helpers are in `deportation/pax.py`:
DuckDB performs the initial facility/date filter, then the small selected cohort
is handled in pandas for sequence logic, joins, lag calculations, and chart
tables. The provisional mapping includes Calhoun (`CALHOMI`), Monroe (`MONROMI`,
`MNROEMI`), St. Clair (`STCLAMI`), Chippewa (`CHIPPMI`), North Lake (`NRLKCMI`),
and Oakland Jail (`OAKLAMI`).

The Willow Run source check found no removals or flight file and no Willow
Run/YIP value in the local core data. `detainers.port_of_departure` includes
Detroit labels and Oakland County International Airport (PTK), which must not
be treated as Willow Run (YIP/KYIP). A defensible Willow Run deportation count
requires a separate removals or flight source.

The detailed source search and field-by-field assessment is documented in
[`WILLOW_RUN_INVESTIGATION.md`](WILLOW_RUN_INVESTIGATION.md).

---

## Reusable Library (`deportation`)

The package provides DuckDB virtual views over Parquet files, enabling SQL queries directly in Python:

```python
from deportation.db import query

# Query 800k+ rows in milliseconds with zero memory bloat
df = query("""
    SELECT 
        apprehension_method_simple, 
        COUNT(*) as arrests
    FROM arrests
    GROUP BY 1
    ORDER BY arrests DESC
""")
```

---

### Arrest-linked journey helpers

```python
from deportation import (
    get_arrest_journeys, summarize_journey_flows, summarize_journey_routes,
)

journeys = get_arrest_journeys(
    landmarks=['OAKLAND COUNTY JAIL, PONTIAC, MI'],
    start_date=None, end_date=None,
)
flows = summarize_journey_flows(journeys, max_stops=3, top_n=4)
routes = summarize_journey_routes(journeys)
```

`journeys` contains one row per stop: apprehension at order zero, then every
recorded detention stint in the linked stay. `person_id` identifies a person;
`journey_id` identifies a source arrest, preserving separate episodes. `stay_id`,
`stint_id`, facility codes, timestamps, geographic fields, and source coordinates
support tracing back to the input files. Date limits filter arrest dates inclusively.

The helpers respect source duplicate flags and join stints on both person and stay
IDs. Missing or tied entry times receive deterministic order and an uncertainty flag.
The source's approximate arrest/stay linkage can place booking before apprehension;
this is flagged, not silently corrected. This is not a person's lifetime history.

Flow widths count journeys; `top_n` groups locations separately at each stage.
Display limits preserve the full underlying table. Explicit endpoint labels distinguish
unlinked arrests, missing stint records, recorded exits, unknown exits, and later
stints omitted from the chart. Routes retain all stops and show median duration only
for stays with a recorded exit and an available duration. The notebook owns the
Oakland cohort dates, exclusion table, chart controls, and Matplotlib rendering.
For a previously filtered arrests DataFrame, use
`get_arrest_journeys(arrest_cohort=oakland_arrests, con=con)` instead of a landmark
list. This matches person ID and source-row coordinates before fetching linked
stints, so shared landmarks cannot expand the cohort. With
`drop_invalid_source_rows=True`, the returned DataFrame reports its excluded
count in `journeys.attrs['excluded_invalid_source_rows']`.

### Most serious conviction code crosswalk

The repository includes the locally converted ICE offense-code crosswalk at
`../data/ice_criminal_offense_levels_business_rules.tsv`. It is a tab-separated
file with `Crime Code`, crime category and NCIC charge fields, the charge label,
parameters, and the default ICE criminal offense level. The notebook loads this
file as `offense_codebook` and shows a bounded join to
`most_serious_conviction_code` in the detention-stays view. The crosswalk is a
reference for interpreting codes; unmatched codes remain visible after the
left join and should not be treated as missing offenses. The notebook pads
numeric-only codes to four characters so values such as `301` match the
detention-data representation `0301`.

### Geographic reference files and Oakland County filtering

The notebook uses these local geographic references when classifying arrest
places:

- [`../data/geography/us_place_to_county_2020_mcdc.csv`](../data/geography/us_place_to_county_2020_mcdc.csv) — the Missouri Census Data Center 2020 place-to-county crosswalk. Its key fields are `State FIPS code`, `State abbreviation`, `Place name`, `Place FIPS code`, `County name`, `County FIPS code`, `Total population (2020 Census)`, and `Percent of place in county`.
- [`../data/geography/census_gazetteer_2025/2025_gaz_place_26.txt`](../data/geography/census_gazetteer_2025/2025_gaz_place_26.txt) and [`../data/geography/census_gazetteer_2025/2025_gaz_counties_26.txt`](../data/geography/census_gazetteer_2025/2025_gaz_counties_26.txt) — 2025 Census Gazetteer place and county references for Michigan, used for name and identifier checks.
- [`../data/geography/mi_place_aliases.csv`](../data/geography/mi_place_aliases.csv) — project-maintained exceptions for arrest-data names that need explicit handling. Columns are `raw_name`, `state_abbreviation`, `canonical_name`, `county_fips`, `match_type`, and `notes`; match types include `census_place_alias` and `township_or_unincorporated`.

Dataset Inventory & Verification loads the crosswalk and aliases as DuckDB
views. `deportation.geography.get_place_county_lookup` normalizes place names
and retains all candidate counties per city key, including counties inherited
by Census-place aliases. It counts counties before any target-county filter.
`get_county_arrests` joins Michigan arrest cities to that small lookup in DuckDB,
selects candidates for `county_fips = '26125'`, and returns a pandas DataFrame
with the original arrest fields, candidate counties, match type, county status,
and exclusion reason. Population percentages are not used to assign arrests.

At the beginning of section 7, `oakland_candidates` is split into
`oakland_arrests` (accepted records), `oakland_ambiguous_arrests` (city keys
matching multiple counties), and `oakland_duplicate_arrests` (source-flagged
duplicates among unambiguous records). The notebook shows every ambiguous
record in a table before the journey analysis. Fenton and Northville are
currently ambiguous; this list is computed from the crosswalk, not hard-coded.
The same date controls apply to all three DataFrames. Missing or unmatched
cities are outside this cohort. No landmark fallback is applied.

The small filtered cohort is managed in pandas. Journey construction uses its
exact source arrests to fetch linked stays and stints from the large Parquet
files with DuckDB, returning another DataFrame. The Sankey cannot reintroduce
excluded arrests through generic landmarks such as `ERO STREET ARREST`.
After the Sankey, the notebook displays full location tables for apprehensions and detention stints 1–3. These tables do not apply the Sankey top-location limit; they show every recorded location with journey counts, unique people, facility codes, and stage shares.
For its apprehension stage, the notebook carries the cohort's normalized
`city_key` into the journey rows and applies project aliases such as
`Pontaic -> Pontiac` before the top-location display limit. Its `Other arrest
locations` node therefore represents less-common normalized Oakland city keys,
rather than capitalization variants of the main cities.
Detainers remain a separate analysis based on facility identifiers and names.
Township aliases retain their explicit county assignments and match types;
these are name-based classifications using 2020 reference geography, not exact
arrest-address geocoding.

## Spreadsheet Exports

The notebook's **Spreadsheet Exports** subsection writes tab-separated files to
the project-level `exports/` directory for review in spreadsheet software. The
file descriptions, row grains, column conventions, and duplicate rules are in
[`EXPORTS.md`](EXPORTS.md). A copy is placed beside the TSV files at
[`../exports/EXPORTS.md`](../exports/EXPORTS.md) for sharing.

## Running Tests

Run the unit test suite from the `code/` directory:

```bash
poetry run pytest
```

The full notebook execution test uses [Papermill](https://papermill.readthedocs.io/)
and is marked as an integration test because it requires the local source data:

```bash
poetry run pytest -m integration tests/test_notebook.py
```

It materializes the tracked Jupytext source under the test's temporary
directory, runs it in a fresh kernel, writes the executed notebook and all
generated artifacts there, and fails on any cell error. It does not overwrite
the project's `exports/` directory.

### Notebook baseline captures and comparison

To capture the notebook and compare its outputs, use unique local directories:

After changing the console entry point, run `poetry install` once to register it
in the virtual environment.

```bash
poetry run deportation-notebook-baseline capture .notebook-baselines/run-1
poetry run deportation-notebook-baseline capture .notebook-baselines/run-2
poetry run deportation-notebook-baseline compare .notebook-baselines/run-1 .notebook-baselines/run-2
poetry run deportation-notebook-baseline html .notebook-baselines/run-1 .notebook-baselines/run-2
```

Captures are immutable and stored under the ignored `.notebook-baselines/`
directory. The runner copies the code into a temporary project mirror, links
the parquet and reference inputs for reading, and writes notebook outputs only
inside the mirror. Each capture contains the executed notebook, all generated
exports, and a manifest with input SHA-256 fingerprints, source revision and
dirty-tree state, Python/Papermill versions, and capture time. Inputs remain
outside the repository. The comparison produces a local HTML review with
line-by-line text/table diffs and side-by-side PNGs, plus a JSON discrepancy
list. TSV row order is ignored, figures are compared by pixels, executed
notebooks are checked for errors, and DOCX content is treated as derived from
Markdown. The older single-run captures remain readable and can still be
compared or verified. Keep captures local because reports and exports may
contain sensitive content. The repeat comparison checks determinism for the
recorded inputs and environment; it does not validate the analysis itself.
When no `.current` or `current` baseline link exists, `repeat` uses the local
Phase 0 capture at `.notebook-baselines/pre-refactor-1` as its starting point.

---

## References

- **ICE Core Data Codebook**: [https://deportationdata.org/docs/ice/codebook.html](https://deportationdata.org/docs/ice/codebook.html)
- **ICE Criminal Offense Levels crosswalk**: [`../data/ice_criminal_offense_levels_business_rules.tsv`](../data/ice_criminal_offense_levels_business_rules.tsv)
- **Methodology Preprint**: [Graeme Blair, David Hausman, Phil Neff](https://deportationdata.org/docs/ice/ice-data-preprint.pdf)
- **Deportation Data Project**: [https://deportationdata.org](https://deportationdata.org)
