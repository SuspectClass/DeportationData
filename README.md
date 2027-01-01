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
- [Shared library](#shared-library)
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

The five files are the processed ICE files from the [Deportation Data Project ICE data
page](https://deportationdata.org/data/processed/ice), which also links to the [ICE core data
codebook](https://deportationdata.org/docs/ice/codebook.html). Which release a run used, and the exact link each file
came from, are recorded in `data/input_sources.csv` in the data folder (see below), not here: each of the five is a
`type = link` row with its pinned URL and SHA-256. `poe data pull` fetches them and checks every byte, and they are
not stored in the Google Drive data publication. To place them by hand instead, put the five files into:

```text
<data folder>/parquet/
```

The data folder is the parent of this repository's checkout (the folder that
contains `code/`, `parquet/`, `data/` and `County Jails/`).

Keep the filenames exactly as shown in the Datasets table. The code does not
include copies of these large source files and does not recreate them; they
are the processed source data supplied by the Deportation Data Project. If the
project publishes a newer release, download its corresponding five files, check the schema against the codebook, and
update their rows in `data/input_sources.csv` (`release`, `download_url`, `captured_utc`, `sha256`) and the inventory
dates above.

### Where each input came from: `data/input_sources.csv`

Keep a hand-maintained `input_sources.csv` in the `data/` folder under the input root (beside the other small reference files), one
row per input file. A run refuses an input that has no row, or whose bytes no longer match its row, and records,
in the run's `manifest.json` under `input_sources`, where each file it read came from (everything but the hash, which
`inputs` already holds), so the manifest alone says what to download and what the download must hash to. The file itself
is an input of the run too (its hash is in `inputs`, and it needs no row of its own), so it is published with the data and
fetched with it, and a rerun starts from the same table.

Only `source_file`, `capture_basis` and `sha256` are required. The other columns may be left out, and a column with a name
not listed here is ignored, unless it looks like a misspelling of a listed one (then the run stops and says which).

| Column | What to put |
| :--- | :--- |
| `source_file` | The path under the data folder, as in `manifest.json` (`parquet/arrests-latest.parquet`) |
| `type` | `stored` (or blank): the file lives in the data folder. `link`: the file is too large or not ours to store, so it is fetched again from its `download_url` (an `https://` link; the `sha256` is what the download must be) |
| `title` | A readable name for the file (`ICE detainer requests`), for the guide's list of the inputs |
| `publisher` | Who publishes or made it (`Deportation Data Project`) |
| `description` | One public sentence: what the file is and what the report uses it for |
| `release` | Which release or version of the source, in words (for example `Oct 2022 – Aug 2026`) |
| `download_url` | The link the file itself came from; blank for a file made by hand |
| `landing_url` | The page that links to it |
| `captured_utc` | When you downloaded or made it, ISO 8601 with an offset (`2026-09-19T15:55:47+00:00`) |
| `capture_basis` | How you know where it came from; required, even for a file made by hand (for example `recorded by the person who downloaded it; not an independently verified publication time`, or `made by hand from the county's list`) |
| `processing` | What was done to the source to make this file (converted from a PDF, generated by a script, edited by hand); blank if it is exactly what the source published |
| `license` | The terms the source gives for using or sharing it, in words, with a link if there is one |
| `notes` | Anything else worth keeping, for you (a reminder, who to ask); not for the guide |
| `sha256` | The file's SHA-256 (the manifest records it; `shasum -a 256 <file>`) |

When you download a newer release, replace the file, then update its row (`release`, links, time and `sha256`) in
the same step; the run's refusal ("is not the file data/input_sources.csv describes") is the reminder.

#### Large or restricted inputs: `type = link`

A file marked `link` is not stored with the published data (the five Parquet files are large, and some inputs, such as
Vera's, may not be redistributed). `poetry run poe data push` leaves it out and records its `download_url`, `sha256` and
size in `data-publication.json`; `poetry run poe data pull --to <new folder>` then downloads every stored file from the
location and every link from its URL, and refuses any download whose SHA-256 differs from the one recorded. Use a link
that names a fixed version (for the Deportation Data Project, a commit SHA), so it keeps serving the same bytes.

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
the download location. The TSV spreadsheet extracts and `exports/analysis-1/EXPORTS.docx`
are generated outputs; rerun the notebook's export cells to recreate them.


## Quick Start

### 1. Install dependencies

Install the locked Python dependencies with [Poetry](https://python-poetry.org/):

```bash
cd <data folder>/code    # this repository's checkout
poetry config virtualenvs.in-project true --local
poetry sync
```

The committed `poetry.lock` pins the resolved dependency versions. Run project
commands with `poetry run`; there is no need to activate `.venv` manually.

To drop the `poetry run` prefix and type commands as `poe execute ...`, activate
the environment in the shell you work in:

```bash
eval $(poetry env activate)
```

The prompt then shows the environment's name, and `deactivate` leaves it. Poetry 2.x
no longer has `poetry shell`, so this is its replacement. Activate it again in each new
terminal, or make the shorter form permanent with a shell alias
(`alias poe='poetry run poe'`). A worktree shares the main checkout's `.venv`
through a symlink, so activate the environment from the checkout you are running in.

Remove a worktree with `poetry run poe worktree-remove PATH` from the main checkout (PATH is the
worktree's folder), not with a bare `git worktree remove`. It unlinks the worktree's `.venv`
symlink (the main checkout's environment is left alone), removes any Poetry environment made for
the worktree, then removes the worktree. It keeps the branch; add `--delete-branch` once it is
merged. Run it from outside the worktree. It refuses, removing nothing:

- uncommitted changes (`--force` removes them anyway);
- a detached HEAD whose commit is on no branch (`--force` removes it anyway);
- a locked worktree (run `git worktree unlock PATH` first);
- a worktree with no `pyproject.toml` of its own;
- a worktree folder that is already gone (run `git worktree prune`).

Git-ignored files in the worktree are deleted without asking, including its `.snapshots/`,
`exports/` and `published/`, so copy out anything you want first.
Register the Poetry environment as a Jupyter kernel if it is not already
available:

```bash
poetry run python -m ipykernel install --user \
  --name deportationdata \
  --display-name "Python (DeportationData)"
```

Pandoc is a system dependency used by the notebook to convert
[`EXPORTS.md`](EXPORTS.md) into `exports/analysis-1/EXPORTS.docx`. It is not installed by
pip; on macOS with Homebrew, install it with:

```bash
brew install pandoc
```

The project does not use a separate `exports.txt` dependency file. The
spreadsheet export definitions and conventions are documented in
[`EXPORTS.md`](EXPORTS.md).

### 2. Create or sync the working notebooks

The tracked sources of truth are [`pax_report.py`](pax_report.py),
[`oakland_cafe_report.py`](oakland_cafe_report.py),
[`macomb_county_report.py`](macomb_county_report.py),
[`novi_report.py`](novi_report.py),
[`michigan_ice_detainer_responses_report.py`](michigan_ice_detainer_responses_report.py), and
[`ice_detainer_responses_oakland_vs_washtenaw_report.py`](ice_detainer_responses_oakland_vs_washtenaw_report.py), in Jupytext percent
format. Their paired `.ipynb` files are local working copies ignored by Git.
Create any that are missing after a clean checkout (an existing copy is kept) with:

```bash
poetry run poe materialize
```

If you edit cells in the notebook UI, sync the changes back to the corresponding
tracked text source before committing:

```bash
poetry run poe sync
```

Both cover every report; `--report <id>` picks one.

### 3. Launch Jupyter
```bash
poetry run poe notebook
# or one report:
poetry run poe notebook --report analysis-cafe
```
This opens the working copies in JupyterLab, creating any that are missing.
Select the **`Python (DeportationData)`** kernel in your notebook runner.

### Using VS Code

Each checkout or worktree needs its own setup. In its folder, run:

```bash
poetry sync
poetry run poe vscode
```

1. Install the Python, Jupyter, Jupytext Sync, Ruff and Mypy Type Checker extensions (`poe vscode` prints
   their ids).
2. Open the folder in VS Code. From the Command Palette, run **Python: Select Interpreter** and choose the
   interpreter whose path `poe vscode` printed, then run **Developer: Reload Window**. In a worktree that
   is the `.venv` symlink to the main checkout's environment.
3. If the `.ipynb` files do not exist yet, create them as in step 2 above.
4. Open a `.ipynb` and choose the same interpreter as its kernel.

Jupytext Sync keeps the `.py` and `.ipynb` paired files in step when you save either one. Without it, VS Code
does not synchronize them: save the notebook, then run `poetry run poe sync`.

`poe vscode` writes `.vscode/settings.json`, which Git ignores, and keeps any other settings already in it.
It turns off Pylance's error reporting, so the Problems panel shows what Ruff and Mypy report under this
project's configuration. `poetry run poe check-static` runs the checks the commit hook runs.

### 4. Headless notebook execution

The snapshot tool executes the report notebooks in fresh kernels. To run one notebook manually, first materialize its `.ipynb` and use:

```bash
poetry run jupyter nbconvert --to notebook --execute \
  pax_report.ipynb \
  --output /private/tmp/pax_report_verified.ipynb \
  --ExecutePreprocessor.timeout=300
```

This writes that report's TSVs and figures to `exports/analysis-1/`. The CAFE
notebook writes to `exports/analysis-cafe/`.
Jupyter starts a local kernel using a loopback socket;
restricted execution environments may need permission to create that socket.

---

## Project Structure

```text
<data folder>/
├── County Jails/                     # Local reports, FOIA files, and inspection documents
├── parquet/                          # Core Parquet datasets (read-only data layer)
├── exports/                          # One folder per report: exports/<report id>/
└── code/                             # Code repository (mirrors NoviDems pattern)
    ├── .venv/                        # Dedicated Python 3.14 virtual environment
    ├── .gitignore                    # Data, venv, and cache exclusions
    ├── pyproject.toml                # Poetry dependencies and tool configuration
    ├── poetry.lock                   # Locked dependency versions
    ├── README.md                     # Project documentation
    ├── EXPORTS.md                    # Spreadsheet export reference
    ├── pax_report.py                # Tracked Pax Jupytext percent source
    ├── pax_report.ipynb             # Local generated notebook (ignored)
    ├── oakland_cafe_report.py       # Tracked Oakland County report source
    ├── oakland_cafe_report.ipynb    # Local generated notebook (ignored)
    ├── macomb_county_report.py      # Tracked Macomb County report source
    ├── macomb_county_report.ipynb   # Local generated notebook (ignored)
    ├── michigan_ice_detainer_responses_report.py  # Tracked Michigan ICE detainer responses report source
    ├── ice_detainer_responses_oakland_vs_washtenaw_report.py  # Tracked Oakland vs. Washtenaw ICE detainer responses report source
    ├── deportation/                  # Reusable library package
    │   ├── __init__.py               # Top-level exports
    │   ├── config.py                 # Paths, codebook mappings, constants
    │   ├── db.py                     # DuckDB in-memory query engine over Parquet
    │   ├── analysis.py               # Pre-built aggregations and table formatters
    │   ├── journeys.py               # Arrest-linked stops, flows, routes, and stage summaries
    │   ├── locality_reports.py       # Locality cohort and journey calculations
    │   ├── origins.py                # Place-to-county matching and origin classifications
    │   ├── lag.py                    # Same-stay county-jail-to-North-Lake intervals
    │   ├── population.py             # Daily population coverage and completeness audits
    │   ├── pax.py                    # Pax Questions facility cohorts and paths
    │   ├── commands.py               # The `snapshot` command, from CivicNotebookTools
    │   └── project_snapshot.py       # This project's snapshot adapter
    └── tests/
        └── test_deportation.py       # Pytest unit test suite
```

---

## Notebook Contents

The standalone report notebooks are [`pax_report.py`](pax_report.py),
[`oakland_cafe_report.py`](oakland_cafe_report.py), and
[`macomb_county_report.py`](macomb_county_report.py),
[`novi_report.py`](novi_report.py),
[`michigan_ice_detainer_responses_report.py`](michigan_ice_detainer_responses_report.py) (how agencies
respond to ICE detainer requests, from `deportation/refusals.py`) and
[`ice_detainer_responses_oakland_vs_washtenaw_report.py`](ice_detainer_responses_oakland_vs_washtenaw_report.py) (Washtenaw and
Oakland detainer acceptance and detention, on the same refusal measures). Each runs independently;
the Oakland and Macomb reports share the tested city-based arrest cohort and
canonical linked journey calculation through `deportation/locality_reports.py`.

- **Pax report:** detention-network origins, Oakland County Jail starts,
  Willow Run source assessment, same-stay North Lake lags, and population
  comparisons for selected county jails and North Lake.
- **Oakland CAFE report:** Oakland County Jail detainer volume and dispositions,
  criminality classifications, Oakland County arrests and local-jail evidence,
  and linked arrest-to-detention journeys.
- **Macomb County report:** mirrors the six Oakland report questions using
  Macomb County FIPS `26099`, detainer facility code `MACCOMI`, and the exact
  arrest landmark `MACOMB COUNTY JAIL, MT. CLEMENS, MI`. The notebook documents
  the source-label and location assumptions for review; the report artifacts
  are written under `exports/analysis-macomb/`.
  The findings and reader FAQ are in `ANALYSIS-MACOMB.md` and `.docx`.
  Supporting data references, detailed methods, column definitions, and
  derivations are in `Macomb_County_Data_and_Methods_Guide.md` and `.docx`,
  generated by the same notebook run.
- **Novi report:** who ICE detains in the city of Novi, including from police
  custody, and what happens to them next. The city is described in the notebook
  (`deportation/city_detentions.py` does the selection); the report artifacts are
  written under `exports/analysis-novi/`.

### Pax Questions

The Pax notebook contains the current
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
- [`../data/geography/mi_detainer_agencies.csv`](../data/geography/mi_detainer_agencies.csv) — the agency, agency type and county for each Michigan facility code in the detainer records; see the [SOP](docs/reference-data/mi-detainer-agencies.md).

Dataset Inventory & Verification loads the crosswalk and aliases as DuckDB
views. `deportation.geography.get_place_county_lookup` normalizes place names
and retains all candidate counties per city key, including counties inherited
by Census-place aliases. It counts counties before any target-county filter.
`get_county_arrests` joins Michigan arrest cities to that small lookup in DuckDB,
selects candidates for `county_fips = '26125'`, and returns a pandas DataFrame
with the original arrest fields, candidate counties, match type, county status,
and a note when the city matches multiple counties. Population percentages are
not used to assign arrests.

In the shared Oakland cohort section, `oakland_candidates` is split into
`oakland_arrests` (all matched, nonduplicate records),
`oakland_ambiguous_arrests` (the subset whose city matches multiple counties),
and `oakland_duplicate_arrests` (source-flagged duplicates). Ambiguous records
are included in every matching county cohort, so county totals can overlap and
must not be summed as unique arrests. The notebook shows those records in an
audit table before the journey analysis. Fenton and Northville are current
examples; this list is computed from the crosswalk, not hard-coded. Missing or
unmatched cities are outside the cohort. No landmark fallback is applied.

The small filtered cohort is managed in pandas. Journey construction uses its
exact source arrests to fetch linked stays and stints from the large Parquet
files with DuckDB, returning another DataFrame. The Sankey cannot add arrests
that were not selected by the city match through generic landmarks such as
`ERO STREET ARREST`.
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

## Running a report as a sealed run

`poe execute` runs one report from the top in a fresh kernel and puts its files, sealed with a
`manifest.json`, in the report's one folder, `exports/<report id>/` (the same folder an interactive session
writes to; there are no timestamped copies):

```bash
poetry run poe clean-exports --report analysis-macomb                  # first: removes ../exports/analysis-macomb
poetry run poe execute --report analysis-macomb --output-root ../exports
poetry run poe compare-exports <an earlier sealed folder>              # compare a run with the report's exports
```

Read before running it:

- Without `--report`, `execute` runs every report, each replacing the files of its own exports folder.
  `clean-exports` deletes, so it refuses without `--report`.
- `--output-root DIR` writes to `DIR/<report id>/`; `build-and-publish` takes it too, and then builds and publishes
  from there, leaving `exports/` alone. `--input-root`, `--parameters`, `--no-git`, `--no-lock-check` and
  `--timeout` are described by `poe execute --help`.
- The git working tree must be clean (anything modified, staged or untracked and not ignored makes the run
  `unclean`, and a published run must be clean), and the installed packages must match `poetry.lock` (`poetry sync`).
- The folder should be empty: files the run did not write (older exports, a Word `~$` lock file) make its status
  `mixed`, which cannot be published. `clean-exports` deletes the whole report folder, including anything you made
  by hand there, so do not run it casually over interactive work. `build-and-publish` does not clear the folder
  either: after such a file, run `clean-exports` by hand first.
- Running the notebook interactively afterwards writes into the same folder and makes it `mixed` again; run
  `clean-exports` and `execute` again to get a `complete` folder.
- A run records its settings, inputs, git state and a hash of every file; it reads the inputs in place. The run
  is a long one for the larger reports.
- To try a run without touching `../exports`, use a folder inside the checkout that Git ignores, for example
  `--output-root .runs-scratch`.

### Publishing a sealed run to Google Drive

One-time setup (the first Drive test was run on 2026-12-22 for `analysis-macomb`: push, verify, pull and a second
push that wrote nothing all passed):

1. `poetry install --with storage` (the optional Google packages).
2. Put an OAuth "Desktop" client file at `~/.config/notebook-project/google_client.json` (outside the repository; never
   commit it), then `poetry run poe gdrive-login --write`. While the Google consent screen is in Testing mode the
   sign-in expires after 7 days; run the login again.
3. Create `config/reports.local.toml` (Git-ignored) with a location for each place you publish to. A location is one
   Drive folder holding one report's publication, and says which report with `report`. A report can have several
   locations (test, release, ...); name them as you like, for example `<report>-<stage>`. There is no tracked
   location on purpose: a push with none configured fails instead of writing somewhere unintended.

   ```toml
   [locations.oakland-test]
   url = "gdrive:<folder id>"      # the last part of the folder's Drive address
   mode = "update"
   report = "analysis-cafe"

   [locations.oakland-release]
   url = "gdrive:<another folder id>"
   mode = "update"
   report = "analysis-cafe"
   ```

   `update` keeps one Drive folder, overwritten by each push, so there are no piles of copies. A command that names a
   location (`--to`, `--from`, `--at`) needs no `--report`: the report is read from the location, and a `--report`
   that is given must agree. An `update` location with no `report`, or any location that holds another report, is
   refused before anything is sent. A `new` location (a folder of dated snapshots) may leave `report` out. A folder
   given to `--to` (a rehearsal) needs `--report`.

   Every file a push writes to a Drive location is locked against edits (Drive's lock icon), so opening a published
   file in Google Docs and typing in it cannot change it; a push or a rollback unlocks it
   as needed. If Drive refuses to lock a file (an account that does not allow it) the push stops and says so. To
   publish to such a location without locks, give it `lock = false` next to its `url`.

   Each report's guide ends with a "Reproducibility check": the one-line command that reproduces the published run from
   nothing. It names the publication of the location that the report's `guide_location` gives in `config/reports.toml`
   (the report's production location). To try a run against a test location on your computer,
   repeat the report's table in `config/reports.local.toml`; that file may change nothing else of a report:

   ```toml
   [reports.analysis-macomb]
   guide_location = "macomb-test"
   ```

   `config/reports.toml` also names the production locations and the location that holds each one's input data
   (each report's location, such as `macomb`, with its data location, `macomb-data`); `config/reports.local.toml`
   must give each of them its `url = "gdrive:<folder id>"`. A run without them defined (a fresh clone) stops with a
   message naming the missing one. Publishing a run to a location
   other than the one its guide names prints a note, so a test run cannot quietly carry a production link.

To rebuild a report and publish it in one step, name the location:

```bash
poetry run poe build-and-publish --to oakland-test
```

It first checks what it can (the location, the Git tree, the Google packages and sign-in), so a mistake costs
nothing. Then it runs the report as a sealed run into `exports/<report id>`. It deletes nothing first, so a file
there that the run did not write makes the run `mixed` and stops it before publishing (`clean-exports` removes the
folder). Every later check is on unless you turn it off, and the first failure stops the rest:

| Step | What it does | Turn off with |
| --- | --- | --- |
| Compare | Shows how the run differs from what is published (a review is saved in `exports/reviews/`) and asks before publishing different files, or identical files made from something else. Nothing changed: nothing is pushed. | `--no-compare-published` |
| Data | Publishes the input data to the location's `data` location, asking first. | `--no-push-data` (checks that the published data holds the run's inputs) |
| Push and verify | Publishes, refusing files in the exports folder that the run did not record, then checks the location. | `--allow-extra-files` |
| Reproduce | Runs `reproduce-published` (below). | `--no-check-reproduce` |

`--yes` asks nothing and publishes even if nothing changed. `--dry-run` only checks and lists the steps;
`--skip-build` publishes what is already in `exports/<report id>`. To publish several reports, use `--all` (every
report with a `guide_location`, less any named with `--skip-report`) or repeat `--report`; each goes to its
`guide_location`, one at a time, and a failure prints the command that finishes the job.

The individual commands, after a sealed run (above):

```bash
poetry run poe publications push --to oakland-test
poetry run poe publications verify --at oakland-test      # the folder on Drive matches its publication.json
poetry run poe publications pull --from oakland-test --to ../pulled/analysis-cafe   # into a new folder
```

To rehearse a publication without Google, give `--to` a folder instead of a location name, for example
`--report analysis-macomb push --to ../published-test/analysis-macomb` (then `verify --at` and `pull --from` the same folder); the same checks run.

A published file can change after a push. Opening a `.docx` from the Drive folder in Google Docs and saving it
rewrites the file in place, and the folder then no longer matches its publication: the `curl` line stops at that file
with a hash mismatch. Check with `poe publications verify --at <location>`, which lists every file that differs, and run it
again before you share a link. To put the files back, list the publications, take the newest one's version id (the long id
at the end of its line) and roll back to it:

```bash
poetry run poe publications list --at oakland-test
poetry run poe publications rollback <version id> --at oakland-test
```

`rollback` restores only the files whose content differs, from the versions the publication recorded, and writes a new
`publication.json` that says where it was restored from. Download published files to look at them; do not open them in Drive.

A push uploads only what changed (a second push prints `0 written`). It refuses a run that is `mixed`, `unclean` or
interactive. After a push it prints the "Reproduce from nothing" line and a warning for anything that would stop that
line working for someone else:

- the commit the run was made from is not pushed to GitHub, so the script and the code cannot be fetched (push the branch);
- the run read input files but its location has no `data = "<name>"` (publish them with `poe data push`, see
  [Obtaining and placing input data](#obtaining-and-placing-input-data));
- the published folders are not readable without a Google sign-in (set the Drive folders to "anyone with the link
  can view"; for a private folder, whoever runs the line first runs
  `export GOOGLE_ACCESS_TOKEN=$(poetry run poe gdrive-token)`, which needs `poe gdrive-login` once).

To check that a published run can be regenerated from this checkout:

```bash
poetry run poe reproduce-published --from oakland-test                    # pull to a temporary folder, rerun, compare
poetry run poe reproduce-published --from oakland-test --dir ../pulled/analysis-cafe --keep   # pull there, and keep it
poetry run poe reproduce-published --from oakland-test --keep             # keep the pulled copy and the rerun
```

The pulled copy is checked against its published hashes, then the report is run again and its files compared with
the published ones (Office files that differ only in embedded timestamps count as equal). It never moves your
checkout. Best run from the commit that made the publication, with a clean tree; from another it still runs, with a
note naming the commit and the `git switch --detach <commit>` that would rerun the exact code, and shows whether
this code still reproduces the publication. If the rerun differs or anything fails, nothing is deleted. Otherwise the pulled copy and
the rerun (in a temporary folder) are deleted unless `--keep` is given. The rerun doubles
the time of the report. Tried by hand on all three reports (Pax, Oakland, Macomb): identical, apart from timestamps inside
Office files.

**Where the pulled folders go.** In a new folder made with Python's
[`tempfile.mkdtemp`](https://docs.python.org/3/library/tempfile.html#tempfile.mkdtemp); the command stops if `TMPDIR` is
set to a folder that cannot be used. `--dir` names one exact folder instead (it must be new or empty).

**The input data.** If the publication says where its data is published (the publication location names a data location
with `data = "<location>"` in `config/reports.local.toml`, and `poe data push` was run for it first), `reproduce-published`
also pulls that data, the stored files from the data location and the links from their pinned URLs, every file checked,
into a new folder beside the pulled copy (`<pulled copy>-data`), and the rerun reads it instead of your data folder. An
identical result then shows that the publication stands on its own. The pulled data is deleted with the rest unless
`--keep` is given. A publication that names no data location reads your data folder, and says so.

`poe checkout-run <pulled folder>` is the template's command for a publication made at another commit. It **moves
this checkout** to that commit (detached) and **syncs the installed packages to that commit's lockfile**, which
removes the optional Google packages (`poetry install --with storage` puts them back); then `poe reproduce <pulled
folder>` reruns it. Use it knowingly.

## Spreadsheet Exports

The Pax notebook writes the common tab-separated extracts to `exports/analysis-1/`
for review in spreadsheet software. The Oakland report
writes its report-specific artifacts under `exports/analysis-cafe/`; the Macomb
report writes to `exports/analysis-macomb/`. The
file descriptions, row grains, column conventions, and duplicate rules are in
[`EXPORTS.md`](EXPORTS.md).

## Shared library

Shared code comes from [CivicNotebookTools](https://github.com/SuspectClass/CivicNotebookTools). `pyproject.toml`
names its `main` branch, and `poetry.lock` records the exact commit, so installs repeat and the library moves only when
you ask. To take newer library code:

```bash
poetry update --lock civic-notebook-tools
poetry sync --with storage   # leave out `--with storage` if you never publish
```

`poetry lock` alone keeps the locked commit. Then run `poetry run poe check`, compare a snapshot from before with one
from after, and commit `pyproject.toml` and `poetry.lock`.

To try library changes you have not committed, run `poetry run pip install -e ../CivicNotebookTools` with a path to
your checkout; runs then refuse to seal, because the lockfile cannot say which library code ran, until `poetry sync`
restores the locked one.

## Running Tests

Run the unit test suite from the `code/` directory:

```bash
poetry run poe test
```

Run both static checks together with:

```bash
poetry run poe check-static
```

`poetry run poe check` runs the static checks and the unit tests; it needs no
private inputs. `poetry run poe check-full` runs `check` and then
`snapshot repeat`, which executes the reports and compares them with the
accepted snapshot (see below); that step needs the local report inputs and an
accepted snapshot, and does not accept anything itself. The static-only task is useful when
you want a quick check without executing the reports.

### Ruff

Run the configured Ruff Pyflakes checks (`F` rules), including unused imports
and undefined names, from the `code/` directory. This includes the three
Jupytext notebook source files (`pax_report.py`, `oakland_cafe_report.py`, and
`macomb_county_report.py`); the paired `.ipynb` working copies are not linted
directly:

```bash
poetry run poe lint
```

To remove unused imports Ruff can safely fix automatically:

```bash
poetry run poe lint-fix
```

Review the diff afterward. Some imports in notebook source files may be
intentional because later notebook cells use them.

### MyPy

Run MyPy on the package and all three Jupytext notebook source files:

```bash
poetry run poe typecheck
```

The project uses a non-strict MyPy configuration. Reported MyPy errors still
fail the command; non-strict mode allows selected dynamic or unannotated code
patterns that strict mode would reject.

These Poe tasks are defined in `pyproject.toml`. Run `poetry run poe` to list
the available tasks.

It materializes both tracked Jupytext sources under the test's temporary
directory, runs each in a fresh kernel, writes the executed notebooks and all
generated artifacts there, and fails on any cell error. It does not overwrite
the project's `exports/` directory.

### Git hooks

After installing the project dependencies, enable the repository's Git hooks:

```bash
poetry run poe enable-hooks
```

The commit hook runs `poetry run poe check-static` (Ruff and MyPy). The push
hook runs `poetry run poe check` (static checks and unit tests). Run
`poetry run poe check-full` yourself when you want the snapshot comparison.

To verify or run the configured hooks manually:

```bash
poetry run pre-commit validate-config
poetry run pre-commit run --all-files
poetry run pre-commit run --hook-stage pre-push --all-files
```

Git hooks are enabled per clone, so run `poetry run poe enable-hooks` after
setting up a fresh checkout.

### Snapshots: capture, compare, accept

`poetry run poe snapshot help` lists the commands. Snapshots are immutable
captures stored under the ignored `.snapshots/` directory; `latest` and
`accepted` are links in it. Each capture runs all three reports in fresh
kernels in a temporary mirror and keeps the executed notebooks, every export,
and a manifest (input SHA-256 fingerprints, source revision, versions, time).
Keep snapshots local: reports and exports may contain sensitive content.

| Goal | Command |
| --- | --- |
| Capture a new snapshot (updates `latest`) | `poetry run poe snapshot capture [DIR]` |
| Rerun and compare with the accepted snapshot | `poetry run poe snapshot repeat --open` |
| Compare two snapshots (default: accepted vs latest) | `poetry run poe snapshot compare [OLD NEW] --open` |
| Compare one report only | `poetry run poe snapshot compare [OLD NEW] --report <id>` (also `repeat --report <id>`) |
| Check a snapshot's files against its manifest | `poetry run poe snapshot verify [DIR]` |
| Preview or apply retention cleanup | `poetry run poe snapshot cleanup` / `--apply` |
| Accept a reviewed snapshot (owner only) | `poetry run poe snapshot accept [DIR]` |

`--report analysis-1`, `analysis-cafe` or `analysis-macomb` limits capture or
repeat to one report. `compare` and `repeat` write a JSON discrepancy list and a
`review.html` with line-by-line text and table diffs and side-by-side figures
inside the newer snapshot. Row order in TSV files is ignored, figures are
compared by pixels, executed notebooks are checked for errors, and DOCX content
is compared as derived from Markdown. The repeat comparison checks determinism
for the recorded inputs and environment; it does not validate the analysis.

First-time setup: `repeat` needs an accepted snapshot to compare against. The
owner creates it by hand: `poetry run poe snapshot capture`, review the output,
then `poetry run poe snapshot accept`. Nothing else accepts, moves or recaptures
over `accepted`. Old `.notebook-baselines/` captures are not read by this tool.

Cleanup keeps the newest captures (see `[snapshot.cleanup]` in
`config/reports.toml`) plus `latest` and `accepted`; `capture` and `repeat` run
it automatically when enabled (`--no-cleanup` skips it).

---

## References

- **ICE Core Data Codebook**: [https://deportationdata.org/docs/ice/codebook.html](https://deportationdata.org/docs/ice/codebook.html)
- **ICE Criminal Offense Levels crosswalk**: [`../data/ice_criminal_offense_levels_business_rules.tsv`](../data/ice_criminal_offense_levels_business_rules.tsv)
- **Methodology Preprint**: [Graeme Blair, David Hausman, Phil Neff](https://deportationdata.org/docs/ice/ice-data-preprint.pdf)
- **Deportation Data Project**: [https://deportationdata.org](https://deportationdata.org)

The Pax and CAFE notebook runs also generate companion Data and Methods Guides
in Markdown and Word beside their main reports:
`analysis-1/Pax_Data_and_Methods_Guide` and
`analysis-cafe/Oakland_County_Data_and_Methods_Guide`.
The guides collect supporting data references, reproduction instructions, detailed
methods, field definitions, and derivations from separate tagged notebook cells.
Pax's guide covers its five numbered questions; supplemental exports are outside
that guide. The main reports retain findings and reader FAQs, and per-table
definitions and derivations documents remain available.

Question headings in Pax and CAFE are defined once in the numbered notebook
heading cells tagged `markdown-template:<report>-question-<number>-heading`.
The main report and companion guide both render those same cells; guide cells
use resolved heading placeholders instead of repeating the question text.
