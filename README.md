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

### 2. Create or sync the working notebooks

The tracked sources of truth are [`pax_report.py`](pax_report.py),
[`oakland_cafe_report.py`](oakland_cafe_report.py), and
[`macomb_county_report.py`](macomb_county_report.py), in Jupytext percent
format. Their paired `.ipynb` files are local working copies ignored by Git.
Create or refresh them after a clean checkout with:

```bash
poetry run jupytext --to ipynb pax_report.py oakland_cafe_report.py macomb_county_report.py
```

If you edit cells in the notebook UI, sync the changes back to the corresponding
tracked text source before committing:

```bash
poetry run jupytext --sync pax_report.py oakland_cafe_report.py macomb_county_report.py
```

### 3. Launch Jupyter
```bash
poetry run jupyter lab
# or:
poetry run jupyter notebook pax_report.ipynb
# or:
poetry run jupyter notebook oakland_cafe_report.ipynb
# or:
poetry run jupyter notebook macomb_county_report.ipynb
```
Select the **`Python (DeportationData)`** kernel in your notebook runner.

### 4. Headless notebook execution

The integration test and baseline tool execute both report notebooks in fresh
kernels. To run one notebook manually, first materialize its `.ipynb` and use:

```bash
poetry run jupyter nbconvert --to notebook --execute \
  pax_report.ipynb \
  --output /private/tmp/pax_report_verified.ipynb \
  --ExecutePreprocessor.timeout=300
```

This writes that report's TSVs and figures to the project-level `exports/`
directory. The CAFE notebook uses the same output root for its companion files.
Jupyter starts a local kernel using a loopback socket;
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
    ├── pax_report.py                # Tracked Pax Jupytext percent source
    ├── pax_report.ipynb             # Local generated notebook (ignored)
    ├── oakland_cafe_report.py       # Tracked Oakland County report source
    ├── oakland_cafe_report.ipynb    # Local generated notebook (ignored)
    ├── macomb_county_report.py      # Tracked Macomb County report source
    ├── macomb_county_report.ipynb   # Local generated notebook (ignored)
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
    │   ├── baseline_runner.py        # Shared notebook capture and comparison workflow
    │   └── baseline_adapter.py      # DeportationData paths and mirror behavior
    ├── scripts/
    │   └── notebook_baseline.py      # Compatibility entry point
    └── tests/
        └── test_deportation.py       # Pytest unit test suite
```

---

## Notebook Contents

The standalone report notebooks are [`pax_report.py`](pax_report.py),
[`oakland_cafe_report.py`](oakland_cafe_report.py), and
[`macomb_county_report.py`](macomb_county_report.py). Each runs independently;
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

## Spreadsheet Exports

The Pax notebook writes the common tab-separated extracts to the project-level
`exports/` directory for review in spreadsheet software. The Oakland report
writes its report-specific artifacts under `exports/analysis-cafe/`; the Macomb
report writes to `exports/analysis-macomb/`. The
file descriptions, row grains, column conventions, and duplicate rules are in
[`EXPORTS.md`](EXPORTS.md). A copy is placed beside the TSV files at
[`../exports/EXPORTS.md`](../exports/EXPORTS.md) for sharing.

## Running Tests

Run the unit test suite from the `code/` directory:

```bash
poetry run poe test
```

Run both static checks together with:

```bash
poetry run poe check-static
```

For the full local check, run `poetry run poe check`. It runs the static checks,
unit tests, and then repeats the notebook baseline. The baseline step needs the
local report inputs, creates a timestamped capture, and updates `.latest`; it
does not promote that run to `.current`. The static-only task is useful when
you want a quick check without executing the reports.

The full notebook execution test uses [Papermill](https://papermill.readthedocs.io/)
and is marked as an integration test because it requires the local source data:

```bash
poetry run poe integration
```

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
hook runs `poetry run poe check`, including unit tests and the notebook baseline
repeat. The baseline repeat requires the local report inputs, creates a
timestamped capture, and updates `.latest`; it does not promote the run to
`.current`.

To verify or run the configured hooks manually:

```bash
poetry run pre-commit validate-config
poetry run pre-commit run --all-files
poetry run pre-commit run --hook-stage pre-push --all-files
```

Git hooks are enabled per clone, so run `poetry run poe enable-hooks` after
setting up a fresh checkout.

### Notebook baseline captures and comparison

For a routine rerun against the accepted baseline, use the Poe task. With no
arguments, it uses the current baseline and creates a timestamped candidate
under `.notebook-baselines/`:

```bash
poetry run poe baseline --html
```

Poe forwards additional arguments to the baseline runner, so the repeat
command's paths and flags can be overridden:

```bash
# Choose only the candidate output directory; use the current baseline.
poetry run poe baseline -- .notebook-baselines/review-run --html

# Choose both the baseline and candidate directories.
poetry run poe baseline -- .notebook-baselines/baseline .notebook-baselines/candidate --html

# Accept the latest completed run as the current baseline without rerunning.
poetry run poe baseline -- --accept
```

`repeat` accepts no paths (current baseline plus a timestamped candidate), one
path (candidate directory), or two paths (baseline and candidate). `--html`
generates a local visual comparison. `--accept [RUN]` only promotes a completed
run; it cannot be combined with paths or `--html`. See
`poetry run poe baseline --help` for the underlying repeat options.

To create independent captures and compare them explicitly, use unique local
directories:

After changing the console entry point, run `poetry install` once to register it
in the virtual environment.

```bash
poetry run poe baseline-capture -- .notebook-baselines/run-1
poetry run poe baseline-capture -- .notebook-baselines/run-2
poetry run poe baseline-compare -- .notebook-baselines/run-1 .notebook-baselines/run-2
poetry run poe baseline-html -- .notebook-baselines/run-1 .notebook-baselines/run-2
```

Clean up old snapshots with `poetry run poe baseline-cleanup`, or preview with
`poetry run poe baseline-cleanup --dry-run`. The equivalent Poetry command is
`poetry run deportation-notebook-baseline cleanup`. Cleanup keeps the five newest
captures by manifest capture time, plus any captures targeted by `.current`,
`.latest`, or the legacy `current` symlink. It removes entire older capture
directories, including their notebooks and exports. Loose files, symlinks, and
directories without a `manifest.json` are left alone. Invalid capture manifests
abort cleanup before deletion.

Captures are immutable and stored under the ignored `.notebook-baselines/`
directory. Each candidate capture runs both standalone notebooks in sequence
in a clean temporary project mirror. The runner links
the parquet and reference inputs for reading, and writes notebook outputs only
inside the mirror. Each capture contains both executed notebooks, all generated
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

## Google Drive publication

See the [Drive workflow guide](DRIVE_WORKFLOW.md) for the recommended shared and
local folder layouts, manifest placement, and download/publish/verify workflows.

The publication CLI inventories originals with SHA-256 and records the full Git
commit hash. Staged, unstaged, and untracked source files fail by default
(Git-ignored files do not count). Use `--allow-dirty` for a development publication;
the manifest records that its source cannot be recreated from the commit alone.

### One-time terminal login

The terminal publisher needs its own Google login; the assistant's connected
Google Drive account does not authenticate local scripts.

1. In [Google Cloud Console](https://console.cloud.google.com/), create or select
   a project and enable the Google Drive API.
2. Configure the OAuth consent screen, adding your account as a test user if
   the app is in testing mode. Create an OAuth client of type **Desktop app**.
3. Download the client JSON outside this repository, then run:

```bash
poetry run poe publish-auth --client-secrets /path/to/client_secret.json
```

Login uses the system browser and a loopback callback on `127.0.0.1`. The token is
stored with private permissions at `~/.config/deportation/drive-token.json`.
`--token-file /path/to/token.json` can select a different token for both login and
publishing. Do not commit OAuth credentials or upload the token. Testing-mode
OAuth apps can have expiring refresh tokens; rerun login when necessary.

The CLI requests the Drive scope because it must access an existing parent folder
selected by ID and will later read existing shared input folders. The narrower
`drive.file` scope does not grant arbitrary existing-folder access by ID alone.
The program only creates new publication content and reads it back; it does not
change sharing or delete files. See Google's [desktop OAuth flow](https://developers.google.com/identity/protocols/oauth2/native-app)
and [Drive authorization scopes](https://developers.google.com/workspace/drive/api/guides/api-specific-auth).
The initial CLI supports macOS/Linux (local upload locking uses `flock`).

### Preview and publish

A preview performs no network calls and creates no files or directories:

```bash
poetry run poe publish .notebook-baselines/.current/analysis/exports/analysis-macomb \
  --dry-run --allow-dirty
```

To publish, choose a Drive **parent** folder ID or folder URL, a name for a new
publication folder, and a new or empty local output directory:

```bash
poetry run poe publish .notebook-baselines/.current/analysis/exports/analysis-macomb \
  --drive-parent 'https://drive.google.com/drive/folders/PARENT_FOLDER_ID' \
  --folder-name 'Macomb review' --output-dir ../publications/macomb-review
```

Add `--allow-dirty` if intentionally publishing uncommitted source. The command
creates the local directory (and missing parents), but refuses an existing
non-empty directory unless `--resume` is supplied. Keep it outside inventoried
sources and preferably outside the source checkout.

The new remote folder contains:

```text
Macomb review/
  originals/       # original files, preserving relative subdirectories
  publication.json
```

Uploads use Google's [resumable upload API](https://developers.google.com/workspace/drive/api/guides/manage-uploads).
Every original is verified against its local SHA-256 using Drive checksum
metadata, or a streamed download when that metadata is unavailable. The completed
manifest is uploaded last and verified too. Remote IDs are saved before creates,
so a lost response does not require creating another same-name file.

The local output directory holds `upload-state.json` for recovery and, once all
originals have passed verification, `publication.json`. An interrupted run leaves
its partial remote folder in place and does not delete anything. To continue,
repeat the exact command with `--resume`:

```bash
poetry run poe publish .notebook-baselines/.current/analysis/exports/analysis-macomb \
  --drive-parent PARENT_FOLDER_ID --folder-name 'Macomb review' \
  --output-dir ../publications/macomb-review --resume
```

Resume requires the same source inventory, Git identity, parent, and folder name.
It reverifies completed files and restarts any unfinished file; transient errors
within a running upload retry individual chunks. Do not run two publishers against
the same local output directory. Distinct new runs always create distinct remote
folders, even if names match; existing-publication updates are a later phase.

A published manifest records `state: "published"`, remote file IDs and hashes,
and `publication.integrity: "sha256-verified"`. This confirms uploaded originals,
not complete analytical reproducibility: environment and notebook execution
provenance are not yet captured, so `publication.reproducible` remains false.

### Dry-run options and manifest validation

For a dry run, `--output-dir` is optional. If provided, it can name a non-empty
directory; no contents change. `--inputs /path/to/dataset` inventories inputs and
`--input-folder-id ID` records their Drive folder. Input remote file IDs are not
resolved yet. `--repo /path/to/checkout` selects another source checkout.

`--previous-manifest /path/to/publication.json` with `--output-folder-id ID` can
estimate upload/update/skip actions from a prior inventory for that destination.
For a real update, pass those same options without `--dry-run`, and provide an
empty `--output-dir` for the new manifest and resume journal:

```bash
poetry run poe publish exports/analysis-macomb \\
  --previous-manifest ../publications/macomb-drive/publication.json \\
  --output-folder-id EXISTING_PUBLICATION_FOLDER_ID \\
  --output-dir ../publications/macomb-update
```

Before changing files, the updater checks the remote manifest and all tracked
originals against the previous publication. Remote edits cause a conflict instead
of being silently overwritten. Changed files keep their Drive IDs; unchanged
files are reverified and skipped; new files are added. Remote-only files remain
and are reported. The manifest is updated last. If interrupted, repeat the command
with `--resume`. Use the new local `publication.json` for the next update.

Compare a complete local folder recursively against a Drive folder:

```bash
poetry run poe publish-verify exports/analysis-macomb \\
  --drive-folder ORIGINALS_FOLDER_ID
```

To verify a publication directly from its local manifest, use `--manifest`.
This checks the recorded Drive file IDs, sizes, and SHA-256 values, as well as the
remote `publication.json` itself. Add a local directory to also compare its paths
and checksums against the manifest:

```bash
poetry run poe publish-verify --manifest ../publications/macomb-drive/publication.json
poetry run poe publish-verify \\
  .notebook-baselines/.current/analysis/exports/analysis-macomb \\
  --manifest ../publications/macomb-drive/publication.json
```

The manifest must be the published local `publication.json`. After an update,
use the new manifest written to that update's `--output-dir`.

The verifier reports `matching`, `changed`, `missing_remote`, `remote_only`, and
`unable_to_verify` files as JSON. It exits 0 only when all files match, 1 when
differences remain, and 2 for an operational error. `--report report.json` saves
the result locally. Use `publication.originals_folder_id` from the manifest to
compare against that publication's originals; the publication root also contains
`publication.json` and `originals/`, so comparing against the root reports those
extra entries.

Dry-run planning is local only: remote state is explicitly unchecked.
`--convert` previews DOCX-to-Docs and CSV/TSV-to-Sheets actions, but actual
publishing rejects it until browsing-copy support is implemented.

Commands emit JSON to stdout, progress/errors to stderr, and exit 2 on expected
failure. `--manifest-only` limits stdout to the manifest. Validation accepts either
a standalone draft/published manifest or the full CLI plan/result; `-` reads stdin:

```bash
poetry run poe publish-validate ../publications/macomb-review/publication.json
poetry run poe publish .notebook-baselines/.current/analysis/exports/analysis-macomb \
  --dry-run --allow-dirty | poetry run poe publish-validate -
```

Validation checks structure, not current local or remote contents. The v1 contract
requires a `source` object (`repository`, `git_commit`, `dirty`, `status`), `inputs`
and `outputs` (`folder_id`, `files`), and boolean `conversion_requested`. Each file
has `path`, `size_bytes`, `sha256`, and optionally `file_id` (required for published
outputs). Published manifests also have `publication` completion metadata.
Validation rejects unknown fields, duplicate JSON keys/paths, malformed hashes and
types, and unsafe relative paths. Inventories reject symlinks and detect changes
while hashing; the publisher also checks for source changes during upload.
