"""Configuration, file paths, and metadata constants for ICE Deportation Data.

References:
    - Codebook: https://deportationdata.org/docs/ice/codebook.html
    - Deportation Data Project: https://deportationdata.org
"""

import ast
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import subprocess
import tomllib
from typing import Dict, Mapping

# Base directories
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.dirname(CODE_DIR)
PARQUET_DIR = os.path.join(BASE_DIR, 'parquet')

# The landing pages are the canonical place to obtain the processed files.
# Keep this here so a missing-file error can tell a new checkout where to go.
SOURCE_DATA_URL = 'https://deportationdata.org/data/processed/ice'
SOURCE_CODEBOOK_URL = 'https://deportationdata.org/docs/ice/codebook.html'

# Core parquet files
DATASET_FILES: Dict[str, str] = {
    'arrests': os.path.join(PARQUET_DIR, 'arrests-latest.parquet'),
    'detainers': os.path.join(PARQUET_DIR, 'detainers-latest.parquet'),
    'detention_stays': os.path.join(PARQUET_DIR, 'detention-stays-latest.parquet'),
    'detention_stints': os.path.join(PARQUET_DIR, 'detention-stints-latest.parquet'),
    'joined_arrests_stays': os.path.join(PARQUET_DIR, 'joined-arrests-detention-stays-latest.parquet'),
}

# User-facing labels for each dataset
DATASET_LABELS: Dict[str, str] = {
    'arrests': 'ICE Administrative Arrests',
    'detainers': 'ICE Detainer Requests to Local Jails & Prisons',
    'detention_stays': 'ICE Detention Stays (Consolidated Non-interrupted Stays)',
    'detention_stints': 'ICE Detention Stints (Raw Facility-to-Facility Transfers)',
    'joined_arrests_stays': 'Joined Arrests with Subsequent Detention Stays',
}

# Small project inputs used by the notebook in addition to the five core
# Deportation Data files.  These are kept outside the code repository because
# they are downloaded/reference data rather than Python source.
REFERENCE_FILES: Dict[str, str] = {
    'mcdc_place_county_crosswalk': os.path.join(
        BASE_DIR, 'data', 'geography', 'us_place_to_county_2020_mcdc.csv'
    ),
    'michigan_place_gazetteer': os.path.join(
        BASE_DIR, 'data', 'geography', 'census_gazetteer_2025', '2025_gaz_place_26.txt'
    ),
    'michigan_county_gazetteer': os.path.join(
        BASE_DIR, 'data', 'geography', 'census_gazetteer_2025', '2025_gaz_counties_26.txt'
    ),
    'michigan_place_aliases': os.path.join(
        BASE_DIR, 'data', 'geography', 'mi_place_aliases.csv'
    ),
    'michigan_detainer_agencies': os.path.join(
        BASE_DIR, 'data', 'geography', 'mi_detainer_agencies.csv'
    ),
    'offense_codebook': os.path.join(
        BASE_DIR, 'data', 'ice_criminal_offense_levels_business_rules.tsv'
    ),
    'county_jail_utilization': os.path.join(
        BASE_DIR, 'County Jails', 'Detention Utilization ', 'michigan.csv'
    ),
}


def _relative_to_data_root(files: Mapping[str, str]) -> Dict[str, str]:
    """Each path as a ``/``-separated name relative to the data root (``BASE_DIR``), as ``InputFiles`` expects."""
    return {key: Path(os.path.relpath(path, BASE_DIR)).as_posix() for key, path in files.items()}


# The same files by name relative to the data root (the report registry's ``input_root``), for
# reading them through ``InputFiles``. Derived from the absolute paths above so the two cannot differ.
DATASET_INPUTS: Dict[str, str] = _relative_to_data_root(DATASET_FILES)
REFERENCE_INPUTS: Dict[str, str] = _relative_to_data_root(REFERENCE_FILES)


def validate_required_files(
    files: Mapping[str, str],
    *,
    label: str = 'required input files',
) -> None:
    """Raise an actionable error when an input file is absent.

    The old database setup silently skipped missing Parquet files, which made
    a later SQL query fail with an opaque "table does not exist" error.  Keep
    validation explicit and reusable by both the notebook and library.
    """
    missing = {name: path for name, path in files.items() if not os.path.isfile(path)}
    if not missing:
        return
    details = '\n'.join(f'  - {name}: {path}' for name, path in missing.items())
    raise FileNotFoundError(
        f'Missing {label}.\n{details}\n\n'
        'Download the Deportation Data Project ICE files from '
        f'{SOURCE_DATA_URL} and place the five core Parquet files in {PARQUET_DIR}. '
        'Place the project reference files under data/ and the County Jails '
        'utilization file at the path shown above, then rerun the notebook.'
    )

# Codebook categorization standards
CRIMINALITY_LABELS: Dict[str, str] = {
    '1 Convicted Criminal': 'Convicted Criminal',
    '2 Pending Criminal Charges': 'Pending Criminal Charges',
    '3 Other Immigration Violator': 'Other Immigration Violator (No Convictions/Charges)',
}

THREAT_LEVEL_LABELS: Dict[str, str] = {
    'Level 1': 'Level 1 (Aggravated felony / 2+ felonies)',
    'Level 2': 'Level 2 (Any felony / 3+ misdemeanors)',
    'Level 3': 'Level 3 (Misdemeanors)',
}

APPREHENSION_METHOD_LABELS: Dict[str, str] = {
    'Custodial Arrest': 'Custodial (Criminal Alien Program, Jails/Prisons)',
    'At-Large Arrest': 'At-Large (Community, Worksites, Non-custodial)',
    '287(g) Program': '287(g) (Local Police/Sheriff Delegation)',
    'Other': 'Other Apprehension Method',
}

# Michigan detention facility search patterns
MICHIGAN_FACILITIES: Dict[str, str] = {
    'CALHOUN': 'Calhoun County Jail (Battle Creek, MI)',
    'NORTH LAKE': 'North Lake Correctional Facility (Baldwin, MI)',
    'ST. CLAIR': 'St. Clair County Jail (Port Huron, MI)',
    'MONROE': 'Monroe County Detention-Dorm (Monroe, MI)',
    'CHIPPEWA': 'Chippewa County Jail (Sault Ste. Marie, MI)',
}


# ---------------------------------------------------------------------------------------------
# Report registry
#
# Copied from ScottDataNotebookTemplate (feature `registry`, template commit
# 2b60bbf413791487b421e2c86ce54b7eace69ef5, 2026-12-21):
# https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/2b60bbf413791487b421e2c86ce54b7eace69ef5/src/notebook_project/config.py
# The code below is the template's unchanged, except that `jupytext` is imported inside
# `notebook_parameters` (see docs/VENDORED_FEATURES.md, "Local changes"). It lives in this file,
# beside the data paths above, rather than in a module of its own; the project root is CODE_DIR.
# ---------------------------------------------------------------------------------------------

RESERVED = {"PROJECT_ROOT", "INPUT_ROOT", "OUTPUT_ROOT", "TEMPLATE_NOTEBOOK_PATH", "REPORT_CONFIG", "REPORT_ID",
            "AUTOMATED_RUN"}  # AUTOMATED_RUN is injected as True by execute and snapshot runs


def safe_name(value: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9_-]*", value):
        raise ValueError(f"Unsafe semantic name: {value!r}")
    return value


def safe_slug(value: str) -> str:
    """Like `safe_name`, but letters may be upper case: a slug names a report's files (ANALYSIS-1.md)."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", value):
        raise ValueError(f"Unsafe report slug: {value!r}")
    return value


def relative_path(value: str) -> Path:
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError(f"Expected a safe relative path: {value!r}")
    return path


def location_path(value: str) -> Path:
    """A directory setting, relative to the project root, that may leave the project.

    Data, outputs and snapshots can live beside the repository (``../data``), so ``..``
    is allowed; absolute paths are not, because they would tie the config to one machine.
    """
    path = Path(value)
    if not value or path.is_absolute() or "\\" in value:
        raise ValueError(f"Expected a relative directory path (it may start with ..): {value!r}")
    return path


def _git(root: Path, *args: str) -> list[str]:
    """Output lines of ``git -C root args``; a Git failure is an error, not an empty answer."""
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed in {root}: {result.stderr.strip()} "
                           "(NOTEBOOK_PROJECT_ROOT names the main checkout without asking Git)")
    return result.stdout.splitlines()


def shared_root(project_root: Path) -> Path:
    """The project root of the main checkout, when ``project_root`` is a linked Git worktree.

    ``NOTEBOOK_PROJECT_ROOT`` names it explicitly and wins. Otherwise Git is asked. Outside a
    Git repository, or with Git not installed, there is no worktree and this is ``project_root``
    itself. A Git command that fails inside a repository raises.
    """
    root = project_root.resolve()
    if override := os.environ.get("NOTEBOOK_PROJECT_ROOT"):
        return Path(override).expanduser().resolve()
    if not any((directory / ".git").exists() for directory in (root, *root.parents)):
        return root
    try:
        git_dir, common_dir = (Path(os.path.normpath(root / line)) for line in _git(root, "rev-parse", "--git-dir", "--git-common-dir"))
    except FileNotFoundError:  # Git is not installed
        return root
    if git_dir == common_dir:  # the main checkout (whatever its core.bare says)
        return root
    (top,) = _git(root, "rev-parse", "--show-toplevel")  # only a linked worktree has one to ask for
    return common_dir.parent / root.relative_to(top)


def location_base(project_root: Path, value: str | Path) -> Path:
    """The directory a relative location setting is measured from.

    A location inside the project (``exports``, ``.snapshots``) is measured from the project
    root. One that leaves it holds files kept outside Git, which a worktree shares with its main
    checkout, so it is measured from the main checkout (`shared_root`). After normalizing, a
    relative path leaves the project exactly when it starts with ``..``: ``../data``,
    ``../..`` and ``exports/../../x`` all do.
    """
    if Path(os.path.normpath(value)).parts[:1] == ("..",):
        return shared_root(project_root)
    return project_root.resolve()


def expand_inputs(directory: Path, patterns: list[str]) -> list[Path]:
    """The input files a report declares: exact names, or glob patterns (``*``, ``?``, ``**``).

    Every entry must match at least one file; directories are not inputs. Sorted, no duplicates.
    """
    files: set[Path] = set()
    missing = []
    for pattern in patterns:
        matches = [path for path in directory.glob(pattern) if path.is_file()]
        if not matches:
            missing.append(pattern)
        files.update(matches)
    if missing:
        label = "Required input is missing" if len(missing) == 1 else "Required inputs are missing"
        if not directory.is_dir():
            found = "the directory does not exist"
        else:
            names = sorted(path.name for path in directory.iterdir())
            found = ("it holds " + ", ".join(names[:12]) + (" ..." if len(names) > 12 else "")) if names else "it is empty"
        raise FileNotFoundError(f"{label}: {', '.join(missing)} under {directory} ({found})")
    return sorted(files)


@dataclass(frozen=True)
class Report:
    id: str
    source: str
    slug: str
    title: str
    input_root: str
    required_templates: list[str]
    guide_sections: list[str] = field(default_factory=list)
    parameters: dict = field(default_factory=dict)  # this report's differences from the notebook's defaults
    output_root: str = "exports"  # report outputs go to <output_root>/<report id>/
    guide_location: str | None = None  # the location whose publication the guide's reproduce command names (see storage/guide.py)

    @property
    def report_files(self) -> list[str]:
        """The files every run of the report writes whatever its contents: the report, and the guide when it has one.

        Figures and tables are not listed anywhere: each is written where the notebook renders it.
        """
        files = [f"{self.slug}.md", f"{self.slug}.docx"]
        if self.guide_sections:
            files += [f"{self.slug}-data-and-methods.md", f"{self.slug}-data-and-methods.docx"]
        return files


UNUSED_KEYS = ("required_artifacts", "required_tables")


def report_entries(config: dict) -> list[dict]:
    """The report definitions in a parsed registry, each with its `id`.

    A report is a table named by its id, `[reports.analysis-1]`, which is how `[locations.<name>]` is written. The
    earlier form, a `[[reports]]` list whose entries hold an `id`, is still read, for now: a capture saved a copy of
    the file as it was then, and `verify` and `compare` rebuild it. Remove it once no such capture is left.
    """
    reports = config["reports"]
    if isinstance(reports, list):
        return reports
    entries = []
    for name, table in reports.items():
        if table.get("id", name) != name:
            raise ValueError(f"Report {name!r} has a different id: {table['id']!r}")
        entries.append({**table, "id": name})
    return entries


def load_report(project_root: Path, config: str = "config/reports.toml", report_id: str = "synthetic-voting") -> Report:
    path = project_root / config
    with path.open("rb") as stream:
        entries = report_entries(tomllib.load(stream))
    seen_ids: set[str] = set()
    seen_slugs: set[str] = set()
    reports = []
    for entry in entries:
        # Earlier registries (a past run's saved copy included) listed the run's outputs; they are the notebook's now.
        report = Report(**{key: value for key, value in entry.items() if key not in UNUSED_KEYS})
        safe_name(report.id)
        safe_slug(report.slug)
        if report.id in seen_ids or report.slug in seen_slugs:
            raise ValueError("Duplicate report ID or output slug")
        seen_ids.add(report.id)
        seen_slugs.add(report.slug)
        relative_path(report.source)
        location_path(report.input_root)
        location_path(report.output_root)
        for group in (report.required_templates, report.guide_sections):
            if len(group) != len(set(group)):
                raise ValueError("Duplicate required identifier")
        for value in report.required_templates:
            safe_name(value)
        if RESERVED.intersection(report.parameters):
            raise ValueError("Report parameters contain reserved runner paths")
        reports.append(report)
    matches = [report for report in reports if report.id == report_id]
    if not matches:
        raise ValueError(f"Unknown report: {report_id}")
    return matches[0]


def output_directory(project_root: Path, report: Report, output_root: Path | str | None = None) -> Path:
    """Where a report's files and manifest live: ``<output_root>/<report id>/``.

    ``output_root`` defaults to the report's own setting and is relative to the project root
    (to the main checkout's root when it leaves the project, see `location_base`).
    """
    location = output_root or report.output_root
    return (location_base(project_root, location) / location).resolve() / report.id


def load_reports(project_root: Path, config: str = "config/reports.toml") -> list[Report]:
    with (project_root / config).open("rb") as stream:
        entries = report_entries(tomllib.load(stream))
    if not entries:
        raise ValueError("Configure at least one report")
    return [load_report(project_root, config, entry["id"]) for entry in entries]


def notebook_parameters(source: Path) -> dict:
    """Read literal defaults from the notebook's tagged parameters cell."""
    import jupytext  # only a notebook run needs it; the data paths above must not

    notebook = jupytext.read(source)
    cells = [cell for cell in notebook.cells
             if "parameters" in cell.get("metadata", {}).get("tags", [])]
    if len(cells) != 1 or cells[0].cell_type != "code":
        raise ValueError("Notebook must have exactly one code cell tagged 'parameters'")
    values = {}
    for statement in ast.parse(cells[0].source).body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
            raise ValueError("Notebook parameter cells may contain only literal assignments")
        try:
            values[statement.targets[0].id] = ast.literal_eval(statement.value)
        except (ValueError, TypeError) as error:
            raise ValueError("Notebook parameter defaults must be literals") from error
    return values


def effective_parameters(project_root: Path, report: Report, overrides: dict | None = None) -> dict:
    """The parameters a run of ``report`` uses.

    The notebook's own literal defaults come first, then the report's ``parameters``, then
    ``overrides``. Every name given at either level must be a parameter the notebook has (the
    runner's reserved names are not configurable), so a typo fails here.
    """
    defaults = {name: value for name, value in notebook_parameters(project_root / relative_path(report.source)).items()
                if name not in RESERVED}
    levels = (("The report's parameters", report.parameters),
              ("Overrides", overrides or {}))  # checked separately so the message says which level is wrong
    for label, values in levels:
        unknown = sorted(set(values) - set(defaults))
        if unknown:
            raise ValueError(f"{label} for {report.id} name parameters the notebook does not have: {', '.join(unknown)}")
    return {**defaults, **report.parameters, **(overrides or {})}
