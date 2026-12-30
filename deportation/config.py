"""Configuration, file paths, and metadata constants for ICE Deportation Data.

References:
    - Codebook: https://deportationdata.org/docs/ice/codebook.html
    - Deportation Data Project: https://deportationdata.org
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Dict, Mapping, cast

from civic_notebook_tools.project.paths import expand_inputs, location_path, relative_path, safe_name
from civic_notebook_tools.project.registry import RESERVED, Report as BaseReport, ReportRegistry
from civic_notebook_tools.project.worktree import location_base, shared_root

# The library's path helpers are re-exported, so the rest of the package has one place to import them from.
__all__ = [
    "APPREHENSION_METHOD_LABELS", "BASE_DIR", "CODE_DIR", "CRIMINALITY_LABELS", "DATASET_FILES", "DATASET_INPUTS",
    "DATASET_LABELS", "MICHIGAN_FACILITIES", "PARQUET_DIR", "REFERENCE_FILES", "REFERENCE_INPUTS", "RESERVED",
    "Registry", "Report", "SOURCES_FILE", "SOURCE_CODEBOOK_URL", "SOURCE_DATA_URL", "THREAT_LEVEL_LABELS",
    "effective_parameters", "expand_inputs", "load_report", "load_reports", "location_base", "location_path",
    "notebook_parameters", "output_directory", "relative_path", "safe_name", "safe_slug", "shared_root",
    "validate_required_files",
]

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

# Where each input file came from: a hand-maintained table under the input root (see the library's `input_sources`).
SOURCES_FILE = "data/input_sources.csv"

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
# The registry itself is `civic_notebook_tools.project`. To change what a report is or how the registry is read,
# change `Report` or `Registry` here; the functions below use `Registry`. The project root is CODE_DIR.
# ---------------------------------------------------------------------------------------------


def safe_slug(value: str) -> str:
    """Like `safe_name`, but letters may be upper case: a slug names a report's files (ANALYSIS-1.md)."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", value):
        raise ValueError(f"Unsafe report slug: {value!r}")
    return value


@dataclass(frozen=True, kw_only=True)
class Report(BaseReport):
    """A report as this project writes one: Markdown and Word files, and optionally a data and methods guide."""

    slug: str  # the report's file name
    required_templates: list[str]
    guide_sections: list[str] = field(default_factory=list)
    input_sources: str | None = None  # a table under the input root that every input a run reads must have a row in
    guide_location: str | None = None  # the location whose publication the guide's reproduce command names (see civic_notebook_tools.storage.guide)

    @property
    def report_files(self) -> list[str]:
        """The files every run of the report writes whatever its contents: the report, and the guide when it has one.

        Figures and tables are not listed anywhere: each is written where the notebook renders it.
        """
        files = [f"{self.slug}.md", f"{self.slug}.docx"]
        if self.guide_sections:
            files += [f"{self.slug}-data-and-methods.md", f"{self.slug}-data-and-methods.docx"]
        return files


class Registry(ReportRegistry):
    report_class = Report
    # Earlier registries (a past run's saved copy included) listed the run's outputs; they are the notebook's now.
    unused_keys = ("required_artifacts", "required_tables")

    def make_report(self, entry: dict) -> Report:
        report = cast(Report, super().make_report(entry))
        safe_slug(report.slug)
        for group in (report.required_templates, report.guide_sections):
            if len(group) != len(set(group)):
                raise ValueError("Duplicate required identifier")
        for value in report.required_templates:
            safe_name(value)
        return report

    def check_reports(self, reports: list[BaseReport]) -> None:
        super().check_reports(reports)
        if len({cast(Report, report).slug for report in reports}) != len(reports):
            raise ValueError("Duplicate report output slug")


def load_report(project_root: Path, config: str = "config/reports.toml", report_id: str = "synthetic-voting") -> Report:
    return cast(Report, Registry(project_root, config).report(report_id))


def load_reports(project_root: Path, config: str = "config/reports.toml") -> list[Report]:
    return cast(list[Report], Registry(project_root, config).reports())


def output_directory(project_root: Path, report: BaseReport, output_root: Path | str | None = None) -> Path:
    """Where a report's files and manifest live: ``<output_root>/<report id>/``."""
    return Registry(project_root).output_directory(report, output_root)


def notebook_parameters(source: Path) -> dict:
    """Read literal defaults from the notebook's tagged parameters cell."""
    return Registry(source.parent).notebook_parameters(source)


def effective_parameters(project_root: Path, report: BaseReport, overrides: dict | None = None) -> dict:
    """The parameters a run of ``report`` uses."""
    return Registry(project_root).effective_parameters(report, overrides)
