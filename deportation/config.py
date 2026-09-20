"""Configuration, file paths, and metadata constants for ICE Deportation Data.

References:
    - Codebook: https://deportationdata.org/docs/ice/codebook.html
    - Deportation Data Project: https://deportationdata.org
"""

import os
from pathlib import Path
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
    'offense_codebook': os.path.join(
        BASE_DIR, 'data', 'ice_criminal_offense_levels_business_rules.tsv'
    ),
    'county_jail_utilization': os.path.join(
        BASE_DIR, 'County Jails', 'Detention Utilization ', 'michigan.csv'
    ),
}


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
