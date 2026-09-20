"""Configuration, file paths, and metadata constants for ICE Deportation Data.

References:
    - Codebook: https://deportationdata.org/docs/ice/codebook.html
    - Deportation Data Project: https://deportationdata.org
"""

import os
from pathlib import Path
from typing import Dict

# Base directories
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.dirname(CODE_DIR)
PARQUET_DIR = os.path.join(BASE_DIR, 'parquet')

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
