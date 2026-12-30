"""Deportation Data Analysis Package.

Utilities, configurations, and analytical tools for exploring ICE enforcement,
arrest, detainer, and detention data.
"""

# Every command and notebook imports this package first, so Google Drive locations work in all of them.
from deportation import storage  # noqa: F401  (registers Google Drive with the library's storage module)
from deportation.config import (
    BASE_DIR,
    CODE_DIR,
    PARQUET_DIR,
    DATASET_FILES,
    DATASET_LABELS,
    CRIMINALITY_LABELS,
    THREAT_LEVEL_LABELS,
    APPREHENSION_METHOD_LABELS,
    MICHIGAN_FACILITIES,
)
from deportation.db import (
    get_db,
    get_default_con,
    query,
    read_table,
)
from deportation.analysis import (
    get_dataset_inventory,
    get_arrest_trends,
    get_state_arrest_breakdown,
    get_facility_stats,
    get_calhoun_summary,
    get_oakland_county_summary,
    fmt_table,
)

__all__ = [
    'BASE_DIR',
    'CODE_DIR',
    'PARQUET_DIR',
    'DATASET_FILES',
    'DATASET_LABELS',
    'CRIMINALITY_LABELS',
    'THREAT_LEVEL_LABELS',
    'APPREHENSION_METHOD_LABELS',
    'MICHIGAN_FACILITIES',
    'get_db',
    'get_default_con',
    'query',
    'read_table',
    'get_dataset_inventory',
    'get_arrest_trends',
    'get_state_arrest_breakdown',
    'get_facility_stats',
    'get_calhoun_summary',
    'get_oakland_county_summary',
    'fmt_table',
]

from deportation.journeys import (
    get_arrest_journeys,
    summarize_journey_flows,
    summarize_journey_routes,
    summarize_stage_locations,
)
from deportation.pax import (
    PAX_FACILITY_GROUPS,
    first_target_stints,
    get_facility_stay_paths,
    get_oakland_jail_arrests,
    pax_facility_mapping,
)
from deportation.population import audit_population_coverage

__all__ += ['get_arrest_journeys', 'summarize_journey_flows', 'summarize_journey_routes', 'summarize_stage_locations']
__all__ += [
    'PAX_FACILITY_GROUPS',
    'first_target_stints',
    'get_facility_stay_paths',
    'get_oakland_jail_arrests',
    'pax_facility_mapping',
    'audit_population_coverage',
]
