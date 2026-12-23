"""Analytical helpers and aggregations for ICE deportation data."""

import os
from typing import Any, Dict, Mapping, Optional
import duckdb
import pandas as pd
from IPython.display import display
from deportation.config import DATASET_FILES, DATASET_LABELS
from deportation.db import get_default_con


def _require_row(row: tuple[Any, ...] | None, *, context: str) -> tuple[Any, ...]:
    """Return a fetched row or fail when a query violates its one-row contract."""
    if row is None:
        raise RuntimeError(f"Expected a result row for {context}, but the query returned none.")
    return row


def get_dataset_inventory(
    con: Optional[duckdb.DuckDBPyConnection] = None,
    files: Optional[Mapping[str, str]] = None,
) -> pd.DataFrame:
    """Generate a high-level inventory and health check of all 5 parquet datasets.
    
    ``files`` (view name -> path, default ``DATASET_FILES``) says where each file is, for its size.

    Returns DataFrame with columns:
        Dataset, Label, Records, Unique Individuals, Start Date, End Date, File Size (MB)
    """
    files = DATASET_FILES if files is None else files
    if con is None:
        con = get_default_con()

    queries = [
        ("arrests", "apprehension_date", "apprehension_date"),
        ("detainers", "apprehension_date", "apprehension_date"),
        ("detention_stays", "stay_book_in_date_time::DATE", "stay_book_in_date_time::DATE"),
        ("detention_stints", "book_in_date_time::DATE", "book_in_date_time::DATE"),
        ("joined_arrests_stays", "apprehension_date", "apprehension_date"),
    ]

    rows = []
    for table_name, min_col, max_col in queries:
        file_path = files[table_name]
        size_mb = os.path.getsize(file_path) / (1024 * 1024) if os.path.exists(file_path) else 0.0

        stats = _require_row(con.execute(f"""
            SELECT 
                COUNT(*) as total_rows,
                COUNT(DISTINCT unique_identifier) as unique_ids,
                MIN({min_col})::VARCHAR as min_date,
                MAX({max_col})::VARCHAR as max_date
            FROM {table_name}
        """).fetchone(), context=f"inventory query for {table_name}")

        rows.append({
            'dataset': table_name,
            'label': DATASET_LABELS.get(table_name, table_name),
            'records': stats[0],
            'unique_individuals': stats[1],
            'start_date': stats[2],
            'end_date': stats[3],
            'file_size_mb': round(size_mb, 1),
        })

    return pd.DataFrame(rows)


def get_arrest_trends(freq: str = 'month', con: Optional[duckdb.DuckDBPyConnection] = None) -> pd.DataFrame:
    """Aggregate arrests by time period and criminality category."""
    if con is None:
        con = get_default_con()

    date_trunc = 'month' if freq == 'month' else 'year'
    sql = f"""
        SELECT 
            date_trunc('{date_trunc}', apprehension_date)::DATE as period,
            COUNT(*) as total_arrests,
            COUNT(CASE WHEN apprehension_criminality = '1 Convicted Criminal' THEN 1 END) as convicted_criminal,
            COUNT(CASE WHEN apprehension_criminality = '2 Pending Criminal Charges' THEN 1 END) as pending_charges,
            COUNT(CASE WHEN apprehension_criminality = '3 Other Immigration Violator' THEN 1 END) as other_violator,
            COUNT(CASE WHEN apprehension_method_simple = 'Custodial Arrest' THEN 1 END) as custodial,
            COUNT(CASE WHEN apprehension_method_simple = 'At-Large Arrest' THEN 1 END) as at_large,
            COUNT(CASE WHEN apprehension_method_simple = '287(g) Program' THEN 1 END) as program_287g
        FROM arrests
        WHERE apprehension_date IS NOT NULL
        GROUP BY 1
        ORDER BY 1 ASC
    """
    return con.execute(sql).df()


def get_state_arrest_breakdown(con: Optional[duckdb.DuckDBPyConnection] = None, top_n: int = 15) -> pd.DataFrame:
    """Return top states by arrest volume with percentage and criminality breakdown."""
    if con is None:
        con = get_default_con()

    sql = f"""
        SELECT 
            COALESCE(apprehension_state_filled_in, 'UNKNOWN') as state,
            COUNT(*) as total_arrests,
            ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM arrests), 2) as pct_of_national,
            ROUND(COUNT(CASE WHEN apprehension_criminality = '1 Convicted Criminal' THEN 1 END) * 100.0 / COUNT(*), 1) as pct_convicted,
            ROUND(COUNT(CASE WHEN apprehension_criminality = '3 Other Immigration Violator' THEN 1 END) * 100.0 / COUNT(*), 1) as pct_noncriminal,
            ROUND(COUNT(CASE WHEN apprehension_method_simple = 'At-Large Arrest' THEN 1 END) * 100.0 / COUNT(*), 1) as pct_at_large
        FROM arrests
        GROUP BY 1
        ORDER BY total_arrests DESC
        LIMIT {top_n}
    """
    return con.execute(sql).df()


def get_facility_stats(
    state: Optional[str] = None,
    facility_filter: Optional[str] = None,
    con: Optional[duckdb.DuckDBPyConnection] = None,
    limit: int = 20,
) -> pd.DataFrame:
    """Aggregate statistics for detention facilities from detention_stays."""
    if con is None:
        con = get_default_con()

    where_clauses = ["detention_facility_longest IS NOT NULL"]
    if state:
        where_clauses.append(f"state_longest = '{state.upper()}'")
    if facility_filter:
        where_clauses.append(f"detention_facility_longest ILIKE '%{facility_filter}%'")

    where_sql = " AND ".join(where_clauses)
    sql = f"""
        SELECT 
            detention_facility_longest as facility_name,
            COALESCE(state_longest, 'Unknown') as state,
            COUNT(*) as total_stays,
            COUNT(DISTINCT unique_identifier) as unique_individuals,
            ROUND(AVG(stay_length_days), 1) as avg_days,
            ROUND(MEDIAN(stay_length_days), 1) as median_days,
            ROUND(AVG(n_stints), 2) as avg_stints_per_stay,
            MIN(stay_book_in_date_time)::DATE::VARCHAR as earliest_bookin,
            MAX(stay_book_in_date_time)::DATE::VARCHAR as latest_bookin
        FROM detention_stays
        WHERE {where_sql}
        GROUP BY 1, 2
        ORDER BY total_stays DESC
        LIMIT {limit}
    """
    return con.execute(sql).df()


def get_calhoun_summary(con: Optional[duckdb.DuckDBPyConnection] = None) -> Dict[str, Any]:
    """Retrieve detailed statistics for Calhoun County Jail (Battle Creek, MI)."""
    if con is None:
        con = get_default_con()

    overview = _require_row(con.execute("""
        SELECT 
            COUNT(*) as total_stays,
            COUNT(DISTINCT unique_identifier) as unique_individuals,
            ROUND(AVG(stay_length_days), 1) as avg_stay_days,
            ROUND(MEDIAN(stay_length_days), 1) as median_stay_days,
            MIN(stay_book_in_date_time)::DATE::VARCHAR as earliest_bookin,
            MAX(stay_book_in_date_time)::DATE::VARCHAR as latest_bookin
        FROM detention_stays
        WHERE detention_facility_longest ILIKE '%CALHOUN%'
    """).fetchone(), context="Calhoun County overview")

    top_citizenship = con.execute("""
        SELECT 
            COALESCE(citizenship_country, 'UNKNOWN') as country,
            COUNT(*) as count,
            ROUND(COUNT(*) * 100.0 / (
                SELECT COUNT(*) FROM detention_stays WHERE detention_facility_longest ILIKE '%CALHOUN%'
            ), 1) as pct
        FROM detention_stays
        WHERE detention_facility_longest ILIKE '%CALHOUN%'
        GROUP BY 1
        ORDER BY count DESC
        LIMIT 5
    """).df()

    criminality = con.execute("""
        SELECT 
            COALESCE(book_in_criminality, 'UNKNOWN') as criminality,
            COUNT(*) as count,
            ROUND(COUNT(*) * 100.0 / (
                SELECT COUNT(*) FROM detention_stays WHERE detention_facility_longest ILIKE '%CALHOUN%'
            ), 1) as pct
        FROM detention_stays
        WHERE detention_facility_longest ILIKE '%CALHOUN%'
        GROUP BY 1
        ORDER BY count DESC
    """).df()

    return {
        'overview': {
            'total_stays': overview[0],
            'unique_individuals': overview[1],
            'avg_stay_days': overview[2],
            'median_stay_days': overview[3],
            'earliest_bookin': overview[4],
            'latest_bookin': overview[5],
        },
        'top_citizenship': top_citizenship,
        'criminality': criminality,
    }


def get_oakland_county_summary(con: Optional[duckdb.DuckDBPyConnection] = None) -> Dict[str, Any]:
    """Retrieve detailed statistics for Oakland County Jail arrests, detainers, and detention stint tracking."""
    if con is None:
        con = get_default_con()

    # 1. Arrests at Oakland County Jail
    jail_arrests = _require_row(con.execute("""
        SELECT 
            COUNT(*) as total_arrests,
            COUNT(DISTINCT unique_identifier) as unique_individuals,
            COUNT(CASE WHEN has_detention_stay = true THEN 1 END) as detained_stays,
            ROUND(COUNT(CASE WHEN has_detention_stay = true THEN 1 END) * 100.0 / COUNT(*), 1) as pct_detained,
            MIN(apprehension_date)::VARCHAR as earliest_arrest,
            MAX(apprehension_date)::VARCHAR as latest_arrest
        FROM joined_arrests_stays
        WHERE event_landmark = 'OAKLAND COUNTY JAIL, PONTIAC, MI'
    """).fetchone(), context="Oakland County Jail arrest summary")

    # 2. Where are Oakland County Jail arrestees detained?
    destinations = con.execute("""
        SELECT 
            detention_facility_longest as primary_facility,
            COALESCE(detention_facility_state_longest, 'Unknown') as state,
            COUNT(*) as stays,
            ROUND(COUNT(*) * 100.0 / (
                SELECT COUNT(*) FROM joined_arrests_stays 
                WHERE event_landmark = 'OAKLAND COUNTY JAIL, PONTIAC, MI' AND has_detention_stay = true
            ), 1) as pct_of_stays,
            ROUND(AVG(stay_length_days), 1) as avg_days_detained,
            ROUND(MEDIAN(stay_length_days), 1) as median_days_detained,
            ROUND(AVG(n_stints), 1) as avg_stints
        FROM joined_arrests_stays
        WHERE event_landmark = 'OAKLAND COUNTY JAIL, PONTIAC, MI'
          AND has_detention_stay = true
        GROUP BY 1, 2
        ORDER BY stays DESC
        LIMIT 10
    """).df()

    # 3. Transfer distribution (stints per stay)
    stints_breakdown = con.execute("""
        SELECT 
            n_stints,
            COUNT(*) as count,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 1) as pct
        FROM joined_arrests_stays
        WHERE event_landmark = 'OAKLAND COUNTY JAIL, PONTIAC, MI'
          AND has_detention_stay = true
        GROUP BY 1
        ORDER BY 1 ASC
    """).df()

    # 4. Detainers issued to Oakland County facilities
    oakland_detainers = con.execute("""
        SELECT 
            detention_facility,
            facility_city,
            COUNT(*) as total_detainers,
            COUNT(DISTINCT unique_identifier) as unique_individuals,
            MIN(detainer_prepare_date)::DATE::VARCHAR as earliest,
            MAX(detainer_prepare_date)::DATE::VARCHAR as latest
        FROM detainers
        WHERE facility_state = 'MICHIGAN'
          AND (
              detention_facility ILIKE '%OAKLAND%'
              OR facility_city IN ('PONTIAC', 'TROY', 'ROYAL OAK', 'NOVI', 'SOUTHFIELD', 'WIXOM', 
                                   'HAZEL PARK', 'FARMINGTON HILLS', 'BLOOMFIELD TOWNSHIP', 
                                   'OAK PARK', 'MADISON HEIGHTS', 'WEST BLOOMFIELD', 'BERKLEY', 
                                   'BIRMINGHAM', 'ROCHESTER')
          )
        GROUP BY 1, 2
        ORDER BY total_detainers DESC
    """).df()

    return {
        'jail_arrests': {
            'total_arrests': jail_arrests[0],
            'unique_individuals': jail_arrests[1],
            'detained_stays': jail_arrests[2],
            'pct_detained': jail_arrests[3],
            'earliest_arrest': jail_arrests[4],
            'latest_arrest': jail_arrests[5],
        },
        'destinations': destinations,
        'stints_breakdown': stints_breakdown,
        'oakland_detainers': oakland_detainers,
    }


def fmt_table(df: pd.DataFrame, title: str = "") -> None:
    """Display DataFrame with clean, compact formatting following NoviDems notebook pattern."""
    if title:
        print(f"\n{title}")
        print("-" * len(title))
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns\n")
    display(df)
