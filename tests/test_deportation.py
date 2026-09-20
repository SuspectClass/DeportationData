"""Unit tests for the deportation analysis library."""

import os
import pytest
import duckdb
import pandas as pd
from deportation.config import BASE_DIR, PARQUET_DIR, DATASET_FILES, DATASET_LABELS
from deportation.db import get_db, query, read_table
from deportation.analysis import (
    get_dataset_inventory,
    get_arrest_trends,
    get_state_arrest_breakdown,
    get_facility_stats,
    get_calhoun_summary,
    get_oakland_county_summary,
)


def test_config_paths():
    """Verify paths and existence of files."""
    assert os.path.exists(BASE_DIR)
    assert os.path.exists(PARQUET_DIR)
    for name, path in DATASET_FILES.items():
        assert os.path.exists(path), f"Missing parquet file for {name}: {path}"
        assert name in DATASET_LABELS


def test_duckdb_views():
    """Verify DuckDB registers views over all datasets."""
    con = get_db()
    tables = con.execute("SHOW TABLES").fetchall()
    table_names = [t[0] for t in tables]
    for expected in ['arrests', 'detainers', 'detention_stays', 'detention_stints', 'joined_arrests_stays']:
        assert expected in table_names


def test_query_helper():
    """Verify query function executes and returns DataFrame."""
    df = query("SELECT 1 AS num, 'test' AS text")
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1
    assert df['num'].iloc[0] == 1


def test_dataset_inventory():
    """Verify inventory returns records for all 5 datasets."""
    con = get_db()
    inv = get_dataset_inventory(con=con)
    assert len(inv) == 5
    assert set(inv['dataset']) == {'arrests', 'detainers', 'detention_stays', 'detention_stints', 'joined_arrests_stays'}
    assert (inv['records'] > 0).all()
    assert (inv['unique_individuals'] > 0).all()


def test_facility_stats():
    """Verify facility stats query works."""
    con = get_db()
    df = get_facility_stats(facility_filter='CALHOUN', con=con)
    assert len(df) > 0
    assert 'total_stays' in df.columns
    assert 'median_days' in df.columns


def test_calhoun_summary():
    """Verify Calhoun summary returns dictionary with expected keys."""
    con = get_db()
    summary = get_calhoun_summary(con=con)
    assert 'overview' in summary
    assert 'top_citizenship' in summary
    assert 'criminality' in summary
    assert summary['overview']['total_stays'] > 0


def test_oakland_county_summary():
    """Verify Oakland County summary returns expected metrics and destinations."""
    con = get_db()
    summary = get_oakland_county_summary(con=con)
    assert 'jail_arrests' in summary
    assert 'destinations' in summary
    assert 'stints_breakdown' in summary
    assert 'oakland_detainers' in summary
    assert summary['jail_arrests']['total_arrests'] > 300
    assert len(summary['destinations']) > 0
    assert len(summary['oakland_detainers']) > 0

