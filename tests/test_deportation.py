"""Unit tests for the deportation analysis library."""

import os
import pandas as pd
from deportation.config import BASE_DIR, PARQUET_DIR, DATASET_FILES, DATASET_LABELS
from deportation.db import get_db, query
from deportation.analysis import (
    get_dataset_inventory,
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



def test_input_names_are_the_same_files_relative_to_the_data_root():
    from deportation.config import DATASET_INPUTS, REFERENCE_FILES, REFERENCE_INPUTS
    assert DATASET_INPUTS['arrests'] == 'parquet/arrests-latest.parquet'
    assert REFERENCE_INPUTS['offense_codebook'] == 'data/ice_criminal_offense_levels_business_rules.tsv'
    assert REFERENCE_INPUTS['michigan_detainer_agencies'] == 'data/geography/mi_detainer_agencies.csv'
    assert REFERENCE_INPUTS['county_jail_utilization'] == 'County Jails/Detention Utilization /michigan.csv'
    assert set(DATASET_INPUTS) == set(DATASET_FILES) and set(REFERENCE_INPUTS) == set(REFERENCE_FILES)
    for name, path in {**DATASET_FILES, **REFERENCE_FILES}.items():
        relative = {**DATASET_INPUTS, **REFERENCE_INPUTS}[name]
        assert os.path.join(BASE_DIR, relative) == path


def test_get_db_and_inventory_use_the_files_they_are_given(tmp_path):
    import duckdb
    import pytest
    from deportation import db
    paths = {}
    for name in DATASET_FILES:
        path = tmp_path / f"{name}.parquet"
        duckdb.connect().execute(
            f"COPY (SELECT 1 AS unique_identifier, DATE '2025-01-02' AS apprehension_date, "
            f"TIMESTAMP '2025-01-02 03:04:05' AS stay_book_in_date_time, "
            f"TIMESTAMP '2025-01-02 03:04:05' AS book_in_date_time) TO '{path}' (FORMAT PARQUET)"
        )
        paths[name] = str(path)
    con = db.get_db(files=paths)
    inventory = get_dataset_inventory(con=con, files=paths)
    assert set(inventory['dataset']) == set(DATASET_FILES) and (inventory['records'] == 1).all()
    assert (inventory['file_size_mb'] >= 0).all()
    missing = {**paths, 'arrests': str(tmp_path / 'absent.parquet')}
    with pytest.raises(FileNotFoundError, match='absent.parquet'):
        db.get_db(files=missing)


def test_default_connection_is_replaced_only_when_files_are_given(monkeypatch):
    from deportation import db
    made = []
    monkeypatch.setattr(db, '_DEFAULT_CON', None)
    monkeypatch.setattr(db, 'get_db', lambda files=None: made.append(files) or object())
    first = db.get_default_con()
    assert db.get_default_con() is first and made == [None]
    explicit = db.get_default_con({'arrests': 'x'})
    assert explicit is not first and db.get_default_con() is explicit and made == [None, {'arrests': 'x'}]
