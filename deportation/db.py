"""Database and high-performance querying utilities using DuckDB.

Provides in-memory virtual views over Parquet files for fast, memory-efficient
SQL analytics and seamless integration with pandas DataFrames.
"""

from typing import List, Mapping, Optional
import duckdb
import pandas as pd
from deportation.config import DATASET_FILES, validate_required_files

_DEFAULT_CON: Optional[duckdb.DuckDBPyConnection] = None


def get_db(db_path: str = ":memory:", files: Optional[Mapping[str, str]] = None) -> duckdb.DuckDBPyConnection:
    """Create a DuckDB connection with views registered over all parquet datasets.
    
    Parameters
    ----------
    db_path : str
        DuckDB database path (defaults to in-memory ':memory:').
    files : Optional[Mapping[str, str]]
        View name -> Parquet file path. Defaults to ``DATASET_FILES``; a notebook that reads its
        inputs through ``InputFiles`` passes the paths it was given there.

    Returns
    -------
    duckdb.DuckDBPyConnection
        Connection with registered views: arrests, detainers, detention_stays,
        detention_stints, joined_arrests_stays.
    """
    # Fail at setup with the missing path and download instructions instead of
    # silently creating an incomplete set of views.
    files = DATASET_FILES if files is None else files
    validate_required_files(files, label='core Deportation Data Parquet files')
    con = duckdb.connect(db_path)
    for view_name, file_path in files.items():
        con.execute(f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM read_parquet('{file_path}')")
    return con


def get_default_con(files: Optional[Mapping[str, str]] = None) -> duckdb.DuckDBPyConnection:
    """Return cached default DuckDB connection.

    With ``files`` (view name -> path) the connection is built over those files and replaces the
    cached one, so helpers that call this without arguments use the same files.
    """
    global _DEFAULT_CON
    if files is not None:
        _DEFAULT_CON = get_db(files=files)
    elif _DEFAULT_CON is None:
        _DEFAULT_CON = get_db()
    return _DEFAULT_CON


def query(sql: str, con: Optional[duckdb.DuckDBPyConnection] = None) -> pd.DataFrame:
    """Execute SQL query against parquet datasets and return a pandas DataFrame.
    
    Parameters
    ----------
    sql : str
        SQL query string.
    con : Optional[duckdb.DuckDBPyConnection]
        DuckDB connection. Uses default cached connection if None.
        
    Returns
    -------
    pd.DataFrame
        Query result as DataFrame.
    """
    if con is None:
        con = get_default_con()
    return con.execute(sql).df()


def read_table(
    table_name: str,
    columns: Optional[List[str]] = None,
    where: Optional[str] = None,
    limit: Optional[int] = None,
    con: Optional[duckdb.DuckDBPyConnection] = None,
) -> pd.DataFrame:
    """Read a table or subset into a pandas DataFrame.
    
    Parameters
    ----------
    table_name : str
        Name of dataset view (e.g. 'arrests', 'detention_stays').
    columns : Optional[List[str]]
        Specific columns to select. If None, selects all.
    where : Optional[str]
        Optional SQL WHERE clause.
    limit : Optional[int]
        Optional row limit.
    con : Optional[duckdb.DuckDBPyConnection]
        DuckDB connection.
        
    Returns
    -------
    pd.DataFrame
    """
    cols = ", ".join(columns) if columns else "*"
    sql = f"SELECT {cols} FROM {table_name}"
    if where:
        sql += f" WHERE {where}"
    if limit:
        sql += f" LIMIT {limit}"
    return query(sql, con=con)
