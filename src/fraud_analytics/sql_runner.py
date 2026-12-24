"""Run the BigQuery SQL in sql/bigquery locally on DuckDB.

The queries are written for BigQuery. To test them without a Google Cloud account,
each file is translated from BigQuery Standard SQL to DuckDB with sqlglot and run
against the same synthetic tables. Results are the same logic, but this is DuckDB,
not BigQuery: run `bigquery_io.py` to execute them on BigQuery itself.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import sqlglot

DATASET = "fraud_demo"
SQL_DIR = Path(__file__).resolve().parents[2] / "sql" / "bigquery"
TABLES = [
    "areas",
    "campaigns",
    "customers",
    "sellers",
    "products",
    "price_changes",
    "employees",
    "orders",
    "refunds",
    "experiment_assignments",
    "labels",
]
TIMESTAMP_COLUMNS = (
    "signup_ts",
    "joined_ts",
    "hired_ts",
    "effective_ts",
    "start_ts",
    "end_ts",
    "order_ts",
    "requested_ts",
    "decided_ts",
)


def connect(tables: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"CREATE SCHEMA {DATASET}")
    for name in TABLES:
        df = tables[name]
        con.register(f"_{name}", df)
        con.execute(f"CREATE TABLE {DATASET}.{name} AS SELECT * FROM _{name}")
        con.unregister(f"_{name}")
    return con


def load_csv_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for name in TABLES:
        df = pd.read_csv(data_dir / f"{name}.csv")
        for col in TIMESTAMP_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], format="mixed")
        out[name] = df
    return out


def to_duckdb(bigquery_sql: str) -> str:
    statements = sqlglot.transpile(bigquery_sql, read="bigquery", write="duckdb")
    if len(statements) != 1:
        raise ValueError("each .sql file must hold exactly one statement")
    return statements[0]


def run_file(con: duckdb.DuckDBPyConnection, name: str) -> pd.DataFrame:
    sql = (SQL_DIR / name).read_text()
    return con.execute(to_duckdb(sql)).df()


def run_all(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    return {p.stem: run_file(con, p.name) for p in sorted(SQL_DIR.glob("*.sql"))}
