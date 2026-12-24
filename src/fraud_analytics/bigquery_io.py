"""Load the synthetic tables into Google BigQuery and run the SQL there.

Works in the free BigQuery sandbox (no billing account): it only uses load jobs and
SELECT queries, no DML. Needs `pip install -r requirements-bigquery.txt` and
`gcloud auth application-default login`.

    PYTHONPATH=src python -m fraud_analytics.bigquery_io --project YOUR_PROJECT_ID

The SQL files reference the dataset as `fraud_demo`; pass --dataset to use another
name and the references are rewritten before the query is sent.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .sql_runner import DATASET, SQL_DIR, TABLES

# BigQuery schemas: (column, type)
SCHEMAS: dict[str, list[tuple[str, str]]] = {
    "areas": [("area", "STRING"), ("region", "STRING"), ("service_hub", "STRING")],
    "campaigns": [("campaign_id", "STRING"), ("start_ts", "TIMESTAMP"), ("end_ts", "TIMESTAMP")],
    "customers": [
        ("customer_id", "STRING"),
        ("area", "STRING"),
        ("region", "STRING"),
        ("signup_ts", "TIMESTAMP"),
        ("signup_device_id", "STRING"),
        ("home_address_id", "STRING"),
    ],
    "sellers": [
        ("seller_id", "STRING"),
        ("area", "STRING"),
        ("category", "STRING"),
        ("joined_ts", "TIMESTAMP"),
        ("owner_device_id", "STRING"),
        ("warehouse_address_id", "STRING"),
    ],
    "products": [
        ("product_id", "STRING"),
        ("seller_id", "STRING"),
        ("category", "STRING"),
        ("base_price", "FLOAT64"),
    ],
    "price_changes": [
        ("product_id", "STRING"),
        ("seller_id", "STRING"),
        ("effective_ts", "TIMESTAMP"),
        ("list_price", "FLOAT64"),
        ("sale_price", "FLOAT64"),
    ],
    "employees": [
        ("employee_id", "STRING"),
        ("team", "STRING"),
        ("hub", "STRING"),
        ("hired_ts", "TIMESTAMP"),
    ],
    "orders": [
        ("order_id", "STRING"),
        ("customer_id", "STRING"),
        ("seller_id", "STRING"),
        ("product_id", "STRING"),
        ("area", "STRING"),
        ("order_ts", "TIMESTAMP"),
        ("device_id", "STRING"),
        ("delivery_address_id", "STRING"),
        ("payment_method", "STRING"),
        ("quantity", "INT64"),
        ("gmv", "FLOAT64"),
        ("voucher_code", "STRING"),
        ("discount", "FLOAT64"),
        ("status", "STRING"),
    ],
    "refunds": [
        ("refund_id", "STRING"),
        ("order_id", "STRING"),
        ("customer_id", "STRING"),
        ("requested_ts", "TIMESTAMP"),
        ("reason", "STRING"),
        ("requested_amount", "FLOAT64"),
        ("decision", "STRING"),
        ("reviewed_by", "STRING"),
        ("decided_ts", "TIMESTAMP"),
        ("paid_amount", "FLOAT64"),
    ],
    "experiment_assignments": [
        ("customer_id", "STRING"),
        ("experiment_id", "STRING"),
        ("variant", "STRING"),
    ],
    "labels": [
        ("entity_type", "STRING"),
        ("entity_id", "STRING"),
        ("label", "STRING"),
        ("group_id", "STRING"),
    ],
}


def rewrite_dataset(sql: str, project: str, dataset: str) -> str:
    return sql.replace(f"`{DATASET}.", f"`{project}.{dataset}.")


def load_tables(client, project: str, dataset: str, data_dir: Path) -> None:
    from google.cloud import bigquery

    client.create_dataset(f"{project}.{dataset}", exists_ok=True)
    for name in TABLES:
        job_config = bigquery.LoadJobConfig(
            source_format=bigquery.SourceFormat.CSV,
            skip_leading_rows=1,
            schema=[bigquery.SchemaField(c, t) for c, t in SCHEMAS[name]],
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        )
        with open(data_dir / f"{name}.csv", "rb") as fh:
            job = client.load_table_from_file(
                fh, f"{project}.{dataset}.{name}", job_config=job_config
            )
        job.result()
        print(f"loaded {name}")


def run_queries(client, project: str, dataset: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(SQL_DIR.glob("*.sql")):
        sql = rewrite_dataset(path.read_text(), project, dataset)
        df = client.query(sql).result().to_dataframe()
        df.to_csv(out_dir / f"{path.stem}.csv", index=False)
        print(f"{path.stem}: {len(df)} rows")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--project", required=True, help="Google Cloud project id")
    p.add_argument("--dataset", default=DATASET)
    p.add_argument("--data", type=Path, default=Path("data/sample"))
    p.add_argument("--out", type=Path, default=Path("reports/bigquery_output"))
    a = p.parse_args(argv)

    from google.cloud import bigquery

    client = bigquery.Client(project=a.project)
    load_tables(client, a.project, a.dataset, a.data)
    run_queries(client, a.project, a.dataset, a.out)


if __name__ == "__main__":
    main()
