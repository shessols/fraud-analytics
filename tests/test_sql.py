from pathlib import Path

import sqlglot

from fraud_analytics.bigquery_io import SCHEMAS, rewrite_dataset
from fraud_analytics.sql_runner import SQL_DIR, TABLES, run_file


def labels(tables):
    return tables["labels"].set_index("customer_id")["label"]


def test_every_sql_file_parses_as_bigquery():
    files = sorted(SQL_DIR.glob("*.sql"))
    assert files
    for path in files:
        assert len(sqlglot.parse(path.read_text(), read="bigquery")) == 1, path.name


def test_voucher_rings_are_precise(con, tables):
    flagged = run_file(con, "10_voucher_rings.sql")
    lab = flagged["customer_id"].map(labels(tables))
    assert len(flagged) > 50
    assert (lab == "voucher_ring").mean() >= 0.9


def test_refund_abuse_flags_fraud_only(con, tables):
    flagged = run_file(con, "11_refund_abuse.sql")
    lab = flagged["customer_id"].map(labels(tables))
    assert len(flagged) > 20
    assert (lab != "genuine").mean() >= 0.9


def test_rider_collusion_finds_planted_riders(con, tables):
    flagged = run_file(con, "12_rider_collusion.sql")
    planted = set(tables["labels"].query("label == 'collusion'")["group_id"])
    assert set(flagged["rider_id"]) <= planted
    assert len(set(flagged["rider_id"]) & planted) >= 4


def test_ab_customer_table_keeps_everyone(con, tables):
    df = run_file(con, "20_ab_refund_cap_customers.sql")
    assert df["customer_id"].is_unique
    assert set(df["variant"]) == {"control", "treatment"}
    assert (df.query("variant == 'control'")["refunds_denied"] == 0).all()


def test_schemas_cover_every_table_and_column(tables):
    for name in TABLES:
        assert [c for c, _ in SCHEMAS[name]] == list(tables[name].columns), name


def test_dataset_rewrite():
    sql = "SELECT * FROM `fraud_demo.orders` JOIN `fraud_demo.refunds` USING (order_id)"
    out = rewrite_dataset(sql, "my-proj", "fd")
    assert "`my-proj.fd.orders`" in out and "`my-proj.fd.refunds`" in out
    assert Path(SQL_DIR).name == "bigquery"
