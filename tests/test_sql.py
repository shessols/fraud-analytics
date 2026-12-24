from pathlib import Path

import sqlglot

from fraud_analytics.bigquery_io import SCHEMAS, rewrite_dataset
from fraud_analytics.sql_runner import SQL_DIR, TABLES, run_file


def labels(tables, entity_type):
    lab = tables["labels"]
    return lab[lab.entity_type == entity_type].set_index("entity_id")["label"]


def test_every_sql_file_parses_as_bigquery():
    files = sorted(SQL_DIR.glob("*.sql"))
    assert len(files) >= 10
    for path in files:
        assert len(sqlglot.parse(path.read_text(), read="bigquery")) == 1, path.name


def test_customer_voucher_rings_are_precise(con, tables):
    flagged = run_file(con, "10_customer_voucher_rings.sql")
    lab = flagged["customer_id"].map(labels(tables, "customer"))
    assert len(flagged) > 100
    assert (lab == "voucher_ring").mean() >= 0.9


def test_customer_refund_abuse_flags_abuse_only(con, tables):
    flagged = run_file(con, "11_customer_refund_abuse.sql")
    lab = flagged["customer_id"].map(labels(tables, "customer"))
    assert len(flagged) > 20
    assert (lab != "genuine").mean() >= 0.9


def test_seller_self_buying(con, tables):
    flagged = run_file(con, "12_seller_self_buying.sql")
    lab = flagged["seller_id"].map(labels(tables, "seller"))
    assert (lab == "self_buying").sum() >= 18
    assert (lab == "self_buying").mean() >= 0.9


def test_seller_price_spam(con, tables):
    flagged = run_file(con, "13_seller_price_spam.sql")
    lab = flagged["seller_id"].map(labels(tables, "seller"))
    assert (lab == "price_spam").sum() >= 20
    assert (lab == "price_spam").mean() >= 0.9
    assert (flagged["avg_shown_discount"] > flagged["avg_real_discount"] + 0.2).all()


def test_employee_insiders(con, tables):
    flagged = run_file(con, "14_employee_refund_collusion.sql")
    lab = flagged["employee_id"].map(labels(tables, "employee"))
    assert set(lab) == {"insider"} and len(lab) == 3


def test_ab_customer_table_keeps_everyone(con, tables):
    df = run_file(con, "20_ab_refund_cap_customers.sql")
    assert df["customer_id"].is_unique
    assert len(df) == len(tables["customers"].query("signup_ts < '2026-12-21'"))
    assert set(df["variant"]) == {"control", "treatment"}


def test_area_tables_cover_all_areas(con, tables):
    daily = run_file(con, "40_area_daily_sales.sql")
    summary = run_file(con, "41_area_risk_summary.sql")
    assert set(daily["area"]) == set(tables["areas"]["area"]) == set(summary["area"])
    assert abs(summary["gmv"].sum() - tables["orders"]["gmv"].sum()) < 1


def test_schemas_cover_every_table_and_column(tables):
    for name in TABLES:
        assert [c for c, _ in SCHEMAS[name]] == list(tables[name].columns), name


def test_dataset_rewrite():
    sql = "SELECT * FROM `fraud_demo.orders` JOIN `fraud_demo.refunds` USING (order_id)"
    out = rewrite_dataset(sql, "my-proj", "fd")
    assert "`my-proj.fd.orders`" in out and "`my-proj.fd.refunds`" in out
    assert Path(SQL_DIR).name == "bigquery"
