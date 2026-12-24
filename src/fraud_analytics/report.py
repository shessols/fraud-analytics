"""Run the whole analysis locally and write reports/results.md plus charts.

    PYTHONPATH=src python -m fraud_analytics.report

Generates the synthetic data (unless --data points at existing CSVs), runs every
BigQuery SQL file on DuckDB, scores anomalies, analyses the A/B test and the DiD.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import anomaly, experiments, generate, sql_runner  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def rule_table(tables, results) -> pd.DataFrame:
    lab = tables["labels"].set_index("customer_id")["label"]
    rows = []
    pairs = [("10_voucher_rings", "voucher_ring"), ("11_refund_abuse", "refund_abuser")]
    for name, target in pairs:
        flagged = results[name]["customer_id"].map(lab)
        planted = int((lab == target).sum())
        caught = int((flagged == target).sum())
        rows.append(
            {
                "rule": name,
                "flagged": len(flagged),
                "precision (any fraud)": pct((flagged != "genuine").mean()),
                "recall (target pattern)": f"{pct(caught / planted)} ({caught}/{planted})",
            }
        )
    riders = results["12_rider_collusion"]["rider_id"]
    planted_riders = set(tables["labels"].query("label == 'collusion'")["group_id"])
    hits = len(set(riders) & planted_riders)
    rows.append(
        {
            "rule": "12_rider_collusion",
            "flagged": len(riders),
            "precision (any fraud)": pct(hits / len(riders)) if len(riders) else "n/a",
            "recall (target pattern)": f"{pct(hits / len(planted_riders))} "
            f"({hits}/{len(planted_riders)} riders)",
        }
    )
    return pd.DataFrame(rows)


def est_row(e: experiments.Estimate, money: bool) -> str:
    f = rs if money else (lambda v: f"{v:.3f}")
    rel = f"{e.relative * 100:+.1f}%" if e.control else "n/a"
    return (
        f"| {e.name} | {f(e.control)} | {f(e.treatment)} | {f(e.diff)} "
        f"[{f(e.ci_low)}, {f(e.ci_high)}] | {rel} | {e.p_value:.4f} |"
    )


def chart_did(weekly: pd.DataFrame, path: Path) -> None:
    w = weekly.copy()
    w["week_start"] = pd.to_datetime(w["week_start"])
    w["group"] = w["city"].where(w["city"] == "Lahore", "Karachi + Islamabad")
    g = (
        w.groupby(["week_start", "group"])[["welcome_cost", "orders"]]
        .sum()
        .assign(v=lambda d: d.welcome_cost / d.orders * 100)["v"]
        .unstack()
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(g.index, g["Lahore"], marker="o", label="Lahore (rule on)", color="#c0392b")
    ax.plot(g.index, g["Karachi + Islamabad"], marker="o", label="Control cities", color="#7f8c8d")
    ax.axvline(pd.Timestamp("2026-11-16"), ls="--", color="black", lw=1)
    ax.text(pd.Timestamp("2026-11-17"), ax.get_ylim()[1] * 0.92, "rule starts", fontsize=9)
    ax.set_ylabel("New-user voucher cost per 100 orders (Rs)")
    ax.set_title("One voucher per device: Lahore vs control cities (synthetic data)")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def chart_ab(ab_df: pd.DataFrame, path: Path) -> None:
    d = ab_df.assign(segment=ab_df["label"].where(ab_df["label"] == "genuine", "abusive"))
    g = d.groupby(["segment", "variant"])["refund_paid"].sum().unstack() / 1000
    fig, ax = plt.subplots(figsize=(6, 4))
    g.plot.bar(ax=ax, color=["#7f8c8d", "#2e86c1"], rot=0)
    ax.set_ylabel("Refunds paid in the 4-week test (Rs thousand)")
    ax.set_xlabel("")
    ax.set_title("Refund cap A/B test (synthetic data)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def build(tables: dict[str, pd.DataFrame], out_dir: Path) -> str:
    con = sql_runner.connect(tables)
    results = sql_runner.run_all(con)
    lab = tables["labels"].set_index("customer_id")["label"]

    rules = rule_table(tables, results)
    scored = anomaly.score(results["13_customer_features"])
    k_rows = []
    for k in (100, 300, 500):
        p_if, r_if = anomaly.precision_recall_at_k(scored, lab, "iforest_score", k)
        p_z, r_z = anomaly.precision_recall_at_k(scored, lab, "robust_z_max", k)
        k_rows.append(f"| top {k} | {pct(p_if)} / {pct(r_if)} | {pct(p_z)} / {pct(r_z)} |")
    rule_hits = set(results["10_voucher_rings"].customer_id) | set(
        results["11_refund_abuse"].customer_id
    )
    top300 = set(scored.nlargest(300, "iforest_score").customer_id)
    extra = [c for c in top300 - rule_hits if lab.get(c, "genuine") != "genuine"]

    ab_df = results["20_ab_refund_cap_customers"]
    ab = experiments.ab_test(ab_df)
    dd = experiments.did(results["30_did_voucher_rule_weekly"])
    control_post = dd["means"].loc[1, 0] + (dd["means"].loc[0, 1] - dd["means"].loc[0, 0])

    out_dir.mkdir(parents=True, exist_ok=True)
    chart_did(results["30_did_voucher_rule_weekly"], out_dir / "did_voucher_rule.png")
    chart_ab(ab_df, out_dir / "ab_refund_cap.png")

    o = tables["orders"]
    lines = [
        "# Results (synthetic data)",
        "",
        "Produced by `python -m fraud_analytics.report` on the seeded synthetic data. "
        "The SQL in `sql/bigquery/` ran here on **DuckDB** after translation with sqlglot, "
        "not on BigQuery itself. Labels exist only because the data is made up.",
        "",
        f"Data: {len(tables['customers']):,} customers, {len(o):,} orders, "
        f"{len(tables['refunds']):,} refund requests, Oct 1 to Dec 20, 2026.",
        "",
        "## 1. Detection rules (BigQuery SQL)",
        "",
        rules.to_markdown(index=False),
        "",
        "## 2. Anomaly model (Python, no labels used for training)",
        "",
        "Precision / recall of the highest-scored customers against all planted fraud:",
        "",
        "| cut-off | Isolation Forest | robust z-score |",
        "|---|---|---|",
        *k_rows,
        "",
        f"Of the Isolation Forest's top 300, {len(extra)} fraud accounts were not flagged by "
        "the SQL rules, so the model adds coverage on top of the rules.",
        "",
        "## 3. A/B test: refund cap (Nov 23 to Dec 20)",
        "",
        "Treatment sends a refund to review when the customer already had 2+ refunds paid "
        "in 30 days or the amount is above Rs 1,500. Randomized 50/50 by customer.",
        "",
        f"Sample ratio check: {ab['arm_sizes']}, chi-square p = {ab['srm_p_value']:.2f} "
        "(no mismatch).",
        "",
        "| metric | control | treatment | difference [95% CI] | relative | p |",
        "|---|---|---|---|---|---|",
        est_row(ab["refund_per_order"], True),
        est_row(ab["abuser_refund_per_customer"], True),
        est_row(ab["good_refund_per_customer"], True),
        est_row(ab["good_denied_share"], False),
        est_row(ab["good_orders_per_customer"], False),
        "",
        "Reading it: the cap cuts refund cost per order, almost all of it from abusive "
        "accounts. The price is a small share of good customers getting a refund denied, "
        "and a dip in their orders that is not significant at 5% here. Before a full "
        "rollout I would rerun with a longer window to size that dip.",
        "",
        "![A/B chart](ab_refund_cap.png)",
        "",
        "## 4. Difference-in-differences: one voucher per device (Lahore, from Nov 16)",
        "",
        "Not randomized, so Lahore is compared with Karachi and Islamabad before and after, "
        "with city and week fixed effects and robust standard errors.",
        "",
        f"- Effect on new-user voucher cost per 100 orders: **{rs(dd['estimate'])}** "
        f"(95% CI {rs(dd['ci_low'])} to {rs(dd['ci_high'])}, p = {dd['p_value']:.3f}).",
        f"- That is about {pct(-dd['estimate'] / control_post)} below what Lahore would have "
        "spent if it had followed the control cities.",
        f"- Pre-trend check (Lahore minus control, weekly, before the rule): slope "
        f"{dd['pre_trend_slope']:+.0f} per week, p = {dd['pre_trend_p_value']:.2f}. No "
        "significant drift, though with only 6 pre-weeks this check is weak.",
        "",
        "![DiD chart](did_voucher_rule.png)",
        "",
    ]
    text = "\n".join(lines)
    (out_dir / "results.md").write_text(text)
    return text


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, help="folder with CSVs (default: generate fresh)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=ROOT / "reports")
    a = p.parse_args(argv)
    if a.data:
        tables = sql_runner.load_csv_tables(a.data)
    else:
        tables = generate.generate(seed=a.seed)
        generate.write_csv(tables, ROOT / "data" / "sample")
        tables = sql_runner.load_csv_tables(ROOT / "data" / "sample")
    print(build(tables, a.out))


if __name__ == "__main__":
    main()
