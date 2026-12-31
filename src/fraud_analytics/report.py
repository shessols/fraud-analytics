"""Run the whole analysis locally and write reports/results.md plus charts.

    PYTHONPATH=src python -m fraud_analytics.report

Generates the synthetic data (unless --data points at existing CSVs), runs every
BigQuery SQL file on DuckDB, scores anomalies, and analyses the A/B test and the DiD.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import anomaly, experiments, generate, overlap, review, sql_runner, switchback  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

RULES = [  # sql file, entity type, id column, planted label
    ("10_customer_voucher_rings", "customer", "customer_id", "voucher_ring"),
    ("11_customer_refund_abuse", "customer", "customer_id", "refund_abuser"),
    ("12_seller_self_buying", "seller", "seller_id", "self_buying"),
    ("13_seller_price_spam", "seller", "seller_id", "price_spam"),
    ("14_employee_refund_collusion", "employee", "employee_id", "insider"),
]


def rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def labels_for(tables, entity_type: str) -> pd.Series:
    lab = tables["labels"]
    return lab[lab.entity_type == entity_type].set_index("entity_id")["label"]


def rule_table(tables, results) -> pd.DataFrame:
    rows = []
    for name, entity, col, target in RULES:
        lab = labels_for(tables, entity)
        flagged = results[name][col].map(lab)
        planted = int((lab == target).sum())
        caught = int((flagged == target).sum())
        rows.append(
            {
                "rule": name,
                "who": entity,
                "flagged": len(flagged),
                "precision (any planted abuse)": pct((flagged != "genuine").mean())
                if len(flagged)
                else "n/a",
                "recall (this pattern)": f"{pct(caught / planted)} ({caught}/{planted})",
            }
        )
    return pd.DataFrame(rows)


def est_row(e: experiments.Estimate, money: bool) -> str:
    f = rs if money else pct
    rel = f"{e.relative * 100:+.1f}%" if money else f"{e.diff * 100:+.1f} pts"
    return (
        f"| {e.name} | {f(e.control)} | {f(e.treatment)} | {f(e.diff)} "
        f"[{f(e.ci_low)}, {f(e.ci_high)}] | {rel} | {e.p_value:.4f} |"
    )


def chart_did(weekly: pd.DataFrame, path: Path) -> None:
    w = weekly.copy()
    w["week_start"] = pd.to_datetime(w["week_start"])
    w["group"] = w["area"].where(w["area"] == generate.ROLLOUT_AREA, "Other five areas")
    g = (
        w.groupby(["week_start", "group"])[["welcome_cost", "orders"]]
        .sum()
        .assign(v=lambda d: d.welcome_cost / d.orders * 100)["v"]
        .unstack()
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(g.index, g["Lahore"], marker="o", label="Lahore (rule on)", color="#c0392b")
    ax.plot(g.index, g["Other five areas"], marker="o", label="Other five areas", color="#7f8c8d")
    ax.axvline(pd.Timestamp(generate.ROLLOUT_DATE), ls="--", color="black", lw=1)
    ax.text(pd.Timestamp("2026-11-17"), ax.get_ylim()[1] * 0.92, "rule starts", fontsize=9)
    ax.set_ylabel("New-user voucher cost per 100 orders (Rs)")
    ax.set_title("One voucher per device: Lahore vs other areas (synthetic data)")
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


def chart_area_sales(daily: pd.DataFrame, flagged: pd.DataFrame, path: Path) -> None:
    d = daily.copy()
    d["day"] = pd.to_datetime(d["day"])
    d["share"] = d["gmv"] / d.groupby("day")["gmv"].transform("sum")
    fig, ax = plt.subplots(figsize=(8, 4))
    for area, color in [(generate.BURST_AREA, "#c0392b"), (generate.OUTAGE_AREA, "#2e86c1")]:
        s = d[d.area == area].set_index("day")["share"]
        ax.plot(s.index, s * 100, label=area, color=color, lw=1.4)
        f = flagged[flagged.area == area]
        ax.scatter(pd.to_datetime(f["day"]), f["share"] * 100, color=color, s=40, zorder=3)
    ax.set_ylabel("Share of national GMV (%)")
    ax.set_title("Area sales alerts: dots are flagged days (synthetic data)")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def chart_switchback(blocks: pd.DataFrame, path: Path) -> None:
    """Average claim rate with the code off and on, one pair of dots per area."""
    g = blocks.groupby(["area", "otp_on"])[["claims", "orders"]].sum()
    rate = (100 * g["claims"] / g["orders"]).unstack().loc[switchback.AREAS[::-1]]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = range(len(rate))
    ax.hlines(y, rate[1], rate[0], color="#c9ced4", lw=2, zorder=1)
    ax.scatter(rate[0], y, color="#9aa1a9", s=60, label="code off", zorder=2)
    ax.scatter(rate[1], y, color="#257de0", s=60, label="code on", zorder=2)
    ax.set_yticks(list(y), rate.index)
    ax.set_xlabel('"not received" claims per 100 orders')
    ax.set_title("Delivery code switchback: claims fall in every area", loc="left")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def switchback_section(out_dir: Path) -> list[str]:
    blocks = switchback.to_blocks(switchback.simulate())
    chart_switchback(blocks, out_dir / "switchback_delivery_code.png")
    r = switchback.analyse(blocks)
    c = switchback.coverage()
    null = switchback.coverage(effect=0.0, seed=5000)
    return [
        "## 6. Switchback test: delivery code (OTP) on and off by area and 4-hour block",
        "",
        "Riders serve every customer in an area, so splitting customers would leak between "
        "groups. Here each area flips the rule on or off at random every 4 hours for 28 days. "
        "This test has its own simulated hourly data, with a planted effect of -0.90 claims "
        "per 100 orders.",
        "",
        f'- Effect on "not received" claims per 100 orders: **{r.effect:+.2f}** (95% interval '
        f"{r.ci_low:+.2f} to {r.ci_high:+.2f}, randomization p = {r.p_value:.4f}, "
        f"{r.n_blocks:,} area-blocks).",
        f"- Repeated on {c['runs']} fresh datasets, the 95% interval contained the true effect "
        f"{pct(c['coverage'])} of the time. Treating every order as independent, a common "
        f"shortcut, managed only {pct(c['naive_coverage'])}.",
        f"- The first hour after each switch is dropped, because those orders are mixed. Keeping "
        f"it shrinks the average estimate from {c['mean_effect']:+.2f} to "
        f"{c['mean_effect_no_washout']:+.2f}.",
        f"- With no real effect, the test raised a false alarm in {pct(null['power'])} of "
        f"{null['runs']} runs (target 5%).",
        "",
        "![Switchback chart](switchback_delivery_code.png)",
        "",
    ]


def build(tables: dict[str, pd.DataFrame], out_dir: Path) -> str:
    con = sql_runner.connect(tables)
    results = sql_runner.run_all(con)
    cust_lab = labels_for(tables, "customer")

    rules = rule_table(tables, results)
    hits = overlap.rule_hits(results, [(name, entity, col) for name, entity, col, _ in RULES])
    multi = overlap.multi_rule_entities(hits)
    multi_lab = [
        labels_for(tables, e).get(i, "genuine")
        for e, i in zip(multi.entity_type, multi.entity_id, strict=True)
    ]
    multi_abusive = sum(label != "genuine" for label in multi_lab)
    scored = anomaly.score(results["15_customer_features"])
    k_rows = []
    for k in (100, 300, 500):
        p_if, r_if = anomaly.precision_recall_at_k(scored, cust_lab, "iforest_score", k)
        p_z, r_z = anomaly.precision_recall_at_k(scored, cust_lab, "robust_z_max", k)
        k_rows.append(f"| top {k} | {pct(p_if)} / {pct(r_if)} | {pct(p_z)} / {pct(r_z)} |")
    rule_hits = set(results["10_customer_voucher_rings"].customer_id) | set(
        results["11_customer_refund_abuse"].customer_id
    )
    top300 = set(scored.nlargest(300, "iforest_score").customer_id)
    extra = [c for c in top300 - rule_hits if cust_lab.get(c, "genuine") != "genuine"]
    base_rate = (cust_lab.reindex(scored.customer_id) != "genuine").mean()
    queue = review.review_queue(hits, scored, capacity=300)
    queue_from_rules = int((queue["n_rules"] > 0).sum())
    queue_prec = review.queue_precision(queue, cust_lab)
    model_prec = review.queue_precision(scored.nlargest(300, "iforest_score"), cust_lab)

    daily = results["40_area_daily_sales"]
    area_flags = anomaly.area_sales_anomalies(daily)
    area_lines = [
        f"| {r.area} | {pd.Timestamp(r.day).date()} | {r.direction} | {pct(r.share)} | "
        f"{pct(r.expected_share)} | {r.z:+.1f} |"
        for r in area_flags.itertuples()
    ]

    ab_df = results["20_ab_refund_cap_customers"]
    ab = experiments.ab_test(ab_df)
    primary = ab["refund_per_order"]
    pw = experiments.power_check(ab_df)
    dd = experiments.did(results["30_did_voucher_rule_weekly"])
    control_post = dd["means"].loc[1, 0] + (dd["means"].loc[0, 1] - dd["means"].loc[0, 0])

    out_dir.mkdir(parents=True, exist_ok=True)
    chart_did(results["30_did_voucher_rule_weekly"], out_dir / "did_voucher_rule.png")
    chart_ab(ab_df, out_dir / "ab_refund_cap.png")
    chart_area_sales(daily, area_flags, out_dir / "area_sales_alerts.png")

    area = results["41_area_risk_summary"]
    o = tables["orders"]
    sig = "significant" if ab["good_orders_per_customer"].p_value < 0.05 else "not significant"
    lines = [
        "# Results (synthetic data)",
        "",
        "Produced by `python -m fraud_analytics.report` on the seeded synthetic data. "
        "The SQL in `sql/bigquery/` ran here on **DuckDB** after translation with sqlglot, "
        "not on BigQuery itself. Labels exist only because the data is made up.",
        "",
        f"Data: {len(tables['customers']):,} customers, {len(tables['sellers']):,} sellers, "
        f"{len(tables['employees']):,} customer service agents, {len(o):,} orders and "
        f"{len(tables['refunds']):,} refund requests across {len(tables['areas'])} areas, "
        "Oct 1 to Dec 20, 2026.",
        "",
        "## 1. Detection rules (BigQuery SQL)",
        "",
        rules.to_markdown(index=False),
        "",
        "### Rule overlap",
        "",
        f"{len(multi)} accounts were flagged by two or more rules "
        f"({multi_abusive} of them planted abuse). Accounts each pair of rules both flag "
        "(the diagonal is each rule's own total):",
        "",
        overlap.overlap_matrix(hits).to_markdown(),
        "",
        "## 2. Customer anomaly model (Python, no labels used for training)",
        "",
        f"Precision / recall of the highest-scored customers against all planted abuse "
        f"(base rate {pct(base_rate)}):",
        "",
        "| cut-off | Isolation Forest | robust z-score |",
        "|---|---|---|",
        *k_rows,
        "",
        f"Of the Isolation Forest's top 300, {len(extra)} abusive accounts were not flagged by "
        "the customer SQL rules, so the model adds coverage on top of the rules.",
        "",
        "### Review queue (300 customers a day)",
        "",
        f"Rule hits go first, then the model fills the rest: {queue_from_rules} of the 300 come "
        f"from rules and {300 - queue_from_rules} from the model alone. {pct(queue_prec)} of the "
        f"queue is planted abuse, against {pct(model_prec)} for the model's top 300 on its own. "
        "Each row carries the reason it was queued (`src/fraud_analytics/review.py`).",
        "",
        "## 3. Area sales alerts",
        "",
        "Each area's share of national GMV is compared with its previous 28 days. Using the "
        "share removes campaign days, which lift every area at once.",
        "",
        "| area | day | direction | share | expected | z |",
        "|---|---|---|---|---|---|",
        *area_lines,
        "",
        f"Planted: fake-order burst in {generate.BURST_AREA} (Dec 3 to 5) and checkout outage "
        f"in {generate.OUTAGE_AREA} (Nov 25).",
        "",
        "![Area sales chart](area_sales_alerts.png)",
        "",
        "Risk KPIs by area (`41_area_risk_summary.sql`):",
        "",
        area.assign(gmv=area["gmv"].map("{:,.0f}".format)).to_markdown(index=False),
        "",
        "## 4. A/B test: refund cap (Nov 23 to Dec 20)",
        "",
        "Treatment sends a refund to agent review when the customer already had 2+ refunds "
        "paid in 30 days or the amount is above Rs 1,500 (control reviews only above "
        "Rs 15,000). Randomized 50/50 by customer.",
        "",
        f"Sample ratio check: {ab['arm_sizes']}, chi-square p = {ab['srm_p_value']:.2f}.",
        "",
        "| metric | control | treatment | difference [95% CI] | relative | p |",
        "|---|---|---|---|---|---|",
        est_row(primary, True),
        est_row(ab["abuser_refund_per_customer"], True),
        est_row(ab["good_refund_per_customer"], True),
        est_row(ab["good_denied_share"], False),
        est_row(ab["good_orders_per_customer"], False),
        "",
        f"Reading it: the cap cuts refund cost per order by {pct(-primary.relative)}, mostly "
        "from abusive accounts. The cost is that "
        f"{pct(ab['good_denied_share'].treatment)} of good customers who asked for a refund "
        f"were denied (vs {pct(ab['good_denied_share'].control)}), and the change in their "
        f"orders is {sig} here. Insider-approved refunds do not drop at all, since those "
        "claims never reach a normal review, which is why the employee rule (14) is needed "
        "alongside it.",
        "",
        "![A/B chart](ab_refund_cap.png)",
        "",
        "Test design check (from the control arm, 80% power, 5% significance): with "
        f"{pw['n_per_arm']:,} customers per arm, the smallest change in refund paid per customer "
        f"this test could reliably see is {rs(pw['mde'])} ({pct(pw['mde_relative'])} of the "
        f"control mean of {rs(pw['control_mean'])}). Refund money is concentrated in few "
        f"customers, so seeing a 10% change would need {pw['n_for_10pct']:,} customers per arm "
        f"and a 20% change {pw['n_for_20pct']:,}. This is why the test reports a ratio metric "
        "with a customer-level bootstrap and reads the good-customer guardrails with care.",
        "",
        f"## 5. Difference-in-differences: one voucher per device ({generate.ROLLOUT_AREA}, "
        "from Nov 16)",
        "",
        "Not randomized, so Lahore is compared with the other five areas before and after, "
        "with area and week fixed effects and robust standard errors.",
        "",
        f"- Effect on new-user voucher cost per 100 orders: **{rs(dd['estimate'])}** "
        f"(95% CI {rs(dd['ci_low'])} to {rs(dd['ci_high'])}, p = {dd['p_value']:.3f}).",
        f"- That is about {pct(-dd['estimate'] / control_post)} below what Lahore would have "
        "spent if it had followed the other areas.",
        f"- Pre-trend check (Lahore minus other areas, weekly, before the rule): slope "
        f"{dd['pre_trend_slope']:+.0f} per week, p = {dd['pre_trend_p_value']:.2f}. With only "
        "6 pre-weeks this check is weak.",
        "",
        "![DiD chart](did_voucher_rule.png)",
        "",
        *switchback_section(out_dir),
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
