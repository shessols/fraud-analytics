import numpy as np
import pandas as pd

from fraud_analytics import anomaly, experiments
from fraud_analytics.generate import generate, variant_for
from fraud_analytics.sql_runner import run_file


def test_generator_is_deterministic():
    a = generate(seed=3, n_customers=300)
    b = generate(seed=3, n_customers=300)
    pd.testing.assert_frame_equal(a["orders"], b["orders"])


def test_assignment_is_stable_and_balanced():
    ids = [f"C{i:06d}" for i in range(4000)]
    share = np.mean([variant_for(c) == "treatment" for c in ids])
    assert 0.45 < share < 0.55
    assert variant_for("C000123") == variant_for("C000123")


def test_anomaly_model_beats_random(con, tables):
    lab = tables["labels"].query("entity_type == 'customer'").set_index("entity_id")["label"]
    scored = anomaly.score(run_file(con, "15_customer_features.sql"))
    base_rate = (lab.reindex(scored.customer_id) != "genuine").mean()
    precision, _ = anomaly.precision_recall_at_k(scored, lab, "iforest_score", 150)
    assert precision > 2.5 * base_rate


def test_area_sales_alerts_find_planted_days(con):
    flags = anomaly.area_sales_anomalies(run_file(con, "40_area_daily_sales.sql"))
    found = {(r.area, str(r.day.date()), r.direction) for r in flags.itertuples()}
    assert ("Peshawar", "2026-11-25", "drop") in found
    assert ("Faisalabad", "2026-12-04", "spike") in found


def test_ab_test_cuts_refunds_mostly_from_abusers(con):
    ab = experiments.ab_test(run_file(con, "20_ab_refund_cap_customers.sql"))
    assert ab["srm_p_value"] > 0.001
    primary = ab["refund_per_order"]
    assert primary.diff < 0 and primary.ci_high < 0
    assert ab["abuser_refund_per_customer"].relative < -0.4
    assert ab["good_denied_share"].diff > 0  # the guardrail shows the cost


def test_ratio_metric_on_known_data():
    df = pd.DataFrame(
        {
            "variant": ["control"] * 50 + ["treatment"] * 50,
            "num": [10.0] * 50 + [5.0] * 50,
            "den": [1.0] * 100,
        }
    )
    e = experiments.ratio_metric(df, "num", "den", "x", n_boot=200)
    assert e.control == 10 and e.treatment == 5 and e.diff == -5


def test_did_recovers_planted_effect():
    rows = []
    rng = np.random.default_rng(0)
    for area, treated in [("A", 1), ("B", 0), ("C", 0)]:
        for w, week in enumerate(pd.date_range("2026-10-05", periods=10, freq="W-MON")):
            post = int(w >= 5)
            y = 100 + 10 * w + (20 if area == "A" else 0) - 50 * treated * post
            rows.append(
                {
                    "area": area,
                    "week_start": week,
                    "treated": treated,
                    "post": post,
                    "welcome_cost_per_100_orders": y + rng.normal(0, 1),
                }
            )
    res = experiments.did(pd.DataFrame(rows))
    assert abs(res["estimate"] + 50) < 3
    assert res["ci_low"] < -50 < res["ci_high"]


def test_sample_size_matches_textbook_value():
    # sd 1, effect 0.5: 2 * (1.96 + 0.8416)^2 / 0.25 = 62.8 -> 63 per arm
    assert experiments.sample_size_per_arm(1.0, 0.5) == 63
    mde = experiments.minimum_detectable_effect(1.0, 63)
    assert 0.49 < mde < 0.51


def test_power_check_on_test_data(con):
    pw = experiments.power_check(run_file(con, "20_ab_refund_cap_customers.sql"))
    assert pw["n_for_20pct"] < pw["n_for_10pct"]
    assert pw["mde"] > 0 and pw["n_per_arm"] > 1000
