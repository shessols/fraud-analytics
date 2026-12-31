import pandas as pd
import pytest

from fraud_analytics.review import queue_precision, review_queue


def hits(rows):
    return pd.DataFrame(rows, columns=["entity_type", "entity_id", "rule"])


SCORED = pd.DataFrame(
    {
        "customer_id": ["C1", "C2", "C3", "C4", "C5"],
        "iforest_score": [0.9, 0.8, 0.7, 0.6, 0.5],
        "top_feature": ["refund_rate", "discount_share", "refund_rate", "refund_rate", "x"],
    }
)


def test_rule_hits_come_first_more_rules_first():
    h = hits(
        [
            ("customer", "C5", "voucher"),
            ("customer", "C5", "refund"),
            ("customer", "C3", "refund"),
            ("seller", "C1", "self_buy"),  # a seller id, ignored by the customer queue
        ]
    )
    q = review_queue(h, SCORED, capacity=5)
    assert q["customer_id"].tolist() == ["C5", "C3", "C1", "C2", "C4"]
    assert q.loc[0, "reason"] == "refund, voucher" and q.loc[0, "n_rules"] == 2
    assert q.loc[2, "reason"] == "model: unusual refund_rate"
    assert q["rank"].tolist() == [1, 2, 3, 4, 5]


def test_model_breaks_ties_between_rule_hits():
    h = hits([("customer", "C4", "refund"), ("customer", "C2", "refund")])
    q = review_queue(h, SCORED, capacity=2)
    assert q["customer_id"].tolist() == ["C2", "C4"]  # C2 scores higher on the model


def test_rule_hit_without_a_model_score_still_gets_queued():
    q = review_queue(hits([("customer", "C9", "refund")]), SCORED, capacity=1)
    assert q.loc[0, "customer_id"] == "C9" and q.loc[0, "model_pct"] == 0.0


def test_capacity_limits_and_validation():
    assert len(review_queue(hits([]), SCORED, capacity=3)) == 3
    with pytest.raises(ValueError):
        review_queue(hits([]), SCORED, capacity=0)


def test_queue_precision():
    q = review_queue(hits([]), SCORED, capacity=4)
    labels = pd.Series({"C1": "refund_abuser", "C2": "genuine", "C3": "voucher_ring"})
    assert queue_precision(q, labels) == 0.5  # C4 has no label, counted as genuine


def test_queue_on_the_real_data(con, tables):
    from fraud_analytics import anomaly, overlap
    from fraud_analytics.report import RULES, labels_for
    from fraud_analytics.sql_runner import run_file

    rules = [(n, e, c) for n, e, c, _ in RULES if e == "customer"]
    res = {n: run_file(con, f"{n}.sql") for n, _, _ in rules}
    scored = anomaly.score(run_file(con, "15_customer_features.sql"))
    q = review_queue(overlap.rule_hits(res, rules), scored, capacity=300)
    assert len(q) == 300 and q["customer_id"].is_unique
    # the combined queue should be at least as precise as the model's top 300 alone
    lab = labels_for(tables, "customer")
    model_only = scored.nlargest(300, "iforest_score").assign(n_rules=0)
    assert queue_precision(q, lab) >= queue_precision(model_only, lab)
