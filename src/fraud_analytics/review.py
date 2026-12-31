"""One review queue for the customer team, built from the rules and the anomaly model.

Analysts can only check so many accounts a day. The queue puts customers that SQL
rules flagged first (more rules first, then the more unusual by the model), and
fills the rest of the day's capacity with the model's most unusual customers that
no rule caught. Each row says why it is there, so a reviewer knows where to look.
"""

from __future__ import annotations

import pandas as pd

QUEUE_COLUMNS = ["rank", "customer_id", "n_rules", "rules", "model_pct", "reason"]


def review_queue(hits: pd.DataFrame, scored: pd.DataFrame, capacity: int = 300) -> pd.DataFrame:
    """Top `capacity` customers to review.

    hits:   rule hits from overlap.rule_hits (entity_type, entity_id, rule)
    scored: anomaly.score output (customer_id, iforest_score, top_feature)

    Order: number of rules hit, then the model's percentile (0 to 1), so any rule hit
    outranks a model-only case, and the model breaks ties between rule hits.
    """
    if capacity < 1:
        raise ValueError("capacity must be at least 1")
    cust = hits[hits["entity_type"] == "customer"]
    by_rule = (
        cust.groupby("entity_id")["rule"]
        .agg(n_rules="nunique", rules=lambda r: ", ".join(sorted(set(r))))
        .rename_axis("customer_id")
        .reset_index()
    )
    model = scored[["customer_id", "iforest_score", "top_feature"]].copy()
    model["model_pct"] = model["iforest_score"].rank(pct=True).round(4)
    q = model.merge(by_rule, on="customer_id", how="outer")
    q["n_rules"] = q["n_rules"].fillna(0).astype(int)
    q["model_pct"] = q["model_pct"].fillna(0.0)
    q["rules"] = q["rules"].fillna("")
    q["reason"] = q["rules"].where(
        q["n_rules"] > 0, "model: unusual " + q["top_feature"].fillna("behaviour").astype(str)
    )
    q = q.sort_values(["n_rules", "model_pct", "customer_id"], ascending=[False, False, True]).head(
        capacity
    )
    q = q.reset_index(drop=True)
    q["rank"] = q.index + 1
    return q[QUEUE_COLUMNS]


def queue_precision(queue: pd.DataFrame, labels: pd.Series) -> float:
    """Share of queued customers that are planted abuse (labels: customer_id -> label)."""
    if queue.empty:
        return float("nan")
    return float((labels.reindex(queue["customer_id"]).fillna("genuine") != "genuine").mean())
