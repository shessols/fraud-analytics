"""Unsupervised anomaly scoring on the customer feature table (13_customer_features.sql).

Two scores, both without using labels:

* robust z-score: for each feature, (x - median) / (1.4826 * MAD); a customer's score is
  the largest of these, so one extreme behaviour is enough to stand out.
* Isolation Forest: scikit-learn's tree model that isolates unusual combinations.

Labels from the synthetic data are only used afterwards to measure precision and recall.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = [
    "refund_rate",
    "refund_value_share",
    "unverifiable_rate",
    "discount_share",
    "max_accounts_on_device",
    "max_accounts_on_address",
    "avg_delivery_minutes",
]
# direction of "suspicious": +1 high is bad, -1 low is bad
DIRECTION = {"avg_delivery_minutes": -1}


def prepare(features: pd.DataFrame) -> pd.DataFrame:
    X = features[FEATURES].astype(float).fillna(0.0)
    return X


def robust_z(X: pd.DataFrame) -> pd.DataFrame:
    med = X.median()
    mad = (X - med).abs().median() * 1.4826
    # features that are zero for most customers have MAD 0; fall back to std
    scale = mad.where(mad > 0, X.std()).replace(0, 1.0)
    z = (X - med) / scale
    for col, sign in DIRECTION.items():
        z[col] = z[col] * sign
    return z


def score(features: pd.DataFrame, seed: int = 0, contamination: float = 0.05) -> pd.DataFrame:
    X = prepare(features)
    z = robust_z(X)
    model = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed)
    model.fit(X)
    out = features[["customer_id", "orders"]].copy()
    out["robust_z_max"] = z.max(axis=1)
    out["top_feature"] = z.idxmax(axis=1)
    out["iforest_score"] = -model.score_samples(X)  # higher = more unusual
    out["iforest_flag"] = model.predict(X) == -1
    return out.sort_values("iforest_score", ascending=False).reset_index(drop=True)


def precision_recall_at_k(
    scored: pd.DataFrame, labels: pd.Series, score_col: str, k: int
) -> tuple[float, float]:
    top = scored.nlargest(k, score_col)["customer_id"]
    is_fraud = labels != "genuine"
    hits = is_fraud.reindex(top).fillna(False).sum()
    total = is_fraud.reindex(scored["customer_id"]).fillna(False).sum()
    return hits / k, (hits / total if total else np.nan)
