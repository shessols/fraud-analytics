"""Causal analysis of the two simulated interventions.

* `ab_test`  - randomized refund-cap test (20_ab_refund_cap_customers.sql).
* `did`      - difference-in-differences for the Lahore voucher rule
               (30_did_voucher_rule_weekly.sql).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class Estimate:
    name: str
    control: float
    treatment: float
    diff: float
    ci_low: float
    ci_high: float
    p_value: float

    @property
    def relative(self) -> float:
        return self.diff / self.control if self.control else float("nan")


def srm_check(df: pd.DataFrame) -> float:
    """Sample ratio mismatch: chi-square p-value against the planned 50/50 split."""
    counts = df["variant"].value_counts().reindex(["control", "treatment"]).to_numpy()
    return float(stats.chisquare(counts).pvalue)


def ratio_metric(
    df: pd.DataFrame, num: str, den: str, name: str, n_boot: int = 2000, seed: int = 0
) -> Estimate:
    """Ratio of sums per arm (e.g. refund Rs per order) with a customer-level bootstrap CI.

    Resampling customers, not orders, keeps the CI honest when one customer places many
    orders (the analysis unit matches the randomization unit).
    """
    rng = np.random.default_rng(seed)
    if "customer_id" in df.columns:  # fixed row order, so the seeded bootstrap repeats exactly
        df = df.sort_values("customer_id")
    arms = {v: g[[num, den]].to_numpy(dtype=float) for v, g in df.groupby("variant")}
    c, t = arms["control"], arms["treatment"]

    def ratio(a: np.ndarray) -> float:
        return a[:, 0].sum() / a[:, 1].sum()

    point_c, point_t = ratio(c), ratio(t)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        bc = c[rng.integers(0, len(c), len(c))]
        bt = t[rng.integers(0, len(t), len(t))]
        diffs[i] = ratio(bt) - ratio(bc)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # two-sided bootstrap p-value for "no difference"
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return Estimate(name, point_c, point_t, point_t - point_c, lo, hi, max(p, 1 / n_boot))


def mean_metric(df: pd.DataFrame, col: str, name: str) -> Estimate:
    """Per-customer mean with Welch's t-test and a normal-approximation CI."""
    c = df.loc[df.variant == "control", col].astype(float)
    t = df.loc[df.variant == "treatment", col].astype(float)
    res = stats.ttest_ind(t, c, equal_var=False)
    diff = t.mean() - c.mean()
    se = np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
    return Estimate(name, c.mean(), t.mean(), diff, diff - 1.96 * se, diff + 1.96 * se, res.pvalue)


def proportion_metric(df: pd.DataFrame, flag: pd.Series, name: str) -> Estimate:
    """Two-proportion z-test."""
    g = df.assign(_f=flag.astype(int)).groupby("variant")["_f"].agg(["sum", "count"])
    x_c, n_c = g.loc["control"]
    x_t, n_t = g.loc["treatment"]
    p_c, p_t = x_c / n_c, x_t / n_t
    pooled = (x_c + x_t) / (n_c + n_t)
    se0 = np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se0 if se0 > 0 else np.inf
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    diff = p_t - p_c
    p_value = 2 * stats.norm.sf(abs(z))
    return Estimate(name, p_c, p_t, diff, diff - 1.96 * se, diff + 1.96 * se, p_value)


def sample_size_per_arm(sd: float, mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Customers needed in each arm to detect an absolute change `mde` in a per-customer mean.

    Two-sided two-sample test, equal arms: n = 2 * (z_(1-alpha/2) + z_power)^2 * sd^2 / mde^2.
    """
    if mde <= 0 or sd <= 0:
        raise ValueError("sd and mde must be positive")
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(2 * (z * sd / mde) ** 2))


def minimum_detectable_effect(sd: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest absolute change in a per-customer mean that `n` customers per arm can detect."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * sd * np.sqrt(2 / n))


def power_check(df: pd.DataFrame, col: str = "refund_paid") -> dict:
    """Test design check from the control arm: how small an effect this test could see,
    and how many customers a test needs to see a 10% or 20% change."""
    control = df.loc[df.variant == "control", col].astype(float)
    n = int(df.variant.value_counts().min())
    mean, sd = float(control.mean()), float(control.std(ddof=1))
    mde = minimum_detectable_effect(sd, n)
    return {
        "metric": col,
        "control_mean": mean,
        "control_sd": sd,
        "n_per_arm": n,
        "mde": mde,
        "mde_relative": mde / mean if mean else float("nan"),
        "n_for_10pct": sample_size_per_arm(sd, 0.10 * mean),
        "n_for_20pct": sample_size_per_arm(sd, 0.20 * mean),
    }


def ab_test(df: pd.DataFrame) -> dict:
    """Refund-cap test: fraud loss caught against good customers hurt."""
    good = df[df.label == "genuine"]
    bad = df[df.label != "genuine"]
    good_requesters = good[good.refund_requests > 0]
    return {
        "srm_p_value": srm_check(df),
        "arm_sizes": df.variant.value_counts().to_dict(),
        # primary metric, all customers (intent to treat)
        "refund_per_order": ratio_metric(df, "refund_paid", "orders", "Refund paid per order (Rs)"),
        # where the savings came from
        "abuser_refund_per_customer": mean_metric(
            bad, "refund_paid", "Refund paid per abusive customer (Rs)"
        ),
        "good_refund_per_customer": mean_metric(
            good, "refund_paid", "Refund paid per good customer (Rs)"
        ),
        # guardrails
        "good_denied_share": proportion_metric(
            good_requesters,
            good_requesters.refunds_denied > 0,
            "Good customers with a refund denied (of those who asked)",
        ),
        "good_orders_per_customer": mean_metric(good, "orders", "Orders per good customer"),
    }


def _ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS with HC1 heteroskedasticity-robust standard errors."""
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    meat = X.T @ (X * resid[:, None] ** 2)
    cov = xtx_inv @ meat @ xtx_inv * n / (n - k)
    return beta, np.sqrt(np.diag(cov))


def did(weekly: pd.DataFrame, outcome: str = "welcome_cost_per_100_orders") -> dict:
    """Two-way fixed effects DiD: y = area FE + week FE + b * (treated x post).

    Also returns the simple 2x2 means and a pre-trend check (does the Lahore-minus-
    control gap drift before the rollout?).
    """
    d = weekly.copy()
    d["week_start"] = pd.to_datetime(d["week_start"])
    d["treated_post"] = d["treated"] * d["post"]
    areas = pd.get_dummies(d["area"], prefix="area", drop_first=True, dtype=float)
    weeks = pd.get_dummies(d["week_start"], prefix="wk", drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(d)), d["treated_post"], areas, weeks]).astype(float)
    y = d[outcome].to_numpy(dtype=float)
    beta, se = _ols(X, y)
    est, est_se = beta[1], se[1]
    dof = len(d) - X.shape[1]
    p = 2 * stats.t.sf(abs(est / est_se), dof)

    means = d.groupby(["treated", "post"])[outcome].mean().unstack()
    simple = (means.loc[1, 1] - means.loc[1, 0]) - (means.loc[0, 1] - means.loc[0, 0])

    pre = d[d.post == 0]
    gap = (
        pre.groupby(["week_start", "treated"])[outcome].mean().unstack().pipe(lambda g: g[1] - g[0])
    )
    slope = stats.linregress(np.arange(len(gap)), gap.to_numpy())
    return {
        "estimate": est,
        "ci_low": est - stats.t.ppf(0.975, dof) * est_se,
        "ci_high": est + stats.t.ppf(0.975, dof) * est_se,
        "p_value": p,
        "simple_2x2": simple,
        "means": means,
        "pre_trend_slope": slope.slope,
        "pre_trend_p_value": slope.pvalue,
    }
