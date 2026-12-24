# Results (synthetic data)

Produced by `python -m fraud_analytics.report` on the seeded synthetic data. The SQL in `sql/bigquery/` ran here on **DuckDB** after translation with sqlglot, not on BigQuery itself. Labels exist only because the data is made up.

Data: 10,793 customers, 79,935 orders, 4,965 refund requests, Oct 1 to Dec 20, 2026.

## 1. Detection rules (BigQuery SQL)

| rule               |   flagged | precision (any fraud)   | recall (target pattern)   |
|:-------------------|----------:|:------------------------|:--------------------------|
| 10_voucher_rings   |       682 | 100.0%                  | 95.0% (682/718)           |
| 11_refund_abuse    |       184 | 100.0%                  | 63.5% (127/200)           |
| 12_rider_collusion |         5 | 100.0%                  | 100.0% (5/5 riders)       |

## 2. Anomaly model (Python, no labels used for training)

Precision / recall of the highest-scored customers against all planted fraud:

| cut-off | Isolation Forest | robust z-score |
|---|---|---|
| top 100 | 69.0% / 7.2% | 58.0% / 6.0% |
| top 300 | 84.0% / 26.2% | 77.7% / 24.2% |
| top 500 | 87.4% / 45.4% | 78.6% / 40.8% |

Of the Isolation Forest's top 300, 11 fraud accounts were not flagged by the SQL rules, so the model adds coverage on top of the rules.

## 3. A/B test: refund cap (Nov 23 to Dec 20)

Treatment sends a refund to review when the customer already had 2+ refunds paid in 30 days or the amount is above Rs 1,500. Randomized 50/50 by customer.

Sample ratio check: {'control': 5445, 'treatment': 5348}, chi-square p = 0.35 (no mismatch).

| metric | control | treatment | difference [95% CI] | relative | p |
|---|---|---|---|---|---|
| Refund paid per order (Rs) | Rs 90 | Rs 49 | Rs -41 [Rs -52, Rs -29] | -45.4% | 0.0005 |
| Refund paid per abusive customer (Rs) | Rs 1,587 | Rs 354 | Rs -1,233 [Rs -1,526, Rs -939] | -77.7% | 0.0000 |
| Refund paid per good customer (Rs) | Rs 106 | Rs 105 | Rs -1 [Rs -16, Rs 14] | -0.8% | 0.9081 |
| Good customers with a refund denied (of those who asked) | 0.000 | 0.026 | 0.026 [0.012, 0.041] | n/a | 0.0002 |
| Orders per good customer | 2.824 | 2.720 | -0.105 [-0.218, 0.009] | -3.7% | 0.0703 |

Reading it: the cap cuts refund cost per order, almost all of it from abusive accounts. The price is a small share of good customers getting a refund denied, and a dip in their orders that is not significant at 5% here. Before a full rollout I would rerun with a longer window to size that dip.

![A/B chart](ab_refund_cap.png)

## 4. Difference-in-differences: one voucher per device (Lahore, from Nov 16)

Not randomized, so Lahore is compared with Karachi and Islamabad before and after, with city and week fixed effects and robust standard errors.

- Effect on new-user voucher cost per 100 orders: **Rs -397** (95% CI Rs -695 to Rs -99, p = 0.012).
- That is about 51.0% below what Lahore would have spent if it had followed the control cities.
- Pre-trend check (Lahore minus control, weekly, before the rule): slope +80 per week, p = 0.12. No significant drift, though with only 6 pre-weeks this check is weak.

![DiD chart](did_voucher_rule.png)
