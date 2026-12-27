# Results (synthetic data)

Produced by `python -m fraud_analytics.report` on the seeded synthetic data. The SQL in `sql/bigquery/` ran here on **DuckDB** after translation with sqlglot, not on BigQuery itself. Labels exist only because the data is made up.

Data: 11,688 customers, 500 sellers, 60 customer service agents, 86,962 orders and 4,293 refund requests across 6 areas, Oct 1 to Dec 20, 2026.

## 1. Detection rules (BigQuery SQL)

| rule                         | who      |   flagged | precision (any planted abuse)   | recall (this pattern)   |
|:-----------------------------|:---------|----------:|:--------------------------------|:------------------------|
| 10_customer_voucher_rings    | customer |      1364 | 100.0%                          | 95.8% (1364/1424)       |
| 11_customer_refund_abuse     | customer |       154 | 100.0%                          | 68.5% (137/200)         |
| 12_seller_self_buying        | seller   |        20 | 100.0%                          | 100.0% (20/20)          |
| 13_seller_price_spam         | seller   |        25 | 100.0%                          | 100.0% (25/25)          |
| 14_employee_refund_collusion | employee |         3 | 100.0%                          | 100.0% (3/3)            |

## 2. Customer anomaly model (Python, no labels used for training)

Precision / recall of the highest-scored customers against all planted abuse (base rate 17.0%):

| cut-off | Isolation Forest | robust z-score |
|---|---|---|
| top 100 | 64.0% / 3.5% | 55.0% / 3.0% |
| top 300 | 74.0% / 12.0% | 62.0% / 10.1% |
| top 500 | 77.8% / 21.1% | 72.6% / 19.7% |

Of the Isolation Forest's top 300, 60 abusive accounts were not flagged by the customer SQL rules, so the model adds coverage on top of the rules.

## 3. Area sales alerts

Each area's share of national GMV is compared with its previous 28 days. Using the share removes campaign days, which lift every area at once.

| area | day | direction | share | expected | z |
|---|---|---|---|---|---|
| Peshawar | 2026-11-25 | drop | 3.3% | 12.3% | -8.0 |
| Faisalabad | 2026-12-03 | spike | 26.8% | 10.7% | +10.8 |
| Faisalabad | 2026-12-04 | spike | 27.7% | 10.8% | +10.7 |
| Faisalabad | 2026-12-05 | spike | 22.8% | 11.0% | +6.6 |

Planted: fake-order burst in Faisalabad (Dec 3 to 5) and checkout outage in Peshawar (Nov 25).

![Area sales chart](area_sales_alerts.png)

Risk KPIs by area (`41_area_risk_summary.sql`):

| region                      | area       |   orders |         gmv |   cancel_rate |   refund_paid_share_of_gmv |   voucher_cost_share_of_gmv |   unverifiable_claims_per_1000_orders |   shared_device_order_share |
|:----------------------------|:-----------|---------:|------------:|--------------:|---------------------------:|----------------------------:|--------------------------------------:|----------------------------:|
| Sindh                       | Karachi    |    25975 | 110,245,900 |         0.05  |                     0.0325 |                      0.007  |                                 23.56 |                       0.028 |
| Punjab                      | Lahore     |    21200 |  96,962,670 |         0.051 |                     0.0337 |                      0.0063 |                                 24.91 |                       0.021 |
| Islamabad Capital Territory | Islamabad  |    12955 |  51,177,160 |         0.048 |                     0.0388 |                      0.0076 |                                 27.25 |                       0.02  |
| Khyber Pakhtunkhwa          | Peshawar   |    10725 |  45,387,490 |         0.049 |                     0.035  |                      0.0073 |                                 28.72 |                       0.025 |
| Punjab                      | Faisalabad |     9489 |  44,096,460 |         0.048 |                     0.0337 |                      0.0081 |                                 27.08 |                       0.073 |
| Sindh                       | Hyderabad  |     6618 |  28,582,110 |         0.049 |                     0.0273 |                      0.0076 |                                 21.15 |                       0.028 |

## 4. A/B test: refund cap (Nov 23 to Dec 20)

Treatment sends a refund to agent review when the customer already had 2+ refunds paid in 30 days or the amount is above Rs 1,500 (control reviews only above Rs 15,000). Randomized 50/50 by customer.

Sample ratio check: {'control': 5904, 'treatment': 5784}, chi-square p = 0.27.

| metric | control | treatment | difference [95% CI] | relative | p |
|---|---|---|---|---|---|
| Refund paid per order (Rs) | Rs 161 | Rs 117 | Rs -44 [Rs -69, Rs -19] | -27.2% | 0.0005 |
| Refund paid per abusive customer (Rs) | Rs 1,102 | Rs 509 | Rs -592 [Rs -877, Rs -307] | -53.8% | 0.0000 |
| Refund paid per good customer (Rs) | Rs 313 | Rs 283 | Rs -30 [Rs -88, Rs 29] | -9.4% | 0.3217 |
| Good customers with a refund denied (of those who asked) | 0.6% | 8.9% | 8.3% [5.7%, 10.9%] | +8.3 pts | 0.0000 |
| Orders per good customer | 298.5% | 293.2% | -5.3% [-17.1%, 6.4%] | -5.3 pts | 0.3744 |

Reading it: the cap cuts refund cost per order by 27.2%, mostly from abusive accounts. The cost is that 8.9% of good customers who asked for a refund were denied (vs 0.6%), and the change in their orders is not significant here. Insider-approved refunds do not drop at all, since those claims never reach a normal review, which is why the employee rule (14) is needed alongside it.

![A/B chart](ab_refund_cap.png)

Test design check (from the control arm, 80% power, 5% significance): with 5,784 customers per arm, the smallest change in refund paid per customer this test could reliably see is Rs 106 (24.1% of the control mean of Rs 442). Refund money is concentrated in few customers, so seeing a 10% change would need 33,557 customers per arm and a 20% change 8,390. This is why the test reports a ratio metric with a customer-level bootstrap and reads the good-customer guardrails with care.

## 5. Difference-in-differences: one voucher per device (Lahore, from Nov 16)

Not randomized, so Lahore is compared with the other five areas before and after, with area and week fixed effects and robust standard errors.

- Effect on new-user voucher cost per 100 orders: **Rs -519** (95% CI Rs -962 to Rs -76, p = 0.023).
- That is about 50.2% below what Lahore would have spent if it had followed the other areas.
- Pre-trend check (Lahore minus other areas, weekly, before the rule): slope +77 per week, p = 0.35. With only 6 pre-weeks this check is weak.

![DiD chart](did_voucher_rule.png)

## 6. Switchback test: delivery code (OTP) on and off by area and 4-hour block

Riders serve every customer in an area, so splitting customers would leak between groups. Here each area flips the rule on or off at random every 4 hours for 28 days. This test has its own simulated hourly data, with a planted effect of -0.90 claims per 100 orders.

- Effect on "not received" claims per 100 orders: **-1.02** (95% interval -1.22 to -0.82, randomization p = 0.0002, 1,008 area-blocks).
- Repeated on 200 fresh datasets, the 95% interval contained the true effect 94.5% of the time. Treating every order as independent, a common shortcut, managed only 66.5%.
- The first hour after each switch is dropped, because those orders are mixed. Keeping it shrinks the average estimate from -0.89 to -0.78.
- With no real effect, the test raised a false alarm in 3.5% of 200 runs (target 5%).

![Switchback chart](switchback_delivery_code.png)
