-- Difference-in-differences input: one new-user voucher per device (BigQuery Standard SQL)
-- Lahore turned the rule on 2026-11-16; Karachi and Islamabad did not.
-- One row per city and week with the new-user voucher cost per 100 orders.
SELECT
  city,
  DATE(TIMESTAMP_TRUNC(order_ts, WEEK(MONDAY))) AS week_start,
  IF(city = 'Lahore', 1, 0) AS treated,
  IF(DATE(TIMESTAMP_TRUNC(order_ts, WEEK(MONDAY))) >= DATE '2026-11-16', 1, 0) AS post,
  COUNT(*) AS orders,
  COUNTIF(voucher_code = 'WELCOME50') AS welcome_redemptions,
  SUM(IF(voucher_code = 'WELCOME50', discount, 0)) AS welcome_cost,
  ROUND(SAFE_DIVIDE(SUM(IF(voucher_code = 'WELCOME50', discount, 0)), COUNT(*)) * 100, 2)
    AS welcome_cost_per_100_orders
FROM `fraud_demo.orders`
WHERE order_ts >= TIMESTAMP '2026-10-05 00:00:00'
  AND order_ts < TIMESTAMP '2026-12-21 00:00:00'
GROUP BY city, week_start, treated, post
ORDER BY city, week_start
