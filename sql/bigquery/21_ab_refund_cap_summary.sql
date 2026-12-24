-- A/B test exp_refund_cap: arm-level summary (BigQuery Standard SQL)
-- Rates per 100 orders so arms of slightly different size compare fairly.
WITH c AS (
  SELECT
    a.variant,
    a.customer_id,
    o.order_id,
    r.paid_amount,
    r.decision
  FROM `fraud_demo.experiment_assignments` AS a
  LEFT JOIN `fraud_demo.orders` AS o
    ON o.customer_id = a.customer_id
    AND o.order_ts >= TIMESTAMP '2026-11-23 00:00:00'
    AND o.order_ts < TIMESTAMP '2026-12-21 00:00:00'
  LEFT JOIN `fraud_demo.refunds` AS r USING (order_id)
  WHERE a.experiment_id = 'exp_refund_cap'
)
SELECT
  variant,
  COUNT(DISTINCT customer_id) AS customers,
  COUNT(order_id) AS orders,
  COUNTIF(decision IS NOT NULL) AS refund_requests,
  ROUND(SUM(IFNULL(paid_amount, 0)), 0) AS refund_paid,
  ROUND(SAFE_DIVIDE(SUM(IFNULL(paid_amount, 0)), COUNT(order_id)) * 100, 1)
    AS refund_paid_per_100_orders,
  COUNTIF(decision = 'denied') AS refunds_denied
FROM c
GROUP BY variant
ORDER BY variant
