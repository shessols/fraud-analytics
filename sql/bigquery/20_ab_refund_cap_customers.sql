-- A/B test exp_refund_cap: one row per assigned customer (BigQuery Standard SQL)
-- Test window: 2026-11-23 to 2026-12-20 (4 weeks). Every assigned customer is kept,
-- with zeros if they did not order, so both arms stay comparable (intent to treat).
-- The label column exists only because the data is synthetic.
WITH test_orders AS (
  SELECT customer_id, COUNT(*) AS orders, SUM(gmv) AS gmv
  FROM `fraud_demo.orders`
  WHERE order_ts >= TIMESTAMP '2026-11-23 00:00:00'
    AND order_ts < TIMESTAMP '2026-12-21 00:00:00'
  GROUP BY customer_id
),
test_refunds AS (
  SELECT
    customer_id,
    COUNT(*) AS refund_requests,
    SUM(requested_amount) AS refund_requested,
    SUM(paid_amount) AS refund_paid,
    COUNTIF(decision = 'denied') AS refunds_denied,
    COUNTIF(decision IN ('denied', 'approved_after_review')) AS refunds_reviewed
  FROM `fraud_demo.refunds`
  WHERE requested_ts >= TIMESTAMP '2026-11-23 00:00:00'
    AND requested_ts < TIMESTAMP '2026-12-21 00:00:00'
  GROUP BY customer_id
)
SELECT
  a.customer_id,
  a.variant,
  l.label,
  IFNULL(o.orders, 0) AS orders,
  IFNULL(o.gmv, 0) AS gmv,
  IFNULL(r.refund_requests, 0) AS refund_requests,
  IFNULL(r.refund_requested, 0) AS refund_requested,
  IFNULL(r.refund_paid, 0) AS refund_paid,
  IFNULL(r.refunds_denied, 0) AS refunds_denied,
  IFNULL(r.refunds_reviewed, 0) AS refunds_reviewed
FROM `fraud_demo.experiment_assignments` AS a
JOIN `fraud_demo.customers` AS c USING (customer_id)
JOIN `fraud_demo.labels` AS l
  ON l.entity_type = 'customer' AND l.entity_id = a.customer_id
LEFT JOIN test_orders AS o USING (customer_id)
LEFT JOIN test_refunds AS r USING (customer_id)
WHERE a.experiment_id = 'exp_refund_cap'
  AND c.signup_ts < TIMESTAMP '2026-12-21 00:00:00'
