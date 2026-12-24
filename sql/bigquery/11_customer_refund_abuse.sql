-- Customers: refund abuse (BigQuery Standard SQL)
-- Customers whose refund rate is far above other customers in the same area, with most
-- claims of the hard-to-verify kind ("item not received", "empty box").
WITH per_customer AS (
  SELECT
    o.customer_id,
    ANY_VALUE(o.area) AS area,
    COUNT(*) AS orders,
    COUNT(r.refund_id) AS refunds,
    COUNTIF(r.reason IN ('item_not_received', 'empty_box')) AS unverifiable_claims,
    SUM(o.gmv) AS gmv,
    SUM(IFNULL(r.requested_amount, 0)) AS refund_requested
  FROM `fraud_demo.orders` AS o
  LEFT JOIN `fraud_demo.refunds` AS r USING (order_id)
  WHERE o.status = 'delivered'
  GROUP BY o.customer_id
),
rates AS (
  SELECT
    *,
    SAFE_DIVIDE(refunds, orders) AS refund_rate,
    SAFE_DIVIDE(refund_requested, gmv) AS refund_value_share,
    SAFE_DIVIDE(unverifiable_claims, refunds) AS unverifiable_share
  FROM per_customer
  WHERE orders >= 3
),
scored AS (
  SELECT
    *,
    SAFE_DIVIDE(
      refund_rate - AVG(refund_rate) OVER (PARTITION BY area),
      STDDEV(refund_rate) OVER (PARTITION BY area)
    ) AS refund_rate_z
  FROM rates
)
SELECT
  customer_id,
  area,
  orders,
  refunds,
  ROUND(refund_rate, 3) AS refund_rate,
  ROUND(refund_value_share, 3) AS refund_value_share,
  ROUND(unverifiable_share, 3) AS unverifiable_share,
  ROUND(refund_rate_z, 2) AS refund_rate_z,
  refund_requested
FROM scored
WHERE refunds >= 3
  AND refund_rate >= 0.25
  AND refund_rate_z >= 3
  AND unverifiable_share >= 0.6
ORDER BY refund_requested DESC
