-- Areas: risk KPIs by area and region (BigQuery Standard SQL)
-- Sales, refund and voucher cost as a share of GMV, cancellations, and how much
-- volume runs on devices shared by 3+ accounts.
WITH shared_devices AS (
  SELECT device_id
  FROM `fraud_demo.orders`
  GROUP BY device_id
  HAVING COUNT(DISTINCT customer_id) >= 3
),
o AS (
  SELECT
    o.*,
    r.paid_amount,
    r.reason,
    sd.device_id IS NOT NULL AS on_shared_device
  FROM `fraud_demo.orders` AS o
  LEFT JOIN `fraud_demo.refunds` AS r USING (order_id)
  LEFT JOIN shared_devices AS sd USING (device_id)
)
SELECT
  a.region,
  o.area,
  COUNT(*) AS orders,
  ROUND(SUM(o.gmv), 0) AS gmv,
  ROUND(SAFE_DIVIDE(COUNTIF(o.status = 'cancelled'), COUNT(*)), 3) AS cancel_rate,
  ROUND(SAFE_DIVIDE(SUM(IFNULL(o.paid_amount, 0)), SUM(o.gmv)), 4) AS refund_paid_share_of_gmv,
  ROUND(SAFE_DIVIDE(SUM(o.discount), SUM(o.gmv)), 4) AS voucher_cost_share_of_gmv,
  ROUND(SAFE_DIVIDE(COUNTIF(o.reason IN ('item_not_received', 'empty_box')), COUNT(*)) * 1000, 2)
    AS unverifiable_claims_per_1000_orders,
  ROUND(SAFE_DIVIDE(COUNTIF(o.on_shared_device), COUNT(*)), 3) AS shared_device_order_share
FROM o
JOIN `fraud_demo.areas` AS a USING (area)
GROUP BY a.region, o.area
ORDER BY gmv DESC
