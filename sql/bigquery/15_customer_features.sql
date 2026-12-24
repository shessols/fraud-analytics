-- Customer feature table for the Python anomaly model (BigQuery Standard SQL)
WITH device_sharing AS (
  SELECT device_id, COUNT(DISTINCT customer_id) AS accounts_on_device
  FROM `fraud_demo.orders`
  GROUP BY device_id
),
address_sharing AS (
  SELECT delivery_address_id, COUNT(DISTINCT customer_id) AS accounts_on_address
  FROM `fraud_demo.orders`
  GROUP BY delivery_address_id
),
orders_enriched AS (
  SELECT
    o.*,
    d.accounts_on_device,
    a.accounts_on_address,
    r.refund_id,
    r.reason,
    r.requested_amount
  FROM `fraud_demo.orders` AS o
  JOIN device_sharing AS d USING (device_id)
  JOIN address_sharing AS a USING (delivery_address_id)
  LEFT JOIN `fraud_demo.refunds` AS r USING (order_id)
)
SELECT
  e.customer_id,
  ANY_VALUE(c.area) AS area,
  COUNT(*) AS orders,
  AVG(e.gmv) AS avg_gmv,
  SAFE_DIVIDE(COUNT(e.refund_id), COUNT(*)) AS refund_rate,
  SAFE_DIVIDE(SUM(IFNULL(e.requested_amount, 0)), SUM(e.gmv)) AS refund_value_share,
  SAFE_DIVIDE(COUNTIF(e.reason IN ('item_not_received', 'empty_box')), COUNT(*)) AS unverifiable_rate,
  SAFE_DIVIDE(SUM(e.discount), SUM(e.gmv)) AS discount_share,
  MAX(e.accounts_on_device) AS max_accounts_on_device,
  MAX(e.accounts_on_address) AS max_accounts_on_address,
  SAFE_DIVIDE(COUNT(DISTINCT e.seller_id), COUNT(*)) AS seller_variety,
  TIMESTAMP_DIFF(MIN(e.order_ts), ANY_VALUE(c.signup_ts), HOUR) AS hours_signup_to_first_order
FROM orders_enriched AS e
JOIN `fraud_demo.customers` AS c USING (customer_id)
GROUP BY e.customer_id
