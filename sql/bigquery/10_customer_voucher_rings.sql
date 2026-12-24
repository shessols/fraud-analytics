-- Customers: new-user voucher farming rings (BigQuery Standard SQL)
-- New accounts whose first order used the new-user voucher, grouped by the device
-- and by the delivery address they share. A cluster of 3+ such accounts created
-- within 14 days of each other is flagged. One row per flagged account, keeping its
-- strongest link.
WITH first_orders AS (
  SELECT
    o.customer_id,
    o.device_id,
    o.delivery_address_id,
    o.voucher_code,
    o.discount,
    ROW_NUMBER() OVER (PARTITION BY o.customer_id ORDER BY o.order_ts) AS rn
  FROM `fraud_demo.orders` AS o
),
welcome AS (
  SELECT f.customer_id, f.device_id, f.delivery_address_id, f.discount, c.area, c.signup_ts
  FROM first_orders AS f
  JOIN `fraud_demo.customers` AS c USING (customer_id)
  WHERE f.rn = 1 AND f.voucher_code = 'WELCOME50'
),
links AS (
  SELECT 'device' AS link_type, device_id AS link_id, customer_id, area, signup_ts, discount
  FROM welcome
  UNION ALL
  SELECT 'address' AS link_type, delivery_address_id AS link_id, customer_id, area, signup_ts, discount
  FROM welcome
),
clusters AS (
  SELECT
    link_type,
    link_id,
    COUNT(DISTINCT customer_id) AS linked_accounts,
    TIMESTAMP_DIFF(MAX(signup_ts), MIN(signup_ts), HOUR) AS signup_span_hours,
    SUM(discount) AS voucher_cost
  FROM links
  GROUP BY link_type, link_id
  HAVING COUNT(DISTINCT customer_id) >= 3
    AND TIMESTAMP_DIFF(MAX(signup_ts), MIN(signup_ts), HOUR) <= 14 * 24
)
SELECT
  l.customer_id,
  l.area,
  c.link_type,
  c.link_id,
  c.linked_accounts,
  c.signup_span_hours,
  c.voucher_cost AS cluster_voucher_cost
FROM links AS l
JOIN clusters AS c USING (link_type, link_id)
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY l.customer_id ORDER BY c.linked_accounts DESC, c.link_type
) = 1
ORDER BY c.linked_accounts DESC, c.link_id, l.customer_id
