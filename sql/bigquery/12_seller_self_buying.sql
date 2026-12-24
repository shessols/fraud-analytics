-- Sellers: self-buying / fake orders (BigQuery Standard SQL)
-- Sellers whose orders come from the seller's own device or are shipped to the
-- seller's own warehouse, or are concentrated on a handful of young buyer accounts.
WITH seller_orders AS (
  SELECT
    o.seller_id,
    s.area,
    o.customer_id,
    o.discount,
    o.voucher_code,
    o.device_id = s.owner_device_id OR o.delivery_address_id = s.warehouse_address_id AS linked,
    TIMESTAMP_DIFF(o.order_ts, c.signup_ts, DAY) < 60 AS young_buyer
  FROM `fraud_demo.orders` AS o
  JOIN `fraud_demo.sellers` AS s ON s.seller_id = o.seller_id
  JOIN `fraud_demo.customers` AS c ON c.customer_id = o.customer_id
),
per_seller AS (
  SELECT
    seller_id,
    ANY_VALUE(area) AS area,
    COUNT(*) AS orders,
    COUNT(DISTINCT customer_id) AS buyers,
    COUNTIF(linked) AS linked_orders,
    COUNTIF(young_buyer) AS young_buyer_orders,
    SUM(IF(voucher_code = 'SALE10', discount, 0)) AS campaign_voucher_cost
  FROM seller_orders
  GROUP BY seller_id
),
buyer_counts AS (
  SELECT
    seller_id,
    customer_id,
    COUNT(*) AS n,
    ROW_NUMBER() OVER (PARTITION BY seller_id ORDER BY COUNT(*) DESC, customer_id) AS rn
  FROM seller_orders
  GROUP BY seller_id, customer_id
),
top_buyers AS (
  SELECT seller_id, SUM(n) AS top10_buyer_orders
  FROM buyer_counts
  WHERE rn <= 10
  GROUP BY seller_id
)
SELECT
  p.seller_id,
  p.area,
  p.orders,
  p.buyers,
  p.linked_orders,
  ROUND(SAFE_DIVIDE(p.linked_orders, p.orders), 3) AS linked_share,
  ROUND(SAFE_DIVIDE(t.top10_buyer_orders, p.orders), 3) AS top10_buyer_share,
  ROUND(SAFE_DIVIDE(p.young_buyer_orders, p.orders), 3) AS young_buyer_share,
  p.campaign_voucher_cost
FROM per_seller AS p
JOIN top_buyers AS t USING (seller_id)
WHERE SAFE_DIVIDE(p.linked_orders, p.orders) >= 0.05
  OR SAFE_DIVIDE(t.top10_buyer_orders, p.orders) >= 0.25
ORDER BY linked_share DESC, top10_buyer_share DESC
