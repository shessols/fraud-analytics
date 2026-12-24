-- Rider-restaurant collusion (BigQuery Standard SQL)
-- Riders with an unusual rate of "not delivered" claims, very fast deliveries,
-- and a big share of their orders from one restaurant.
WITH rider_orders AS (
  SELECT
    o.rider_id,
    o.restaurant_id,
    o.city,
    o.delivery_minutes,
    IF(r.reason = 'not_delivered', 1, 0) AS not_delivered
  FROM `fraud_demo.orders` AS o
  LEFT JOIN `fraud_demo.refunds` AS r USING (order_id)
),
per_rider AS (
  SELECT
    rider_id,
    ANY_VALUE(city) AS city,
    COUNT(*) AS orders,
    SUM(not_delivered) AS not_delivered_claims,
    SAFE_DIVIDE(SUM(not_delivered), COUNT(*)) AS not_delivered_rate,
    SAFE_DIVIDE(COUNTIF(delivery_minutes < 15), COUNT(*)) AS fast_delivery_share
  FROM rider_orders
  GROUP BY rider_id
),
top_restaurant AS (
  SELECT rider_id, restaurant_id AS top_restaurant_id, COUNT(*) AS top_restaurant_orders
  FROM rider_orders
  GROUP BY rider_id, restaurant_id
  QUALIFY ROW_NUMBER() OVER (PARTITION BY rider_id ORDER BY COUNT(*) DESC, restaurant_id) = 1
),
scored AS (
  SELECT
    p.*,
    t.top_restaurant_id,
    SAFE_DIVIDE(t.top_restaurant_orders, p.orders) AS top_restaurant_share,
    SAFE_DIVIDE(
      p.not_delivered_rate - AVG(p.not_delivered_rate) OVER (PARTITION BY p.city),
      STDDEV(p.not_delivered_rate) OVER (PARTITION BY p.city)
    ) AS not_delivered_z
  FROM per_rider AS p
  JOIN top_restaurant AS t USING (rider_id)
)
SELECT
  rider_id,
  city,
  orders,
  not_delivered_claims,
  ROUND(not_delivered_rate, 3) AS not_delivered_rate,
  ROUND(not_delivered_z, 2) AS not_delivered_z,
  ROUND(fast_delivery_share, 3) AS fast_delivery_share,
  top_restaurant_id,
  ROUND(top_restaurant_share, 3) AS top_restaurant_share
FROM scored
WHERE not_delivered_z >= 4
  AND fast_delivery_share >= 0.1
  AND top_restaurant_share >= 0.15
ORDER BY not_delivered_z DESC
