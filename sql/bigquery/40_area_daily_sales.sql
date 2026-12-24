-- Areas: daily sales by area (BigQuery Standard SQL)
-- Input for the area sales anomaly check in Python.
SELECT
  area,
  DATE(order_ts) AS day,
  COUNT(*) AS orders,
  COUNTIF(status = 'delivered') AS delivered_orders,
  COUNT(DISTINCT customer_id) AS customers,
  COUNT(DISTINCT seller_id) AS sellers,
  ROUND(SUM(gmv), 0) AS gmv,
  ROUND(SUM(discount), 0) AS voucher_cost
FROM `fraud_demo.orders`
GROUP BY area, day
ORDER BY area, day
