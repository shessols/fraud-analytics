-- Sellers: fake campaign discounts (BigQuery Standard SQL)
-- A product is flagged when its list price was raised 30%+ in the two weeks before a
-- campaign, and the campaign sale price is still at least 90% of the normal price,
-- so the "discount" shoppers see is mostly invented.
WITH baseline AS (
  SELECT pc.product_id, pc.seller_id, c.campaign_id, pc.list_price AS normal_price
  FROM `fraud_demo.price_changes` AS pc
  CROSS JOIN `fraud_demo.campaigns` AS c
  WHERE pc.effective_ts <= TIMESTAMP_SUB(c.start_ts, INTERVAL 14 DAY)
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY pc.product_id, c.campaign_id ORDER BY pc.effective_ts DESC
  ) = 1
),
pre_campaign AS (
  SELECT pc.product_id, c.campaign_id, MAX(pc.list_price) AS max_list_before
  FROM `fraud_demo.price_changes` AS pc
  CROSS JOIN `fraud_demo.campaigns` AS c
  WHERE pc.effective_ts > TIMESTAMP_SUB(c.start_ts, INTERVAL 14 DAY)
    AND pc.effective_ts < c.start_ts
  GROUP BY pc.product_id, c.campaign_id
),
during AS (
  SELECT pc.product_id, c.campaign_id, pc.list_price AS shown_list, pc.sale_price AS campaign_price
  FROM `fraud_demo.price_changes` AS pc
  JOIN `fraud_demo.campaigns` AS c ON pc.effective_ts = c.start_ts
),
products AS (
  SELECT
    b.seller_id,
    b.product_id,
    b.campaign_id,
    b.normal_price,
    d.shown_list,
    d.campaign_price,
    SAFE_DIVIDE(d.shown_list - d.campaign_price, d.shown_list) AS shown_discount,
    SAFE_DIVIDE(b.normal_price - d.campaign_price, b.normal_price) AS real_discount,
    IFNULL(p.max_list_before, 0) >= 1.3 * b.normal_price
      AND d.campaign_price >= 0.9 * b.normal_price AS fake_discount
  FROM baseline AS b
  JOIN during AS d USING (product_id, campaign_id)
  LEFT JOIN pre_campaign AS p USING (product_id, campaign_id)
)
SELECT
  seller_id,
  COUNT(*) AS campaign_listings,
  COUNTIF(fake_discount) AS fake_discount_listings,
  ROUND(AVG(IF(fake_discount, shown_discount, NULL)), 3) AS avg_shown_discount,
  ROUND(AVG(IF(fake_discount, real_discount, NULL)), 3) AS avg_real_discount
FROM products
GROUP BY seller_id
HAVING COUNTIF(fake_discount) >= 2
ORDER BY fake_discount_listings DESC, seller_id
