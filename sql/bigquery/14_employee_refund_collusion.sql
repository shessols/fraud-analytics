-- Employees: insider refund abuse (BigQuery Standard SQL)
-- Customer service agents who keep approving refunds for the same few customers,
-- outside working hours, and almost never deny.
WITH reviews AS (
  SELECT
    r.reviewed_by AS employee_id,
    r.customer_id,
    r.decision,
    r.paid_amount,
    EXTRACT(HOUR FROM r.decided_ts) AS decided_hour
  FROM `fraud_demo.refunds` AS r
  WHERE r.reviewed_by IS NOT NULL
),
customer_counts AS (
  SELECT employee_id, customer_id, COUNT(*) AS n
  FROM reviews
  GROUP BY employee_id, customer_id
),
repeat_share AS (
  SELECT employee_id, SAFE_DIVIDE(SUM(IF(n >= 3, n, 0)), SUM(n)) AS repeat_customer_share
  FROM customer_counts
  GROUP BY employee_id
),
per_agent AS (
  SELECT
    employee_id,
    COUNT(*) AS reviews,
    COUNT(DISTINCT customer_id) AS customers,
    SAFE_DIVIDE(COUNTIF(decision = 'denied'), COUNT(*)) AS deny_rate,
    SUM(paid_amount) AS approved_value,
    SAFE_DIVIDE(COUNTIF(decided_hour < 8 OR decided_hour >= 22), COUNT(*)) AS after_hours_share
  FROM reviews
  GROUP BY employee_id
)
SELECT
  a.employee_id,
  e.hub,
  a.reviews,
  a.customers,
  ROUND(a.deny_rate, 3) AS deny_rate,
  ROUND(a.after_hours_share, 3) AS after_hours_share,
  ROUND(r.repeat_customer_share, 3) AS repeat_customer_share,
  a.approved_value
FROM per_agent AS a
JOIN repeat_share AS r USING (employee_id)
JOIN `fraud_demo.employees` AS e USING (employee_id)
WHERE r.repeat_customer_share >= 0.5
  AND a.after_hours_share >= 0.3
ORDER BY a.approved_value DESC
