-- SQLite tables and views are prepared by verify_answers.py

-- Q1 Delivered orders after cleaning (all 16 weeks)
SELECT COUNT(*) AS delivered_orders
FROM delivered;

-- Q2 Net GMV (GMV − refunds) by city since launch, ranked
SELECT d.city_clean,
       ROUND(SUM(d.net_gmv), 2) AS net_gmv
FROM delivered_since_launch d
GROUP BY d.city_clean
ORDER BY net_gmv DESC;

-- Q3 Share of orders since launch that are night orders (%)
SELECT ROUND(100.0 * AVG(CASE WHEN is_night THEN 1 ELSE 0 END), 2) AS night_share_pct
FROM delivered_since_launch;

-- Q4 Average order value (GMV) — Night vs Day since launch
SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
       ROUND(AVG(gmv), 2) AS aov_gmv
FROM delivered_since_launch
GROUP BY 1;

-- Q5 On-time % (delivered ≤ promised minutes) — Night vs Day
SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
       ROUND(100.0 * AVG(CASE WHEN delivered_minutes <= promised_minutes THEN 1 ELSE 0 END), 2) AS on_time_pct
FROM delivered_since_launch
GROUP BY 1;

-- Q6 Contribution margin per order — Night vs Day (incl. all store-nights)
SELECT is_night,
 ROUND((SUM(cm_before_store) - CASE WHEN is_night THEN
 (SELECT SUM(fixed_cost) FROM calendar) ELSE 0 END) / COUNT(*), 2) AS cm_per_order
FROM delivered_since_launch GROUP BY is_night;

-- Q7 City with most negative contribution margin per night order
SELECT city_clean,
 ROUND((SUM(cm_before_store) - (SELECT SUM(fixed_cost) FROM calendar
 WHERE city = n.city_clean)) / COUNT(*), 2) AS cm_per_order
FROM delivered_since_launch_night n GROUP BY city_clean
ORDER BY cm_per_order LIMIT 1;

-- Q8 Night repeat rate (% with 2+ night orders since launch)
WITH cust_night AS (
  SELECT customer_id, COUNT(*) AS n_orders
  FROM delivered_since_launch
  WHERE is_night = TRUE
  GROUP BY customer_id
)
SELECT ROUND(100.0 * AVG(CASE WHEN n_orders >= 2 THEN 1 ELSE 0 END), 2) AS night_repeat_rate_pct
FROM cust_night;

-- Q9 Refund rate (refunded GMV / GMV %) — Night vs Day
SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
       ROUND(100.0 * SUM(refund_gmv) / SUM(gmv), 2) AS refund_rate_pct
FROM delivered_since_launch
GROUP BY 1;

-- Q10 Duplicate order rows removed
SELECT SUM(n - 1) AS duplicates_removed FROM (SELECT COUNT(*) n FROM orders_raw GROUP BY order_id, status);

-- Q11 Raw rows with timestamps stamped in UTC
SELECT COUNT(*) AS raw_utc_rows
FROM orders_raw
WHERE source_system = 'legacy_pos';

-- Q12 Experiment: night orders/user (Free Delivery vs Control) & % lift
WITH user_night AS (
  SELECT e.customer_id, e.experiment_group,
         COUNT(o.order_id) AS night_orders
  FROM experiment_assignment e
  LEFT JOIN delivered_since_launch_night o ON e.customer_id = o.customer_id
  GROUP BY 1, 2
), rates AS (
 SELECT experiment_group, AVG(night_orders) AS rate FROM user_night GROUP BY 1
)
SELECT ROUND(t.rate,4) AS free_delivery, ROUND(c.rate,4) AS control,
 ROUND(100*(t.rate/c.rate-1),2) AS lift_pct FROM rates t CROSS JOIN rates c
WHERE t.experiment_group='free_delivery' AND c.experiment_group='control' ;
