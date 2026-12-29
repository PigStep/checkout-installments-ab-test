-- Unit economics of the installment threshold on the historical slice.
--
-- Variables expected from the notebook:
--   data_dir, t0, enroll_end, eligible_threshold  — see 00_eda_views.sql
--   margin_rate             — contribution margin share of paid GMV (e.g. 0.10)
--   fee_rate                — installment commission share of installment GMV (e.g. 0.02)
--   cannibalization_rate    — share of baseline paid orders switching to installments (e.g. 0.20)
--
-- Candidate thresholds are defined in candidate_thresholds below.

CREATE OR REPLACE TEMP VIEW candidate_thresholds AS
SELECT * FROM (VALUES (1000), (2000), (2500), (3000), (3500), (4000), (5000), (6000), (8000), (10000))
    AS t(threshold);

CREATE OR REPLACE TEMP VIEW economics_params AS
SELECT
    getvariable('margin_rate')::DOUBLE AS margin_rate,
    getvariable('fee_rate')::DOUBLE AS fee_rate,
    getvariable('cannibalization_rate')::DOUBLE AS cannibalization_rate;

CREATE OR REPLACE TEMP VIEW totals AS
SELECT
    count(*) AS opens_total,
    count(DISTINCT user_id) AS users_total,
    count(*) FILTER (WHERE is_paid) AS paid_orders_total,
    count(DISTINCT user_id) FILTER (WHERE is_paid) AS paid_users_total,
    coalesce(sum(amount) FILTER (WHERE is_paid), 0) AS paid_gmv_total
FROM orders;

CREATE OR REPLACE TEMP VIEW threshold_economics AS
WITH eligible AS (
    SELECT
        t.threshold,
        count(*) AS eligible_opens,
        count(DISTINCT o.user_id) AS eligible_users,
        count(*) FILTER (WHERE o.is_paid) AS paid_orders,
        count(DISTINCT o.user_id) FILTER (WHERE o.is_paid) AS paid_users,
        coalesce(sum(o.amount) FILTER (WHERE o.is_paid), 0) AS paid_gmv,
        avg(o.amount) FILTER (WHERE o.is_paid) AS avg_paid_amount
    FROM candidate_thresholds AS t
    JOIN orders AS o ON o.cart_value >= t.threshold
    GROUP BY t.threshold
),
joined AS (
    SELECT
        e.*,
        t.opens_total,
        t.users_total,
        t.paid_orders_total,
        t.paid_users_total,
        t.paid_gmv_total,
        p.margin_rate,
        p.fee_rate,
        p.cannibalization_rate,
        p.cannibalization_rate * p.fee_rate / nullif(p.margin_rate - p.fee_rate, 0) AS required_relative_lift
    FROM eligible AS e
    CROSS JOIN totals AS t
    CROSS JOIN economics_params AS p
)
SELECT
    threshold,
    eligible_opens,
    eligible_users,
    paid_orders,
    paid_users,
    paid_gmv,
    avg_paid_amount,
    margin_rate,
    fee_rate,
    cannibalization_rate,
    eligible_opens::DOUBLE / opens_total AS opens_share,
    eligible_users::DOUBLE / users_total AS users_share,
    paid_orders::DOUBLE / paid_orders_total AS paid_orders_share,
    paid_gmv / nullif(paid_gmv_total, 0) AS paid_gmv_share,
    paid_orders::DOUBLE / eligible_opens AS paid_rate_eligible,
    paid_orders_total::DOUBLE / opens_total AS paid_rate_all,
    paid_users::DOUBLE / eligible_users AS paid_users_rate_eligible,
    required_relative_lift,
    required_relative_lift * (paid_orders::DOUBLE / eligible_opens) * 100.0 AS required_pp_eligible,
    required_relative_lift * (paid_orders::DOUBLE / paid_orders_total) AS required_relative_lift_total_paid,
    required_relative_lift * (paid_orders::DOUBLE / opens_total) * 100.0 AS required_pp_total_opens,
    paid_orders::DOUBLE / 30.0 AS paid_orders_per_day,
    paid_gmv / 30.0 AS paid_gmv_per_day,
    required_relative_lift * paid_orders::DOUBLE / 30.0 AS required_extra_paid_per_day,
    required_relative_lift * paid_gmv / 30.0 AS required_extra_gmv_per_day,
    paid_gmv / 30.0 * margin_rate AS baseline_margin_per_day,
    cannibalization_rate * paid_gmv / 30.0 * fee_rate AS cannibalized_fee_per_day,
    required_relative_lift * paid_gmv / 30.0 * (margin_rate - fee_rate) AS net_margin_from_extra_per_day
FROM joined
ORDER BY threshold;
