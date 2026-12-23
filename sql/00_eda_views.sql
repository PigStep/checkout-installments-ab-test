-- Base views for the exploratory notebook.
--
-- The notebook sets four DuckDB variables before loading this file:
--   data_dir            — directory with raw parquet files
--   t0                  — experiment start (TIMESTAMP)
--   enroll_end          — end of the enrollment window (TIMESTAMP)
--   eligible_threshold  — installment threshold in RUB (DOUBLE)
--
-- Keeping the paths and calendar in variables makes the same views usable
-- from the repo root, from analysis/, and from a test run with another data dir.

CREATE OR REPLACE VIEW raw_events AS
SELECT * FROM read_parquet(getvariable('data_dir') || '/events.parquet');

CREATE OR REPLACE VIEW raw_users AS
SELECT * FROM read_parquet(getvariable('data_dir') || '/users.parquet');

CREATE OR REPLACE VIEW raw_assignment AS
SELECT * FROM read_parquet(getvariable('data_dir') || '/assignment.parquet');

CREATE OR REPLACE VIEW raw_traffic_quality AS
SELECT * FROM read_parquet(getvariable('data_dir') || '/traffic_quality.parquet');

-- Users with platform, bot flag and arm in one place.
-- Users who never opened a checkout in the enrollment window have arm = NULL.
CREATE OR REPLACE VIEW users_enriched AS
SELECT
    u.user_id,
    u.platform,
    coalesce(t.is_suspected_bot, false) AS is_suspected_bot,
    a.arm,
    a.assigned_at
FROM raw_users AS u
LEFT JOIN raw_traffic_quality AS t USING (user_id)
LEFT JOIN raw_assignment AS a USING (user_id);

-- One row per order (= one row per checkout_open).
-- payment_success is deduplicated by order_id: the log contains ~0.8% duplicate
-- success rows, and they must not inflate the paid count.
-- period is pre / enroll / tail relative to t0 and enroll_end.
CREATE OR REPLACE VIEW orders AS
WITH opens AS (
    SELECT
        order_id,
        user_id,
        session_id,
        ts AS open_ts,
        cart_value,
        cart_value >= getvariable('eligible_threshold') AS is_eligible,
        CASE
            WHEN ts < getvariable('t0') THEN 'pre'
            WHEN ts < getvariable('enroll_end') THEN 'enroll'
            ELSE 'tail'
        END AS period
    FROM raw_events
    WHERE event_type = 'checkout_open'
),
attempts AS (
    SELECT
        order_id,
        count(*) AS n_attempts,
        min(ts) AS first_attempt_ts
    FROM raw_events
    WHERE event_type = 'payment_attempt'
    GROUP BY order_id
),
successes AS (
    SELECT
        order_id,
        min(ts) AS first_success_ts,
        max(amount) AS amount,
        max(installments) AS installments,
        count(*) AS n_success_rows
    FROM raw_events
    WHERE event_type = 'payment_success'
    GROUP BY order_id
),
cancels AS (
    SELECT
        order_id,
        min(ts) AS first_cancel_ts,
        count(*) AS n_cancel_rows
    FROM raw_events
    WHERE event_type = 'order_cancel'
    GROUP BY order_id
)
SELECT
    o.order_id,
    o.user_id,
    o.session_id,
    o.open_ts,
    o.cart_value,
    o.is_eligible,
    o.period,
    coalesce(a.n_attempts, 0) AS n_attempts,
    a.first_attempt_ts,
    s.first_success_ts,
    s.amount,
    s.installments,
    coalesce(s.n_success_rows, 0) AS n_success_rows,
    c.first_cancel_ts,
    coalesce(c.n_cancel_rows, 0) AS n_cancel_rows,
    s.first_success_ts IS NOT NULL AS is_paid,
    c.first_cancel_ts IS NOT NULL AS is_cancelled
FROM opens AS o
LEFT JOIN attempts AS a USING (order_id)
LEFT JOIN successes AS s USING (order_id)
LEFT JOIN cancels AS c USING (order_id);
