"""Simulation core: users, sessions, checkout events, potential outcomes.

The world mechanics live in ``generator/config.py``; the experiment design
(timeline, audience, split, assignment rule, outcome windows) comes from
``generator/design.py``. ``simulate_history`` produces the pre-experiment slice
handed to the analyst; ``simulate_world`` launches the experiment according to
the analyst's design.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .config import HOUR_WEIGHTS, WEEKDAY_FACTORS, WorldParams
from .design import ExperimentDesign

NS_PER_DAY = 86_400_000_000_000


@dataclass
class World:
    events: pd.DataFrame
    users: pd.DataFrame
    assignment: pd.DataFrame
    traffic_quality: pd.DataFrame
    ground_truth: pd.DataFrame
    ate: dict


@dataclass
class History:
    events: pd.DataFrame
    users: pd.DataFrame
    traffic_quality: pd.DataFrame


def _to_ts(t0_ns: int, offsets_days: np.ndarray) -> pd.Series:
    ns = t0_ns + np.round(np.asarray(offsets_days, dtype=float) * NS_PER_DAY).astype(np.int64)
    return pd.Series(pd.to_datetime(ns))


def _simulate(
    params: WorldParams,
    *,
    n_users: int,
    t0: str,
    history_days: int,
    design: ExperimentDesign | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, dict | None]:
    rng = np.random.default_rng(params.seed)
    n = n_users

    # --- users ---------------------------------------------------------------
    platform = rng.choice(
        np.array(["ios", "android", "web"]),
        size=n,
        p=np.array(
            [
                params.ios_share,
                params.android_share,
                1 - params.ios_share - params.android_share,
            ]
        ),
    )
    is_bot = np.zeros(n, dtype=bool)
    n_bots = int(round(params.bot_user_share * n))
    if n_bots:
        is_bot[rng.choice(n, size=n_bots, replace=False)] = True

    # --- activity ------------------------------------------------------------
    lam = rng.gamma(params.activity_shape, params.activity_scale, size=n)
    lam[is_bot] = params.bot_sessions_per_day

    # Hidden per-user propensity to complete a payment after an attempt.
    prop_mean = params.propensity_alpha / (params.propensity_alpha + params.propensity_beta)
    propensity = rng.beta(params.propensity_alpha, params.propensity_beta, size=n)

    # --- sessions and checkout opens ----------------------------------------
    # Draw day by day so the pre-experiment history is an exact prefix of the
    # experiment log for the same population, seed and history length.
    n_days = history_days
    if design is not None:
        n_days += design.enroll_days + design.tail_days

    start = date.fromisoformat(t0) - timedelta(days=history_days)
    hour_w = np.asarray(HOUR_WEIGHTS, dtype=float)
    hour_p = hour_w / hour_w.sum()
    weekday_mean = float(np.mean(WEEKDAY_FACTORS))

    open_user_parts: list[np.ndarray] = []
    open_session_parts: list[np.ndarray] = []
    open_offset_parts: list[np.ndarray] = []
    session_cursor = 0

    for d in range(n_days):
        weekday = (start.weekday() + d) % 7
        day_factor = WEEKDAY_FACTORS[weekday] / weekday_mean
        counts = rng.poisson(lam * day_factor)
        n_sessions_d = int(counts.sum())
        if n_sessions_d == 0:
            continue
        sess_user_d = np.repeat(np.arange(n, dtype=np.int64), counts)
        hour = rng.choice(24, size=n_sessions_d, p=hour_p)
        minute = rng.random(n_sessions_d)
        offset = (d - history_days) + (hour + minute) / 24.0

        reach_p = np.where(
            is_bot[sess_user_d], params.bot_checkout_reach, params.checkout_reach
        )
        reach = rng.random(n_sessions_d) < reach_p
        n_reach = int(reach.sum())
        if n_reach:
            open_user_parts.append(sess_user_d[reach])
            pos = np.flatnonzero(reach)
            open_session_parts.append(session_cursor + pos + 1)
            open_offset_parts.append(
                offset[reach] + rng.uniform(0.0, 20.0 / 1440.0, size=n_reach)
            )
        session_cursor += n_sessions_d

    if open_user_parts:
        open_user = np.concatenate(open_user_parts)
        open_session = np.concatenate(open_session_parts)
        open_offset = np.concatenate(open_offset_parts)
    else:
        open_user = np.array([], dtype=np.int64)
        open_session = np.array([], dtype=np.int64)
        open_offset = np.array([], dtype=float)

    # Chronological order and one order per checkout_open.
    order = np.argsort(open_offset, kind="stable")
    open_user = open_user[order]
    open_session = open_session[order]
    open_offset = open_offset[order]
    m = len(open_offset)

    order_id = 10_000_000 + np.arange(m, dtype=np.int64)

    # Per-order random draws use independent streams: a different experiment
    # horizon must not shift the history prefix for the same seed.
    cart = np.exp(
        np.random.default_rng(params.seed + 101).normal(
            np.log(params.cart_median), params.cart_sigma, size=m
        )
    )
    baseline_high = cart >= params.baseline_cart_split
    eligible = (
        cart >= design.eligible_threshold_rub
        if design is not None
        else np.zeros(m, dtype=bool)
    )
    is_bot_open = is_bot[open_user]

    # --- assignment ----------------------------------------------------------
    if design is not None:
        assign_rng = np.random.default_rng(params.seed + 1)
        u_hash = assign_rng.random(n)
        ios_prob, other_prob = params.treat_probabilities(design.treatment_share)
        treat_prob = np.where(platform == "ios", ios_prob, other_prob)
        treat_candidate = u_hash < treat_prob

        audience = np.isin(platform, design.audience_platforms)
        in_enroll = (
            (open_offset >= 0.0)
            & (open_offset < design.enroll_days)
            & audience[open_user]
        )
        pos = np.flatnonzero(in_enroll)
        first_local = pd.Series(pos).groupby(open_user[pos], sort=False).first()
        assigned_users = first_local.index.to_numpy()
        first_pos = first_local.to_numpy()

        assigned = np.zeros(n, dtype=bool)
        assigned[assigned_users] = True
        first_open = np.full(n, np.inf)
        first_open[assigned_users] = open_offset[first_pos]
        arm_treat = np.zeros(n, dtype=bool)
        arm_treat[assigned_users] = treat_candidate[assigned_users]
    else:
        assigned_users = np.array([], dtype=np.int64)
        first_pos = np.array([], dtype=np.int64)
        assigned = np.zeros(n, dtype=bool)
        first_open = np.full(n, np.inf)
        arm_treat = np.zeros(n, dtype=bool)

    # --- treatment and funnel ------------------------------------------------
    assigned_open = assigned[open_user]
    first_o = first_open[open_user]
    treat_flag = assigned_open & arm_treat[open_user] & (open_offset >= first_o)
    eligible_assigned = assigned_open & (open_offset >= first_o) & eligible

    week_idx = np.floor(open_offset / 7.0).astype(int)
    novelty = np.where(week_idx <= 0, params.week1_multiplier, params.week2_multiplier)

    s_c = np.where(
        baseline_high,
        params.success_given_attempt_high_cart,
        params.success_given_attempt_low_cart,
    )
    propensity_scale = np.minimum(1.0, propensity[open_user] / prop_mean)
    s_c_user = np.minimum(1.0, s_c * propensity_scale)
    effect_t = np.where(
        eligible_assigned, 1.0 + params.rel_uplift_eligible * novelty, 1.0
    )
    s_t_user = np.minimum(1.0, s_c_user * effect_t)

    attempt = (
        np.random.default_rng(params.seed + 102).random(m) < params.attempt_prob
    ) & ~is_bot_open
    u_pay = np.random.default_rng(params.seed + 103).random(m)
    quick_c = attempt & (u_pay < s_c_user)
    quick_t = attempt & (u_pay < s_t_user)
    quick_real = np.where(treat_flag, quick_t, quick_c)

    # Late payments can happen under either arm and have no treatment effect.
    u_late = np.random.default_rng(params.seed + 104).random(m)
    late_draw = (u_late < params.late_pay_prob) & ~is_bot_open
    late_c = (~quick_c) & late_draw
    late_t = (~quick_t) & late_draw
    late_real = (~quick_real) & late_draw
    paid_real = quick_real | late_real

    amount_mult = np.where(treat_flag & eligible, 1.0 + params.rel_uplift_amount, 1.0)
    amount = cart * amount_mult

    quick_delay = np.random.default_rng(params.seed + 105).uniform(
        4.0 / 1440.0, 60.0 / 1440.0, size=m
    )
    late_delay = np.random.default_rng(params.seed + 106).uniform(
        25.0 / 24.0, 36.0 / 24.0, size=m
    )
    attempt_ts = open_offset + np.random.default_rng(params.seed + 107).uniform(
        1.0 / 1440.0, 3.0 / 1440.0, size=m
    )
    quick_ts = open_offset + quick_delay
    late_ts = open_offset + late_delay
    late_attempt_ts = late_ts - np.random.default_rng(params.seed + 108).uniform(
        1.0 / 1440.0, 3.0 / 1440.0, size=m
    )
    pay_ts_real = np.where(quick_real, quick_ts, late_ts)

    u_cancel = np.random.default_rng(params.seed + 109).random(m)
    cancel_delay_d = np.random.default_rng(params.seed + 110).uniform(
        0.3, 6.8, size=m
    )
    p_cancel_real = params.cancel_prob + params.cancel_uplift_eligible_treated * (
        eligible & treat_flag
    )
    cancel = paid_real & (u_cancel < p_cancel_real)
    cancel_ts = pay_ts_real + cancel_delay_d

    inst_draw = np.random.default_rng(params.seed + 111).random(m)
    installments_ev = np.where(
        eligible
        & treat_flag
        & paid_real
        & (inst_draw < params.installment_takeup_eligible_treated),
        4.0,
        1.0,
    )

    # --- potential outcomes (ground truth) -----------------------------------
    ground_truth: pd.DataFrame | None = None
    ate: dict | None = None
    if design is not None:
        primary_days = design.primary_window_hours / 24.0
        guardrail_days = design.guardrail_window_days
        deadline = first_o + primary_days
        in_window = (
            assigned_open
            & (open_offset >= first_o)
            & (open_offset < first_o + primary_days)
        )

        pay_ts_c = np.where(quick_c, quick_ts, late_ts)
        pay_ts_t = np.where(quick_t, quick_ts, late_ts)
        paid_c_order = (
            in_window
            & ~is_bot_open
            & (quick_c | late_c)
            & (pay_ts_c < deadline)
        )
        paid_t_order = (
            in_window
            & ~is_bot_open
            & (quick_t | late_t)
            & (pay_ts_t < deadline)
        )
        p_c_order = paid_c_order & eligible
        p_t_order = paid_t_order & eligible

        cancel_within = cancel_delay_d <= guardrail_days
        cancel_c_order = (u_cancel < params.cancel_prob) & cancel_within
        cancel_t_threshold = params.cancel_prob + (
            params.cancel_uplift_eligible_treated * eligible
        )
        cancel_t_order = (u_cancel < cancel_t_threshold) & cancel_within
        g_c_order = p_c_order & cancel_c_order
        g_t_order = p_t_order & cancel_t_order
        h_c_order = paid_c_order & cancel_c_order
        h_t_order = paid_t_order & cancel_t_order

        def _mark(mask_order: np.ndarray) -> np.ndarray:
            marked = np.zeros(n, dtype=bool)
            if mask_order.any():
                marked[open_user[mask_order]] = True
            return marked

        y_c = _mark(paid_c_order)
        y_t = _mark(paid_t_order)
        p_c = _mark(p_c_order)
        p_t = _mark(p_t_order)
        g_c = _mark(g_c_order)
        g_t = _mark(g_t_order)
        h_c = _mark(h_c_order)
        h_t = _mark(h_t_order)
        eligible_window = _mark(in_window & eligible)
        eligible_any = _mark(
            assigned_open
            & (open_offset >= 0.0)
            & (open_offset < design.enroll_days)
            & eligible
        )

        au = assigned_users
        week = np.floor(first_open[au] / 7.0).astype(int) + 1
        ew = eligible_window[au]

        def _diff(mask: np.ndarray) -> float:
            if not mask.any():
                return float("nan")
            return float(np.mean(y_t[au][mask].astype(int) - y_c[au][mask].astype(int)))

        def _rate(mask: np.ndarray) -> float:
            if not mask.any():
                return float("nan")
            return float(np.mean(y_c[au][mask]))

        def _guard(
            den_c: np.ndarray,
            den_t: np.ndarray,
            num_c: np.ndarray,
            num_t: np.ndarray,
        ) -> dict:
            dc, dt = den_c[au], den_t[au]
            nc = (num_c[au] & dc).astype(int).sum()
            nt = (num_t[au] & dt).astype(int).sum()
            den_c_n, den_t_n = int(dc.sum()), int(dt.sum())
            rc = float(nc / den_c_n) if den_c_n else float("nan")
            rt = float(nt / den_t_n) if den_t_n else float("nan")
            return {
                "rate_c": rc,
                "rate_t": rt,
                "diff": rt - rc,
                "numerator_c": int(nc),
                "numerator_t": int(nt),
                "denominator_c": den_c_n,
                "denominator_t": den_t_n,
            }

        weeks = sorted(set(int(w) for w in week))
        ate = {
            "n_assigned": int(len(au)),
            "n_arm": {
                "control": int((~arm_treat[au]).sum()),
                "treatment": int(arm_treat[au].sum()),
            },
            "primary": {
                "ate": float(np.mean(y_t[au].astype(int) - y_c[au].astype(int)))
                if len(au)
                else float("nan"),
                "rate_c": float(np.mean(y_c[au])) if len(au) else float("nan"),
                "rate_t": float(np.mean(y_t[au])) if len(au) else float("nan"),
                "by_eligible_window": {
                    "eligible": {"n": int(ew.sum()), "ate": _diff(ew), "rate_c": _rate(ew)},
                    "not_eligible": {
                        "n": int((~ew).sum()),
                        "ate": _diff(~ew),
                        "rate_c": _rate(~ew),
                    },
                },
                "by_week": {
                    str(w): {"n": int((week == w).sum()), "ate": _diff(week == w)}
                    for w in weeks
                },
            },
            "guardrail": {
                "all": _guard(y_c, y_t, h_c, h_t),
                "eligible_window": _guard(p_c, p_t, g_c, g_t),
            },
        }

        ground_truth = pd.DataFrame(
            {
                "user_id": (au + 1).astype(np.int32),
                "arm": np.where(arm_treat[au], "treatment", "control"),
                "platform": platform[au],
                "first_open_at": _to_ts(
                    np.datetime64(t0, "D").astype("datetime64[ns]").astype(np.int64),
                    first_open[au],
                ),
                "first_open_week": week.astype(np.int16),
                "first_open_eligible": eligible[first_pos],
                "eligible_window": eligible_window[au],
                "eligible_any": eligible_any[au],
                "y_c": y_c[au].astype(np.int8),
                "y_t": y_t[au].astype(np.int8),
                "p_c": p_c[au].astype(np.int8),
                "p_t": p_t[au].astype(np.int8),
                "g_c": g_c[au].astype(np.int8),
                "g_t": g_t[au].astype(np.int8),
                "h_c": h_c[au].astype(np.int8),
                "h_t": h_t[au].astype(np.int8),
            }
        ).sort_values("user_id", kind="stable").reset_index(drop=True)

    # --- logs ----------------------------------------------------------------
    t0_ns = np.datetime64(t0, "D").astype("datetime64[ns]").astype(np.int64)

    opens = pd.DataFrame(
        {
            "ts": _to_ts(t0_ns, open_offset),
            "user_id": (open_user + 1).astype(np.int32),
            "session_id": open_session,
            "event_type": "checkout_open",
            "order_id": order_id,
            "cart_value": cart,
            "amount": np.nan,
            "installments": np.nan,
            "_type_order": 0,
        }
    )

    attempts = pd.DataFrame(
        {
            "ts": _to_ts(
                t0_ns,
                np.concatenate([attempt_ts[attempt], late_attempt_ts[late_real]]),
            ),
            "user_id": np.concatenate(
                [open_user[attempt], open_user[late_real]]
            ).astype(np.int32)
            + 1,
            "session_id": np.concatenate(
                [open_session[attempt], open_session[late_real]]
            ),
            "event_type": "payment_attempt",
            "order_id": np.concatenate([order_id[attempt], order_id[late_real]]),
            "cart_value": np.nan,
            "amount": np.nan,
            "installments": np.nan,
            "_type_order": 1,
        }
    )

    successes = pd.DataFrame(
        {
            "ts": _to_ts(t0_ns, pay_ts_real[paid_real]),
            "user_id": open_user[paid_real].astype(np.int32) + 1,
            "session_id": open_session[paid_real],
            "event_type": "payment_success",
            "order_id": order_id[paid_real],
            "cart_value": np.nan,
            "amount": amount[paid_real],
            "installments": installments_ev[paid_real],
            "_type_order": 2,
        }
    )

    if len(successes):
        dup_mask = (
            np.random.default_rng(params.seed + 112).random(len(successes))
            < params.duplicate_success_share
        )
        if dup_mask.any():
            successes = pd.concat(
                [successes, successes.loc[dup_mask]], ignore_index=True
            )

    cancel_rows = pd.DataFrame(
        {
            "ts": _to_ts(t0_ns, cancel_ts[cancel]),
            "user_id": open_user[cancel].astype(np.int32) + 1,
            "session_id": open_session[cancel],
            "event_type": "order_cancel",
            "order_id": order_id[cancel],
            "cart_value": np.nan,
            "amount": np.nan,
            "installments": np.nan,
            "_type_order": 3,
        }
    )

    events = pd.concat([opens, attempts, successes, cancel_rows], ignore_index=True)
    events = events.sort_values(["ts", "_type_order"], kind="stable").reset_index(drop=True)

    # Snapshot cut: history ends at t0; experiment ends after follow-up window.
    if design is None:
        cut_ns = t0_ns
    else:
        cut_ns = t0_ns + (design.enroll_days + design.tail_days) * NS_PER_DAY
    events = events[events["ts"].astype("int64").to_numpy() < cut_ns].reset_index(drop=True)
    events.insert(0, "event_id", np.arange(1, len(events) + 1, dtype=np.int64))
    events = events.drop(columns="_type_order")

    users = pd.DataFrame(
        {"user_id": np.arange(1, n + 1, dtype=np.int32), "platform": platform}
    )
    traffic_quality = pd.DataFrame(
        {
            "user_id": np.arange(1, n + 1, dtype=np.int32),
            "is_suspected_bot": is_bot,
        }
    )
    if design is not None:
        assignment = pd.DataFrame(
            {
                "user_id": (assigned_users + 1).astype(np.int32),
                "arm": np.where(arm_treat[assigned_users], "treatment", "control"),
                "assigned_at": _to_ts(t0_ns, open_offset[first_pos]),
            }
        ).sort_values("user_id", kind="stable").reset_index(drop=True)
    else:
        assignment = pd.DataFrame(columns=["user_id", "arm", "assigned_at"])

    return events, users, assignment, traffic_quality, ground_truth, ate


def simulate_world(params: WorldParams, design: ExperimentDesign) -> World:
    events, users, assignment, traffic_quality, ground_truth, ate = _simulate(
        params,
        n_users=design.n_users,
        t0=design.t0,
        history_days=design.history_days,
        design=design,
    )
    assert ground_truth is not None and ate is not None
    return World(
        events=events,
        users=users,
        assignment=assignment,
        traffic_quality=traffic_quality,
        ground_truth=ground_truth,
        ate=ate,
    )


def simulate_history(
    params: WorldParams,
    *,
    n_users: int,
    t0: str,
    history_days: int,
) -> History:
    events, users, _, traffic_quality, _, _ = _simulate(
        params,
        n_users=n_users,
        t0=t0,
        history_days=history_days,
        design=None,
    )
    return History(events=events, users=users, traffic_quality=traffic_quality)
