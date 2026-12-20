"""Simulation core: users, sessions, checkout events, potential outcomes.

Design notes live in ``generator/SPEC.md`` and ``docs/design.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .config import HOUR_WEIGHTS, WEEKDAY_FACTORS, Params

NS_PER_DAY = 86_400_000_000_000


@dataclass
class World:
    events: pd.DataFrame
    users: pd.DataFrame
    assignment: pd.DataFrame
    traffic_quality: pd.DataFrame
    ground_truth: pd.DataFrame
    ate: dict


def _to_ts(t0_ns: int, offsets_days: np.ndarray) -> pd.Series:
    ns = t0_ns + np.round(np.asarray(offsets_days, dtype=float) * NS_PER_DAY).astype(np.int64)
    return pd.Series(pd.to_datetime(ns))


def simulate_world(params: Params = Params()) -> World:
    rng = np.random.default_rng(params.seed)
    n = params.n_users

    # --- users ---------------------------------------------------------------
    platform = rng.choice(
        np.array(["ios", "android", "web"]),
        size=n,
        p=np.array([params.ios_share, params.android_share, 1 - params.ios_share - params.android_share]),
    )
    is_bot = np.zeros(n, dtype=bool)
    n_bots = int(round(params.bot_user_share * n))
    if n_bots:
        is_bot[rng.choice(n, size=n_bots, replace=False)] = True

    # --- activity and sessions ----------------------------------------------
    lam = rng.gamma(params.activity_shape, params.activity_scale, size=n)
    lam[is_bot] = params.bot_sessions_per_day

    # Hidden per-user propensity to complete a payment after an attempt.
    prop_mean = params.propensity_alpha / (params.propensity_alpha + params.propensity_beta)
    propensity = rng.beta(params.propensity_alpha, params.propensity_beta, size=n)

    sessions_per_user = rng.poisson(lam * params.total_days)
    n_sessions = int(sessions_per_user.sum())
    sess_user = np.repeat(np.arange(n, dtype=np.int64), sessions_per_user)
    session_id = np.arange(1, n_sessions + 1, dtype=np.int64)

    # Day index 0 is t0 - pre_days; day weights follow the calendar weekday.
    n_days = params.total_days
    start = date.fromisoformat(params.t0) - timedelta(days=params.pre_days)
    weekday_of_day = np.array([(start.weekday() + d) % 7 for d in range(n_days)])
    day_w = np.asarray(WEEKDAY_FACTORS, dtype=float)[weekday_of_day]
    day_p = day_w / day_w.sum()

    hour_w = np.asarray(HOUR_WEIGHTS, dtype=float)
    hour_p = hour_w / hour_w.sum()

    day = rng.choice(n_days, size=n_sessions, p=day_p)
    hour = rng.choice(24, size=n_sessions, p=hour_p)
    minute = rng.random(n_sessions)
    offset = (day - params.pre_days) + (hour + minute) / 24.0

    reach_p = np.where(is_bot[sess_user], params.bot_checkout_reach, params.checkout_reach)
    reach = rng.random(n_sessions) < reach_p

    open_user = sess_user[reach]
    open_session = session_id[reach]
    open_offset = offset[reach] + rng.uniform(0.0, 20.0 / 1440.0, size=int(reach.sum()))

    # Chronological order and one order per checkout_open.
    order = np.argsort(open_offset, kind="stable")
    open_user = open_user[order]
    open_session = open_session[order]
    open_offset = open_offset[order]
    m = len(open_offset)

    order_id = 10_000_000 + np.arange(m, dtype=np.int64)
    cart = np.exp(rng.normal(np.log(params.cart_median), params.cart_sigma, size=m))
    eligible = cart >= params.eligible_threshold
    is_bot_open = is_bot[open_user]

    # --- assignment ----------------------------------------------------------
    assign_rng = np.random.default_rng(params.seed + 1)
    u_hash = assign_rng.random(n)
    treat_prob = np.where(platform == "ios", params.ios_treat_prob, params.other_treat_prob)
    treat_candidate = u_hash < treat_prob

    in_enroll = (open_offset >= 0.0) & (open_offset < params.enroll_days)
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

    # --- treatment and funnel ------------------------------------------------
    assigned_open = assigned[open_user]
    first_o = first_open[open_user]
    treat_flag = assigned_open & arm_treat[open_user] & (open_offset >= first_o)
    in_window = assigned_open & (open_offset >= first_o) & (open_offset < first_o + 1.0)

    week_idx = np.floor(open_offset / 7.0).astype(int)
    novelty = np.where(week_idx <= 0, params.week1_multiplier, params.week2_multiplier)

    s_c = np.where(
        eligible,
        params.success_given_attempt_eligible,
        params.success_given_attempt_other,
    )
    # Scale the success probability by the user's hidden propensity. The
    # multiplier is mean-one (Beta mean 0.5), so the marginal base rates stay
    # 40% / 25% while users become persistent payers or non-payers.
    propensity_scale = np.minimum(1.0, propensity[open_user] / prop_mean)
    s_c_user = np.minimum(1.0, s_c * propensity_scale)

    # Potential outcome under treatment does not depend on the realized arm:
    # every eligible checkout of an assigned user gets the uplift.
    eligible_assigned = assigned_open & (open_offset >= first_o) & eligible
    effect_t = np.where(
        eligible_assigned, 1.0 + params.rel_uplift_eligible * novelty, 1.0
    )
    s_t_user = np.minimum(1.0, s_c_user * effect_t)

    attempt = (rng.random(m) < params.attempt_prob) & ~is_bot_open
    u_pay = rng.random(m)
    quick_c = attempt & (u_pay < s_c_user)
    quick_t = attempt & (u_pay < s_t_user)
    quick_real = np.where(treat_flag, quick_t, quick_c)

    late = (~quick_real) & (rng.random(m) < params.late_pay_prob) & ~is_bot_open
    paid_real = quick_real | late

    amount_mult = np.where(treat_flag & eligible, 1.0 + params.rel_uplift_amount, 1.0)
    amount = cart * amount_mult

    quick_delay = rng.uniform(4.0 / 1440.0, 60.0 / 1440.0, size=m)
    late_delay = rng.uniform(25.0 / 24.0, 36.0 / 24.0, size=m)
    attempt_ts = open_offset + rng.uniform(1.0 / 1440.0, 3.0 / 1440.0, size=m)
    quick_ts = open_offset + quick_delay
    late_ts = open_offset + late_delay
    late_attempt_ts = late_ts - rng.uniform(1.0 / 1440.0, 3.0 / 1440.0, size=m)
    pay_ts_real = np.where(quick_real, quick_ts, late_ts)

    u_cancel = rng.random(m)
    p_cancel_real = params.cancel_prob + params.cancel_uplift_eligible_treated * (
        eligible & treat_flag
    )
    cancel = paid_real & (u_cancel < p_cancel_real)
    cancel_ts = pay_ts_real + rng.uniform(0.3, 6.8, size=m)

    inst_draw = rng.random(m)
    installments_ev = np.where(
        eligible
        & treat_flag
        & paid_real
        & (inst_draw < params.installment_takeup_eligible_treated),
        4.0,
        1.0,
    )

    # --- potential outcomes (ground truth) -----------------------------------
    # Primary window: a payment for a checkout opened in [first_open, first_open + 24h)
    # must itself happen before first_open + 24h.
    before_deadline = quick_ts < first_o + 1.0
    quick_c_window = in_window & quick_c & before_deadline
    quick_t_window = in_window & quick_t & before_deadline
    eligible_quick_c = quick_c_window & eligible
    eligible_quick_t = quick_t_window & eligible

    cancel_base = u_cancel < params.cancel_prob
    cancel_eligible = u_cancel < params.cancel_prob + params.cancel_uplift_eligible_treated
    cancel_any_c = quick_c_window & cancel_base
    cancel_any_t = quick_t_window & np.where(eligible, cancel_eligible, cancel_base)

    y_c = np.zeros(n, dtype=bool)
    y_t = np.zeros(n, dtype=bool)
    p_c = np.zeros(n, dtype=bool)
    p_t = np.zeros(n, dtype=bool)
    g_c = np.zeros(n, dtype=bool)
    g_t = np.zeros(n, dtype=bool)
    h_c = np.zeros(n, dtype=bool)
    h_t = np.zeros(n, dtype=bool)
    eligible_window = np.zeros(n, dtype=bool)
    eligible_any = np.zeros(n, dtype=bool)

    y_c[open_user[quick_c_window]] = True
    y_t[open_user[quick_t_window]] = True
    p_c[open_user[eligible_quick_c]] = True
    p_t[open_user[eligible_quick_t]] = True
    g_c[open_user[eligible_quick_c & cancel_base]] = True
    g_t[open_user[eligible_quick_t & cancel_eligible]] = True
    h_c[open_user[cancel_any_c]] = True
    h_t[open_user[cancel_any_t]] = True
    eligible_window[open_user[in_window & eligible]] = True
    eligible_any[open_user[assigned_open & (open_offset >= 0) & (open_offset < params.enroll_days) & eligible]] = True

    au = assigned_users
    week = np.where(first_open[au] < 7.0, 1, 2)
    ew = eligible_window[au]

    def _diff(mask: np.ndarray) -> float:
        return float(np.mean(y_t[au][mask].astype(int) - y_c[au][mask].astype(int)))

    def _rate(mask: np.ndarray) -> float:
        return float(np.mean(y_c[au][mask]))

    def _guard(den_c: np.ndarray, den_t: np.ndarray, num_c: np.ndarray, num_t: np.ndarray) -> dict:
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

    ate = {
        "n_assigned": int(len(au)),
        "n_arm": {
            "control": int((~arm_treat[au]).sum()),
            "treatment": int(arm_treat[au].sum()),
        },
        "primary": {
            "ate": float(np.mean(y_t[au].astype(int) - y_c[au].astype(int))),
            "rate_c": float(np.mean(y_c[au])),
            "rate_t": float(np.mean(y_t[au])),
            "by_eligible_window": {
                "eligible": {"n": int(ew.sum()), "ate": _diff(ew), "rate_c": _rate(ew)},
                "not_eligible": {"n": int((~ew).sum()), "ate": _diff(~ew), "rate_c": _rate(~ew)},
            },
            "by_week": {
                "1": {"n": int((week == 1).sum()), "ate": _diff(week == 1)},
                "2": {"n": int((week == 2).sum()), "ate": _diff(week == 2)},
            },
        },
        "guardrail": {
            "all": _guard(y_c, y_t, h_c, h_t),
            "eligible_window": _guard(p_c, p_t, g_c, g_t),
        },
    }

    # --- logs ----------------------------------------------------------------
    t0_ns = np.datetime64(params.t0, "D").astype("datetime64[ns]").astype(np.int64)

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
            "ts": _to_ts(t0_ns, np.concatenate([attempt_ts[attempt], late_attempt_ts[late]])),
            "user_id": np.concatenate([open_user[attempt], open_user[late]]).astype(np.int32) + 1,
            "session_id": np.concatenate([open_session[attempt], open_session[late]]),
            "event_type": "payment_attempt",
            "order_id": np.concatenate([order_id[attempt], order_id[late]]),
            "cart_value": np.nan,
            "amount": np.nan,
            "installments": np.nan,
            "_type_order": 1,
        }
    )

    success_ts_mask = paid_real
    successes = pd.DataFrame(
        {
            "ts": _to_ts(t0_ns, pay_ts_real[success_ts_mask]),
            "user_id": open_user[success_ts_mask].astype(np.int32) + 1,
            "session_id": open_session[success_ts_mask],
            "event_type": "payment_success",
            "order_id": order_id[success_ts_mask],
            "cart_value": np.nan,
            "amount": amount[success_ts_mask],
            "installments": installments_ev[success_ts_mask],
            "_type_order": 2,
        }
    )

    if len(successes):
        k = int(round(params.duplicate_success_share * len(successes)))
        dup_idx = rng.choice(len(successes), size=k, replace=False)
        successes = pd.concat([successes, successes.iloc[dup_idx]], ignore_index=True)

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

    # Snapshot cut: no events after t0 + enroll + tail (real data is right-censored).
    cut_ns = t0_ns + (params.enroll_days + params.tail_days) * NS_PER_DAY
    events = events[events["ts"].astype("int64").to_numpy() < cut_ns].reset_index(drop=True)
    events.insert(0, "event_id", np.arange(1, len(events) + 1, dtype=np.int64))
    events = events.drop(columns="_type_order")

    users = pd.DataFrame({"user_id": np.arange(1, n + 1, dtype=np.int32), "platform": platform})

    assignment = pd.DataFrame(
        {
            "user_id": (au + 1).astype(np.int32),
            "arm": np.where(arm_treat[au], "treatment", "control"),
            "assigned_at": _to_ts(t0_ns, open_offset[first_pos]),
        }
    ).sort_values("user_id", kind="stable").reset_index(drop=True)

    traffic_quality = pd.DataFrame(
        {
            "user_id": np.arange(1, n + 1, dtype=np.int32),
            "is_suspected_bot": is_bot,
        }
    )

    ground_truth = pd.DataFrame(
        {
            "user_id": (au + 1).astype(np.int32),
            "arm": np.where(arm_treat[au], "treatment", "control"),
            "platform": platform[au],
            "first_open_at": _to_ts(t0_ns, first_open[au]),
            "first_open_week": week.astype(np.int8),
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

    return World(
        events=events,
        users=users,
        assignment=assignment,
        traffic_quality=traffic_quality,
        ground_truth=ground_truth,
        ate=ate,
    )
