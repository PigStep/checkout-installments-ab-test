"""Structural checks of the simulated world.

These tests use their own dev seed and design and never touch the sealed main
world. They verify mechanics (schema, assignment, funnel, potential outcomes)
against the hidden generator parameters, not against the analyst's experiment.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from generator.config import WorldParams
from generator.design import load_design
from generator.simulate import simulate_history, simulate_world

ROOT = Path(__file__).resolve().parent.parent
WORLD = WorldParams(seed=7)
DESIGN = replace(
    load_design(ROOT / "tests" / "fixtures" / "dev_design.json"),
    n_users=30_000,
)
T0 = pd.Timestamp(DESIGN.t0)
CUT = T0 + pd.Timedelta(days=DESIGN.enroll_days + DESIGN.tail_days)


@pytest.fixture(scope="module")
def world():
    return simulate_world(WORLD, DESIGN)


def realized_user_outcomes(world) -> pd.DataFrame:
    """Reconstruct user-level outcomes from the visible logs only."""
    ev = world.events
    asg = world.assignment
    opens = ev[ev.event_type == "checkout_open"].merge(
        asg[["user_id", "arm", "assigned_at"]], on="user_id", how="inner"
    )
    window = opens[(opens.ts >= opens.assigned_at) & (opens.ts < opens.assigned_at + pd.Timedelta(hours=DESIGN.primary_window_hours))]

    paid_rows = (
        ev[ev.event_type == "payment_success"]
        .sort_values("ts")
        .drop_duplicates("order_id")[["order_id", "ts"]]
        .rename(columns={"ts": "paid_at"})
    )
    cancel_rows = ev[ev.event_type == "order_cancel"].groupby("order_id").ts.min().rename("cancelled_at")

    paid = window.merge(paid_rows, on="order_id", how="left").merge(cancel_rows, on="order_id", how="left")
    deadline = paid.assigned_at + pd.Timedelta(hours=DESIGN.primary_window_hours)
    paid["paid_in_window"] = (
        paid.paid_at.notna()
        & (paid.paid_at >= paid.assigned_at)
        & (paid.paid_at < deadline)
    )
    paid = paid[paid.paid_in_window].copy()
    paid["cancel_delay_d"] = (paid.cancelled_at - paid.paid_at).dt.total_seconds() / 86400
    paid["cancelled_guardrail"] = (
        paid.cancel_delay_d.notna()
        & (paid.cancel_delay_d >= 0)
        & (paid.cancel_delay_d <= DESIGN.guardrail_window_days)
    )

    any_paid = paid.groupby("user_id").size() > 0
    eligible_paid = paid[paid.cart_value >= DESIGN.eligible_threshold_rub]
    elig = eligible_paid.groupby("user_id").size() > 0
    elig_cancel = eligible_paid[eligible_paid.cancelled_guardrail].groupby("user_id").size() > 0
    any_cancel = paid[paid.cancelled_guardrail].groupby("user_id").size() > 0

    res = asg[["user_id", "arm"]].copy()
    for col, series in [
        ("y_real", any_paid),
        ("p_real", elig),
        ("g_real", elig_cancel),
        ("h_real", any_cancel),
    ]:
        res[col] = res.user_id.map(series).fillna(False).astype(bool)
    return res


def test_events_schema(world):
    ev = world.events
    assert list(ev.columns) == [
        "event_id", "ts", "user_id", "session_id", "event_type",
        "order_id", "cart_value", "amount", "installments",
    ]
    assert set(ev.event_type.unique()) == {
        "checkout_open", "payment_attempt", "payment_success", "order_cancel",
    }
    assert ev.event_id.is_monotonic_increasing and ev.event_id.is_unique
    assert ev.ts.between(T0 - pd.Timedelta(days=DESIGN.history_days), CUT).all()
    assert ev.loc[ev.event_type == "checkout_open", "cart_value"].notna().all()
    success = ev[ev.event_type == "payment_success"]
    assert success[["amount", "installments"]].notna().all().all()
    assert ev.loc[ev.event_type != "payment_success", "installments"].isna().all()


def test_assignment_matches_first_checkout_open(world):
    ev = world.events
    opens = ev[ev.event_type == "checkout_open"]
    audience = world.users[world.users.platform.isin(DESIGN.audience_platforms)].user_id
    enroll = opens[
        opens.ts.between(T0, T0 + pd.Timedelta(days=DESIGN.enroll_days), inclusive="left")
        & opens.user_id.isin(audience)
    ]
    first = enroll.groupby("user_id").ts.min()
    asg = world.assignment.set_index("user_id")
    assert set(asg.index) == set(first.index)
    assert (asg.assigned_at == first).all()
    assert set(asg.arm.unique()) <= {"control", "treatment"}
    assert 0.2 < len(asg) / DESIGN.n_users < 0.4


def test_assignment_shares(world):
    a = world.assignment.merge(world.users, on="user_id")
    share = (a.arm == "treatment").mean()
    assert abs(share - DESIGN.treatment_share) < 0.03
    ios_prob, other_prob = WORLD.treat_probabilities(DESIGN.treatment_share)
    ios = a[a.platform == "ios"]
    assert abs((ios.arm == "treatment").mean() - ios_prob) < 0.05
    other = a[a.platform != "ios"]
    assert abs((other.arm == "treatment").mean() - other_prob) < 0.04


def test_bots_never_pay(world):
    bots = set(world.traffic_quality.loc[world.traffic_quality.is_suspected_bot, "user_id"])
    ev = world.events
    paid = ev[ev.event_type.isin(["payment_attempt", "payment_success", "order_cancel"])]
    assert not paid.user_id.isin(bots).any()
    opens = ev[ev.event_type == "checkout_open"]
    bot_opens = opens[opens.user_id.isin(bots)]
    assert len(bot_opens) > 0
    assert 0.025 < len(bot_opens) / len(opens) < 0.08


def test_funnel_ordering_and_payment_noise(world):
    ev = world.events
    first_open = ev[ev.event_type == "checkout_open"].groupby("order_id").ts.min()
    first_attempt = ev[ev.event_type == "payment_attempt"].groupby("order_id").ts.min()
    first_success = ev[ev.event_type == "payment_success"].groupby("order_id").ts.min()
    assert set(first_success.index) <= set(first_open.index)
    assert set(first_success.index) <= set(first_attempt.index)
    assert (first_attempt.loc[first_success.index] < first_success).all()

    cancels = ev[ev.event_type == "order_cancel"]
    delay = (cancels.ts.values - first_success.loc[cancels.order_id].values) / np.timedelta64(1, "D")
    assert delay.min() >= 0.29 and delay.max() <= 6.85

    n_success_rows = (ev.event_type == "payment_success").sum()
    n_success_orders = first_success.size
    dup_share = 1 - n_success_orders / n_success_rows
    assert abs(dup_share - WORLD.duplicate_success_share) < 0.005


def test_cart_and_treatment_mechanics(world):
    ev = world.events
    opens = ev[ev.event_type == "checkout_open"]
    expected_eligible = 1 - 0.5 * (
        1
        + math.erf(
            math.log(DESIGN.eligible_threshold_rub / WORLD.cart_median)
            / (WORLD.cart_sigma * math.sqrt(2))
        )
    )
    assert abs((opens.cart_value >= DESIGN.eligible_threshold_rub).mean() - expected_eligible) < 0.02
    assert abs(opens.cart_value.median() - WORLD.cart_median) / WORLD.cart_median < 0.05
    log_sd = np.log(opens.cart_value).std()
    assert abs(log_sd - WORLD.cart_sigma) < 0.03

    # Amount uplift only on eligible treatment orders placed after assignment.
    asg = world.assignment.set_index("user_id").arm
    succ = ev[ev.event_type == "payment_success"].drop_duplicates("order_id")
    succ["cart_open"] = succ.order_id.map(opens.set_index("order_id").cart_value)
    succ["open_ts"] = succ.order_id.map(opens.set_index("order_id").ts)
    succ["assigned_at"] = succ.user_id.map(world.assignment.set_index("user_id").assigned_at)
    succ["arm"] = succ.user_id.map(asg)
    eligible = succ.cart_open >= DESIGN.eligible_threshold_rub
    after = succ.open_ts >= succ.assigned_at
    in_exp = eligible & after & (succ.arm == "treatment")
    assert in_exp.sum() > 100
    assert np.allclose(succ.loc[in_exp, "amount"] / succ.loc[in_exp, "cart_open"],
                       1 + WORLD.rel_uplift_amount)
    eligible_c = succ[eligible & (succ.arm == "control")]
    assert np.allclose(eligible_c.amount / eligible_c.cart_open, 1.0)
    eligible_before = succ[eligible & ~after]
    assert np.allclose(eligible_before.amount / eligible_before.cart_open, 1.0)
    other_t = succ[~eligible & after & (succ.arm == "treatment")]
    assert np.allclose(other_t.amount / other_t.cart_open, 1.0)

    # Installments: fixed 4 payments, taken only by eligible treatment orders.
    assert set(succ.installments.unique()) <= {1.0, 4.0}
    treated_eligible = succ[in_exp]
    takeup = (treated_eligible.installments == 4).mean()
    assert abs(takeup - WORLD.installment_takeup_eligible_treated) < 0.035
    assert (eligible_c.installments == 1).all()
    assert (other_t.installments == 1).all()


def test_truth_is_consistent(world):
    gt = world.ground_truth
    assert list(gt.columns) == [
        "user_id", "arm", "platform", "first_open_at", "first_open_week",
        "first_open_eligible", "eligible_window", "eligible_any",
        "y_c", "y_t", "p_c", "p_t", "g_c", "g_t", "h_c", "h_t",
    ]
    assert set(gt.user_id) == set(world.assignment.user_id)
    # Monotone potential outcomes: treatment cannot hurt payment.
    assert (gt.y_t >= gt.y_c).all()
    assert (gt.p_t >= gt.p_c).all()
    assert (gt.p_c <= gt.y_c).all() and (gt.p_t <= gt.y_t).all()
    assert (gt.g_c <= gt.p_c).all() and (gt.g_t <= gt.p_t).all()
    # Every effect comes from eligible checkouts: outside the segment it is zero.
    assert gt.loc[~gt.eligible_window, "y_t"].equals(gt.loc[~gt.eligible_window, "y_c"])
    assert gt.loc[~gt.eligible_window, "p_t"].equals(gt.loc[~gt.eligible_window, "p_c"])
    # The hidden world follows its configured direction.
    if WORLD.rel_uplift_eligible > 0:
        assert world.ate["primary"]["ate"] > 0
        assert world.ate["primary"]["by_eligible_window"]["eligible"]["ate"] > 0
    if WORLD.cancel_uplift_eligible_treated > 0:
        assert world.ate["guardrail"]["eligible_window"]["diff"] > 0
    if WORLD.week1_multiplier > WORLD.week2_multiplier:
        assert world.ate["primary"]["by_week"]["1"]["ate"] > world.ate["primary"]["by_week"]["2"]["ate"]


def test_truth_matches_realized_outcomes_under_actual_arm(world):
    """Potential outcomes under the realized arm must match the event log."""
    realized = realized_user_outcomes(world)
    m = world.ground_truth.merge(realized, on=["user_id", "arm"], validate="one_to_one")
    control = m[m.arm == "control"]
    treated = m[m.arm == "treatment"]
    for col in ["y", "p", "g", "h"]:
        assert (control[f"{col}_real"].to_numpy() == control[f"{col}_c"].to_numpy()).all(), col
        assert (treated[f"{col}_real"].to_numpy() == treated[f"{col}_t"].to_numpy()).all(), col


def test_history_is_prefix_of_experiment(world):
    hist = simulate_history(
        WORLD,
        n_users=DESIGN.n_users,
        t0=DESIGN.t0,
        history_days=DESIGN.history_days,
    )
    exp_pre = world.events[world.events.ts < T0].reset_index(drop=True)
    pd.testing.assert_frame_equal(hist.events, exp_pre)
