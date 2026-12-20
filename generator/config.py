"""Parameters of the simulated world.

All probabilities and sizes are in one place so that ``generator/SPEC.md`` and
the code cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    seed: int = 20260112
    n_users: int = 200_000
    t0: str = "2026-01-12"  # Monday, experiment start, UTC midnight

    # Timeline, in days relative to t0.
    pre_days: int = 30  # history before the experiment (CUPED, new/old users)
    enroll_days: int = 14  # assignment window [0, 14)
    tail_days: int = 9  # events generated up to t0 + 23d (last payment + 7d)

    # Platform mix.
    ios_share: float = 0.30
    android_share: float = 0.45  # the rest is web

    # Bots: 1% of users, heavy session rate, 3% of all sessions, never pay.
    bot_user_share: float = 0.01
    bot_sessions_per_day: float = 0.475
    bot_checkout_reach: float = 0.60

    # Activity of normal users: sessions per day ~ Gamma(k, theta), heavy tail
    # (top 5% of users make ~40% of sessions).
    activity_shape: float = 0.25
    activity_scale: float = 0.62
    checkout_reach: float = 0.35  # P(session reaches checkout_open)

    # Hidden user-level propensity to complete a payment after an attempt.
    # Beta(2, 2): mean 0.5, spreads repeat purchase behaviour across users.
    propensity_alpha: float = 2.0
    propensity_beta: float = 2.0

    # Cart value, RUB.
    cart_median: float = 2700.0
    cart_sigma: float = 0.81  # lognormal sigma, calibrated on Olist order totals
    eligible_threshold: float = 3000.0

    # Funnel.
    attempt_prob: float = 0.80
    success_given_attempt_eligible: float = 0.50
    success_given_attempt_other: float = 0.3125
    late_pay_prob: float = 0.06  # payment 25-36h after open, no treatment effect

    # Treatment effect.
    rel_uplift_eligible: float = 0.12  # relative uplift of payment probability
    week1_multiplier: float = 1.4  # novelty in calendar week 1
    week2_multiplier: float = 0.9  # and from week 2 on
    rel_uplift_amount: float = 0.06  # +6% to the paid amount, eligible treated

    # Assignment. The global split is held at 50/50 by construction, but inside
    # iOS the hash threshold is shifted: 54/46. Overall SRM check passes, the
    # iOS segment check does not.
    global_treat_share: float = 0.50
    ios_treat_prob: float = 0.54

    # Installment plan take-up among eligible treated paid orders, calibrated on
    # the Olist share of orders paid in >1 installment. The product itself is
    # fixed at 4 payments, so the generator records 4 installments when chosen.
    installment_takeup_eligible_treated: float = 0.515

    # Guardrail: cancellation within 7 days of payment.
    cancel_prob: float = 0.05
    cancel_uplift_eligible_treated: float = 0.015  # 5.0% -> 6.5%

    # Logging noise.
    duplicate_success_share: float = 0.008

    @property
    def total_days(self) -> int:
        return self.pre_days + self.enroll_days + self.tail_days

    @property
    def other_treat_prob(self) -> float:
        """Treatment probability for non-iOS users that keeps the global split 50/50."""
        return (self.global_treat_share - self.ios_treat_prob * self.ios_share) / (
            1.0 - self.ios_share
        )


# Session time-of-day profile (24 hours, mean-normalised at use).
HOUR_WEIGHTS = (
    0.30, 0.20, 0.15, 0.12, 0.12, 0.18, 0.35, 0.60,
    0.80, 0.90, 0.95, 1.00, 1.05, 1.00, 0.95, 0.95,
    1.00, 1.05, 1.15, 1.30, 1.40, 1.35, 1.10, 0.70,
)

# Day-of-week profile, Monday = 0.
WEEKDAY_FACTORS = (1.00, 1.02, 1.02, 1.02, 1.06, 1.08, 1.05)
