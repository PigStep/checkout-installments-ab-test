"""Hidden mechanics of the simulated world.

These parameters describe how the black-box platform behaves. They are not
experiment design: sample size, timeline, split, assignment rule and outcome
windows come from the analyst's ``experiment.json`` (see ``generator/design.py``).

True behavioural parameters stay inside the generator until the ``unseal``
commit; public docs and manifests do not expose them.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WorldParams:
    seed: int = 20260112

    # Platform mix.
    ios_share: float = 0.30
    android_share: float = 0.45  # the rest is web

    # Bots: 1% of users, heavy session rate, 3% of all sessions, never pay.
    bot_user_share: float = 0.01
    bot_sessions_per_day: float = 0.475
    bot_checkout_reach: float = 0.60

    # Activity of normal users: sessions per day ~ Gamma(k, theta), heavy tail.
    activity_shape: float = 0.25
    activity_scale: float = 0.62
    checkout_reach: float = 0.35  # P(session reaches checkout_open)

    # Hidden user-level propensity to complete a payment after an attempt.
    propensity_alpha: float = 2.0
    propensity_beta: float = 2.0

    # Cart value, RUB.
    cart_median: float = 2700.0
    cart_sigma: float = 0.81  # lognormal sigma, calibrated on Olist order totals
    # Hidden baseline split: how cart value relates to payment behaviour.
    # It is independent of the product threshold chosen in experiment.json.
    baseline_cart_split: float = 3000.0

    # Funnel.
    attempt_prob: float = 0.80
    success_given_attempt_high_cart: float = 0.50
    success_given_attempt_low_cart: float = 0.3125
    late_pay_prob: float = 0.06  # payment 25-36h after open

    # Treatment effects.
    rel_uplift_eligible: float = 0.12
    week1_multiplier: float = 1.4
    week2_multiplier: float = 0.9
    rel_uplift_amount: float = 0.06

    # Assignment anomaly: iOS gets a higher treatment probability than the
    # global target; the remaining platforms compensate so the overall split
    # still matches the design target.
    ios_treat_shift: float = 0.04

    # Installment take-up among eligible treated paid orders, calibrated on
    # the Olist share of orders paid in >1 installment. The product itself is
    # fixed at 4 payments.
    installment_takeup_eligible_treated: float = 0.515

    # Guardrail: cancellation within the guardrail window after payment.
    cancel_prob: float = 0.05
    cancel_uplift_eligible_treated: float = 0.015

    # Logging noise.
    duplicate_success_share: float = 0.008

    def treat_probabilities(self, treatment_share: float) -> tuple[float, float]:
        """Return (iOS treatment probability, probability for other platforms).

        The other-platform probability compensates iOS so that the expected
        global share equals ``treatment_share``.
        """
        ios_prob = treatment_share + self.ios_treat_shift
        other_prob = (
            treatment_share - ios_prob * self.ios_share
        ) / (1.0 - self.ios_share)
        if not (0.0 <= ios_prob <= 1.0 and 0.0 <= other_prob <= 1.0):
            raise ValueError(
                "treatment_share is incompatible with the platform mix "
                f"(ios={ios_prob:.3f}, other={other_prob:.3f})"
            )
        return ios_prob, other_prob


# Session time-of-day profile (24 hours, mean-normalised at use).
HOUR_WEIGHTS = (
    0.30, 0.20, 0.15, 0.12, 0.12, 0.18, 0.35, 0.60,
    0.80, 0.90, 0.95, 1.00, 1.05, 1.00, 0.95, 0.95,
    1.00, 1.05, 1.15, 1.30, 1.40, 1.35, 1.10, 0.70,
)

# Day-of-week profile, Monday = 0.
WEEKDAY_FACTORS = (1.00, 1.02, 1.02, 1.02, 1.06, 1.08, 1.05)
