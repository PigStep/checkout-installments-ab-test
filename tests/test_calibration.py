"""Committed calibration parameters must match the generator defaults."""

from __future__ import annotations

import json
from pathlib import Path

from generator.config import Params

ROOT = Path(__file__).resolve().parent.parent


def test_generator_uses_calibrated_values():
    params = Params()
    stored = json.loads((ROOT / "calibration" / "params.json").read_text())
    calibrated = stored["calibrated_from_olist"]
    assert params.cart_sigma == calibrated["cart_sigma"]
    assert params.installment_takeup_eligible_treated == calibrated["installment_takeup_eligible_treated"]
    assert params.cart_median == stored["not_calibrated"]["absolute_currency"]["cart_median_rub"]
    assert params.eligible_threshold == stored["not_calibrated"]["absolute_currency"]["eligible_threshold_rub"]
    assert params.cancel_prob == stored["not_calibrated"]["cancellation"]["cancel_prob_control"]
    assert (
        params.cancel_uplift_eligible_treated
        == stored["not_calibrated"]["cancellation"]["cancel_uplift_eligible_treated"]
    )
    assert abs(stored["olist_reference"]["log_sd_order_total"] - 0.8107299422112) < 1e-9


def test_fidelity_lists_all_three_categories():
    text = (ROOT / "calibration" / "fidelity.md").read_text()
    for word in ("калибровано", "допущение", "не покрыто"):
        assert word in text
