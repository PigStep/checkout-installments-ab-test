"""Analyst design input: parsing, validation and derived timeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from generator.config import WorldParams
from generator.design import load_design, parse_design

ROOT = Path(__file__).resolve().parent.parent


def test_dev_design_loads_and_derives_tail():
    design = load_design(ROOT / "tests" / "fixtures" / "dev_design.json")
    assert design.n_users == 20_000
    assert design.total_days == design.history_days + design.enroll_days + design.tail_days
    assert design.tail_days >= design.guardrail_window_days


def test_design_rejects_missing_fields():
    raw = json.loads((ROOT / "tests" / "fixtures" / "dev_design.json").read_text())
    raw["n_users"] = None
    with pytest.raises(ValueError, match="n_users"):
        parse_design(raw)

    for field in ("eligible_threshold_rub", "mde_pp"):
        raw = json.loads((ROOT / "tests" / "fixtures" / "dev_design.json").read_text())
        raw[field] = None
        with pytest.raises(ValueError, match=field):
            parse_design(raw)


def test_threshold_is_design_input_not_hardcoded():
    raw = json.loads((ROOT / "tests" / "fixtures" / "dev_design.json").read_text())
    raw["eligible_threshold_rub"] = 5000.0
    design = parse_design(raw)
    assert design.eligible_threshold_rub == 5000.0
    assert not hasattr(WorldParams(), "eligible_threshold")


def test_design_rejects_unknown_rule_and_platform():
    raw = json.loads((ROOT / "tests" / "fixtures" / "dev_design.json").read_text())
    raw["assignment_rule"] = "session_hash"
    with pytest.raises(ValueError, match="assignment_rule"):
        parse_design(raw)

    raw = json.loads((ROOT / "tests" / "fixtures" / "dev_design.json").read_text())
    raw["audience_platforms"] = ["ios", "smart_fridge"]
    with pytest.raises(ValueError, match="unknown audience"):
        parse_design(raw)
