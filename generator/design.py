"""Analyst-owned experiment design loaded from ``experiment.json``.

The platform takes these decisions as input instead of hard-coding them in the
generator: population size, timeline, audience, split, assignment rule,
product threshold, MDE and the outcome windows used to build sealed potential
outcomes.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SUPPORTED_ASSIGNMENT_RULES = ("hash_user_id",)
ALLOWED_PLATFORMS = ("ios", "android", "web")


@dataclass(frozen=True)
class ExperimentDesign:
    n_users: int
    t0: str
    history_days: int
    enroll_days: int
    treatment_share: float
    assignment_rule: str
    primary_window_hours: float
    guardrail_window_days: float
    eligible_threshold_rub: float
    mde_pp: float
    audience_platforms: tuple[str, ...] = ALLOWED_PLATFORMS

    @property
    def tail_days(self) -> int:
        """Follow-up after enrollment: primary window + guardrail + buffer."""
        span_days = self.primary_window_hours / 24.0 + self.guardrail_window_days
        return int(math.ceil(span_days)) + 1

    @property
    def total_days(self) -> int:
        return self.history_days + self.enroll_days + self.tail_days

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["audience_platforms"] = list(self.audience_platforms)
        data["tail_days"] = self.tail_days
        data["total_days"] = self.total_days
        return data


def _require(data: dict[str, Any], key: str) -> Any:
    if key not in data or data[key] is None:
        raise ValueError(f"experiment design is missing required field: {key!r}")
    return data[key]


def parse_design(data: dict[str, Any]) -> ExperimentDesign:
    n_users = _require(data, "n_users")
    t0 = _require(data, "t0")
    history_days = _require(data, "history_days")
    enroll_days = _require(data, "enroll_days")
    treatment_share = _require(data, "treatment_share")
    assignment_rule = _require(data, "assignment_rule")
    primary_window_hours = _require(data, "primary_window_hours")
    guardrail_window_days = _require(data, "guardrail_window_days")
    eligible_threshold_rub = _require(data, "eligible_threshold_rub")
    mde_pp = _require(data, "mde_pp")
    audience = data.get("audience_platforms")
    if audience is None:
        raise ValueError("experiment design is missing required field: 'audience_platforms'")

    if not isinstance(n_users, int) or n_users <= 0:
        raise ValueError("n_users must be a positive integer")
    if not isinstance(t0, str) or not t0:
        raise ValueError("t0 must be an ISO date string, e.g. '2026-01-12'")
    for name, value in (("history_days", history_days), ("enroll_days", enroll_days)):
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(treatment_share, (int, float)) or not 0.0 < float(treatment_share) < 1.0:
        raise ValueError("treatment_share must be strictly between 0 and 1")
    if assignment_rule not in SUPPORTED_ASSIGNMENT_RULES:
        raise ValueError(
            f"unsupported assignment_rule {assignment_rule!r}; "
            f"supported: {', '.join(SUPPORTED_ASSIGNMENT_RULES)}"
        )
    if not isinstance(primary_window_hours, (int, float)) or float(primary_window_hours) <= 0:
        raise ValueError("primary_window_hours must be positive")
    if not isinstance(guardrail_window_days, (int, float)) or float(guardrail_window_days) <= 0:
        raise ValueError("guardrail_window_days must be positive")
    if not isinstance(eligible_threshold_rub, (int, float)) or float(eligible_threshold_rub) <= 0:
        raise ValueError("eligible_threshold_rub must be a positive number")
    if not isinstance(mde_pp, (int, float)) or float(mde_pp) <= 0:
        raise ValueError("mde_pp must be a positive number")
    if not isinstance(audience, list) or not audience:
        raise ValueError("audience_platforms must be a non-empty list")
    unknown = set(audience) - set(ALLOWED_PLATFORMS)
    if unknown:
        raise ValueError(f"unknown audience platforms: {sorted(unknown)}")

    return ExperimentDesign(
        n_users=n_users,
        t0=t0,
        history_days=history_days,
        enroll_days=enroll_days,
        treatment_share=float(treatment_share),
        assignment_rule=assignment_rule,
        primary_window_hours=float(primary_window_hours),
        guardrail_window_days=float(guardrail_window_days),
        eligible_threshold_rub=float(eligible_threshold_rub),
        mde_pp=float(mde_pp),
        audience_platforms=tuple(dict.fromkeys(audience)),
    )


def load_design(path: str | Path) -> ExperimentDesign:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("experiment design must be a JSON object")
    return parse_design(raw)
