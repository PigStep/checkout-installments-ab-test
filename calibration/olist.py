"""Build calibration aggregates from the real Olist dataset.

Raw CSVs are not committed (``calibration/raw/`` is gitignored). This module
reads them, computes aggregates and writes the committable artifacts:

- ``calibration/olist_aggregates.json`` — reference statistics from Olist;
- ``calibration/params.json`` — calibrated generator parameters and explicit
  assumptions, so the generator and analysis reproduce without Kaggle.

Download the two input files from the public Olist dataset into
``calibration/raw/``:

- https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_order_payments_dataset.csv
- https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_orders_dataset.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
AGGREGATES_PATH = ROOT / "olist_aggregates.json"
PARAMS_PATH = ROOT / "params.json"

PAYMENTS_FILE = "olist_order_payments_dataset.csv"
ORDERS_FILE = "olist_orders_dataset.csv"

# Assumed by the experiment design rather than estimated from Olist.
DESIGN_ASSUMPTIONS = {
    "cart_median_rub": 2700.0,
    "eligible_threshold_rub": 3000.0,
    "installment_plan_payments": 4,
    "cancel_prob_control": 0.05,
    "cancel_uplift_eligible_treated": 0.015,
    "rel_uplift_eligible": 0.12,
    "rel_uplift_amount": 0.06,
    "week1_novelty_multiplier": 1.4,
    "week2_novelty_multiplier": 0.9,
    "ios_share": 0.30,
    "android_share": 0.45,
    "ios_treat_prob": 0.54,
    "bot_user_share": 0.01,
    "duplicate_success_share": 0.008,
    "base_eligible_payment_rate_24h": 0.40,
    "base_other_payment_rate_24h": 0.25,
    "attempt_prob": 0.80,
}


def _require_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = [f for f in (PAYMENTS_FILE, ORDERS_FILE) if not (RAW / f).exists()]
    if missing:
        raise SystemExit(
            "Missing Olist raw files in calibration/raw/: "
            + ", ".join(missing)
            + "\nSee calibration/olist.py docstring for download URLs."
        )
    payments = pd.read_csv(RAW / PAYMENTS_FILE)
    orders = pd.read_csv(RAW / ORDERS_FILE)
    return payments, orders


def build_aggregates(payments: pd.DataFrame, orders: pd.DataFrame) -> dict:
    order_pay = payments.groupby("order_id").agg(
        total_value=("payment_value", "sum"),
        max_installments=("payment_installments", "max"),
        n_payment_rows=("payment_sequential", "size"),
    )
    paid = order_pay[order_pay.total_value > 0].copy()
    paid["log_total"] = np.log(paid.total_value)

    inst_counts = (
        order_pay.loc[order_pay.max_installments > 1, "max_installments"]
        .astype(int)
        .value_counts()
        .sort_index()
    )

    # Credit-card only: the closest analogue to an installment product.
    credit_orders = payments.loc[payments.payment_type == "credit_card"].groupby("order_id").agg(
        max_installments=("payment_installments", "max"),
    )
    credit_share_inst = float((credit_orders.max_installments > 1).mean())

    status_counts = orders.order_status.value_counts().to_dict()
    n_orders = int(len(orders))
    cancelled = int((orders.order_status == "canceled").sum())

    q = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    quantiles = {f"q{int(p * 100):02d}": float(paid.total_value.quantile(p)) for p in q}

    aggregates = {
        "source": "Olist Brazilian E-Commerce Public Dataset (Kaggle / olist/work-at-olist-data)",
        "files": {
            "orders": ORDERS_FILE,
            "payments": PAYMENTS_FILE,
        },
        "orders": {
            "n_orders": n_orders,
            "n_payment_rows": int(len(payments)),
            "n_orders_with_payment": int(order_pay.shape[0]),
            "status_counts": {str(k): int(v) for k, v in status_counts.items()},
            "cancelled_share": float(cancelled / n_orders),
        },
        "order_value_brl": {
            "n": int(len(paid)),
            "min": float(paid.total_value.min()),
            "max": float(paid.total_value.max()),
            "mean": float(paid.total_value.mean()),
            "median": float(paid.total_value.median()),
            **quantiles,
            "log_mean": float(paid.log_total.mean()),
            "log_sd": float(paid.log_total.std()),
        },
        "installments": {
            "orders_with_gt1_share": float((order_pay.max_installments > 1).mean()),
            "orders_with_gt1_count": int((order_pay.max_installments > 1).sum()),
            "credit_card_orders_with_gt1_share": credit_share_inst,
            "median_among_gt1": float(order_pay.loc[order_pay.max_installments > 1, "max_installments"].median()),
            "max": int(order_pay.max_installments.max()),
            "distribution_among_gt1": {str(int(k)): int(v) for k, v in inst_counts.items()},
        },
        "payment_types_rows": {str(k): int(v) for k, v in payments.payment_type.value_counts().items()},
        "cancellation_note": (
            "Order status 'canceled' is ~0.6% and there are no return events; "
            "the 5% cancellation assumption is not calibrated from Olist."
        ),
    }
    return aggregates


def build_params(aggregates: dict) -> dict:
    cart_sigma = round(aggregates["order_value_brl"]["log_sd"], 2)
    takeup = round(aggregates["installments"]["orders_with_gt1_share"], 3)
    return {
        "source": "calibration/olist_aggregates.json",
        "calibrated_from_olist": {
            "cart_sigma": cart_sigma,
            "installment_takeup_eligible_treated": takeup,
        },
        "not_calibrated": {
            "cancellation": {
                "cancel_prob_control": DESIGN_ASSUMPTIONS["cancel_prob_control"],
                "cancel_uplift_eligible_treated": DESIGN_ASSUMPTIONS["cancel_uplift_eligible_treated"],
                "reason": "Olist canceled share is ~0.6%, there are no returns; 5% is an industry assumption.",
            },
            "absolute_currency": {
                "cart_median_rub": DESIGN_ASSUMPTIONS["cart_median_rub"],
                "eligible_threshold_rub": DESIGN_ASSUMPTIONS["eligible_threshold_rub"],
                "reason": "Olist is in BRL; only the shape of the distribution is transferred, absolute sums are conventionally mapped to RUB.",
            },
            "other_design_parameters": {
                k: v
                for k, v in DESIGN_ASSUMPTIONS.items()
                if k not in {"cancel_prob_control", "cancel_uplift_eligible_treated", "cart_median_rub", "eligible_threshold_rub"}
            },
        },
        "olist_reference": {
            "log_sd_order_total": aggregates["order_value_brl"]["log_sd"],
            "installment_gt1_share_all_orders": aggregates["installments"]["orders_with_gt1_share"],
            "installment_gt1_share_credit_card": aggregates["installments"]["credit_card_orders_with_gt1_share"],
            "median_order_value_brl": aggregates["order_value_brl"]["median"],
        },
        "mapping_notes": {
            "cart_sigma": "Order-total log-sd from Olist (0.81) is used as the lognormal sigma of checkout cart value; median is fixed at 2 700 RUB by design.",
            "installment_takeup_eligible_treated": "Olist share of orders with >1 installment (51.5%) is used as take-up among eligible treated paid orders; the product itself is fixed at 4 payments.",
        },
    }


def main() -> None:
    payments, orders = _require_raw()
    aggregates = build_aggregates(payments, orders)
    params = build_params(aggregates)
    AGGREGATES_PATH.write_text(json.dumps(aggregates, ensure_ascii=False, indent=2) + "\n")
    PARAMS_PATH.write_text(json.dumps(params, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {AGGREGATES_PATH}")
    print(f"wrote {PARAMS_PATH}")
    print("calibrated:", params["calibrated_from_olist"])


if __name__ == "__main__":
    main()
