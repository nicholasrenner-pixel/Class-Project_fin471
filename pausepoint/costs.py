# ============================================================================
# FILE: pausepoint/costs.py
#
# WHAT IT IS: Puts a dollar value on a set of decisions.
# Adds up analyst review costs, customer friction and fraud losses that got through, so
# different cutoffs can be compared in dollars. Assumptions come from config.py.
# ============================================================================
"""Dollar cost/benefit of a routing policy. All assumptions live in config.py.

Per payment:
* HOLD costs an analyst review ($25). Held fraud is stopped ANALYST_CATCH_RATE of the time.
* CONFIRM on fraud stops WARNING_EFFECTIVENESS[scenario] of the dollars.
  Account takeover ~0%: the ATTACKER sees the warning and clicks "confirm".
* Friction on legit customers costs support time plus a chance they leave.
Net benefit = fraud $ stopped - review costs - friction costs, vs doing nothing.

Who bears the loss matters for the business case: account takeover is an
UNAUTHORIZED transfer (Reg E: the bank generally reimburses), while APP scams
are AUTHORIZED by the customer (generally the customer's loss today).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pausepoint import config

BANK_LOSS_SCENARIOS = {"account_takeover"}  # Reg E unauthorized -> bank reimburses


def default_assumptions() -> dict:
    """The dollar assumptions from config.py (the app lets users override them)."""
    return {"analyst_review_cost": config.ANALYST_REVIEW_COST, "confirm_friction_cost": config.CONFIRM_FRICTION_COST,
            "customer_lifetime_value": config.CUSTOMER_LIFETIME_VALUE, "churn_prob_confirm": config.CHURN_PROB_CONFIRM,
            "churn_prob_hold": config.CHURN_PROB_HOLD, "analyst_catch_rate": config.ANALYST_CATCH_RATE,
            "warning_effectiveness": dict(config.WARNING_EFFECTIVENESS)}


def payment_dollars(df: pd.DataFrame, tier: np.ndarray | pd.Series | None = None,
                    assumptions: dict | None = None) -> pd.DataFrame:
    """Row-level dollars. df needs amount, label, scenario_type (and tier unless passed)."""
    a = assumptions or default_assumptions()
    tier = np.asarray(df["tier"] if tier is None else tier)
    fraud = df.label.to_numpy() == 1
    amt = df.amount.to_numpy(dtype=float)
    warn_eff = df.scenario_type.map(a["warning_effectiveness"]).fillna(0.3).to_numpy()
    stop_share = np.select([tier == "HOLD", tier == "CONFIRM"], [a["analyst_catch_rate"], warn_eff], 0.0)
    stopped = np.where(fraud, amt * stop_share, 0.0)
    review = np.where(tier == "HOLD", a["analyst_review_cost"], 0.0)
    friction = np.where(~fraud & (tier == "CONFIRM"),
                        a["confirm_friction_cost"] + a["churn_prob_confirm"] * a["customer_lifetime_value"], 0.0)
    friction += np.where(~fraud & (tier == "HOLD"), a["churn_prob_hold"] * a["customer_lifetime_value"], 0.0)
    return pd.DataFrame({"fraud_stopped": stopped, "fraud_missed": np.where(fraud, amt, 0.0) - stopped,
                         "review_cost": review, "friction_cost": friction}, index=df.index)


def summarize(df: pd.DataFrame, tier: np.ndarray | pd.Series | None = None,
              assumptions: dict | None = None) -> dict[str, float]:
    """Totals + net benefit for a policy, split by who would have borne the loss."""
    d = payment_dollars(df, tier, assumptions)
    bank = df.scenario_type.isin(BANK_LOSS_SCENARIOS).to_numpy()
    out = {k: round(float(v), 2) for k, v in d.sum().items()}
    out["fraud_stopped_bank_losses"] = round(float(d.fraud_stopped[bank].sum()), 2)
    out["fraud_stopped_customer_losses"] = round(float(d.fraud_stopped[~bank].sum()), 2)
    out["net_benefit"] = round(out["fraud_stopped"] - out["review_cost"] - out["friction_cost"], 2)
    return out
