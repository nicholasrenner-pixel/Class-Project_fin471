# ============================================================================
# FILE: pausepoint/rules.py
#
# WHAT IT IS: Detector A: the old-style fixed rules (the "status quo" PausePoint must beat).
# Simple if-this-then-points checks (large payment to a first-time recipient, amount far
# above usual, new device after a password reset, scam word in the memo, ...) that add up
# to a 0-100 score.
# ============================================================================
"""Detector A: the legacy rules baseline ("status quo").

WHY keep rules at all: they are transparent, regulators and analysts read
them instantly, and they are the benchmark PausePoint must beat. Each rule
is a plain threshold on the feature table; points add up to a 0-100 score.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

Rule = tuple[str, str, int, Callable[[pd.DataFrame], pd.Series]]

RULES: list[Rule] = [
    ("R1", "Large payment (over $2,000) to a first-time recipient", 30,
     lambda X: (X.amount > 2000) & (X.is_first_time_payee == 1)),
    ("R2", "Amount is more than 3x this customer's usual", 20,
     lambda X: X.amount_to_typical_ratio > 3),
    ("R3", "Third (or more) payment within one hour", 20,
     lambda X: X.velocity_count_1h >= 2),
    ("R4", "New device + recent password reset + first-time recipient", 45,
     lambda X: (X.is_new_device == 1) & (X.recent_password_reset == 1) & (X.is_first_time_payee == 1)),
    ("R5", "Sends over 70% of the balance to a first-time recipient", 25,
     lambda X: (X.pct_of_balance > 0.7) & (X.is_first_time_payee == 1)),
    ("R6", "Sent within 60 seconds of login to a first-time recipient", 15,
     lambda X: (X.login_to_send_seconds < 60) & (X.is_first_time_payee == 1)),
    ("R7", "Memo contains a scam keyword", 10,
     lambda X: X.memo_risk_keyword == 1),
]
RULE_TEXT = {rid: text for rid, text, _, _ in RULES}

HARD_OVERRIDE_TEXT = ("Hard override: new device + recent password reset + first-time recipient + "
                      "over 50% of balance -> always HOLD")


def evaluate_rules(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (which rules fired per payment as booleans, rules score 0-100).

    X needs the feature columns plus raw `amount`.
    """
    fired = pd.DataFrame({rid: fn(X).astype(bool) for rid, _, _, fn in RULES}, index=X.index)
    points = pd.Series({rid: pts for rid, _, pts, _ in RULES})
    score = (fired * points).sum(axis=1).clip(upper=100)
    return fired, score


def hard_override(X: pd.DataFrame) -> pd.Series:
    """Account-takeover signature that must never be auto-sent, whatever the models say.

    WHY: models can be wrong or drift; a few bright-line controls are a
    standard governance backstop.
    """
    return ((X.is_new_device == 1) & (X.recent_password_reset == 1)
            & (X.is_first_time_payee == 1) & (X.pct_of_balance > 0.5))
