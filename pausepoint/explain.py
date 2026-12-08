# ============================================================================
# FILE: pausepoint/explain.py
#
# WHAT IT IS: Explains a decision in words.
# Builds the reason codes (for example "first-time recipient"), the warning text a customer
# sees, and the evidence packet an analyst reviews. Used by scoring.py.
# ============================================================================
"""Reason codes, customer warning text, and the analyst evidence packet.

* Reason codes = fired rules + the biggest positive logistic-regression
  contributions (coefficient x standardized value). WHY LR even when gradient
  boosting is the scoring model: LR contributions are exact and easy to
  defend; a GB explanation would need extra tooling (SHAP) we chose not to add.
* Warning text is calm, short, asks ONE specific question and never accuses.
* The evidence packet is the ONLY data the GenAI assistant may see.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pausepoint import rules
from pausepoint.features import FEATURE_DESCRIPTIONS

MEMO_SCAM_THRESHOLD = 0.7  # memo model score that counts as "scam-like" when picking the warning wording

# feature -> plain-English sentence using the actual value (only used when it RAISES risk)
_TEMPLATES = {
    "log_amount": lambda v, r: f"Large payment (${r['amount']:,.0f})",
    "amount_zscore": lambda v, r: f"Amount is {v:.1f} standard deviations above this customer's normal",
    "amount_to_typical_ratio": lambda v, r: f"Amount is {v:.1f}x this customer's usual",
    "pct_of_balance": lambda v, r: f"Sends {v:.0%} of the account balance",
    "is_first_time_payee": lambda v, r: "First payment to this recipient",
    "payee_account_age_days": lambda v, r: f"Recipient's account is only {v:.0f} days old",
    "payee_name_match_score": lambda v, r: f"Name entered matches the recipient's registered name only {v:.0%}",
    "is_new_device": lambda v, r: "Sent from a device this customer has never used",
    "recent_password_reset": lambda v, r: "Password was reset just before this payment",
    "login_to_send_seconds": lambda v, r: f"Sent only {v:.0f} seconds after login",
    "is_unusual_hour": lambda v, r: "Sent at an hour this customer rarely uses",
    "velocity_count_1h": lambda v, r: f"{v:.0f} other payments in the past hour",
    "velocity_sum_1h": lambda v, r: f"${v:,.0f} already sent in the past hour",
    "velocity_count_24h": lambda v, r: f"{v:.0f} other payments in the past 24 hours",
    "velocity_sum_24h": lambda v, r: f"${v:,.0f} already sent in the past 24 hours",
    "new_payees_last_7d": lambda v, r: f"{v:.0f} new recipients added in the past 7 days",
    "escalation_flag": lambda v, r: "Larger than the previous payment to this recently-added recipient",
    "memo_risk_keyword": lambda v, r: "Memo contains a common scam keyword",
    "memo_scam_score": lambda v, r: f"Memo reads like a scam message (memo model: {v:.0%} scam-like)",
    "customer_account_age_days": lambda v, r: f"Customer account is {v:.0f} days old",
    "payee_in_degree_7d": lambda v, r: f"Recipient was paid by {v:.0f} different people in the past 7 days",
    "payee_fan_in_new_senders": lambda v, r: f"{v:.0%} of the recipient's recent senders are brand new to it",
    "payee_pass_through_ratio": lambda v, r: f"Recipient forwarded {v:.0%} of incoming money within 24 hours",
    "payee_out_degree_to_hub": lambda v, r: "Recipient forwards money to a collection 'hub' account",
    "shared_device_across_customers": lambda v, r: f"Device was used by {v:.0f} other customer(s)",
    "two_hop_risk": lambda v, r: ("Recipient account appears in an earlier reported fraud case" if v >= 1
                                  else "Recipient is linked to an account from an earlier reported fraud case"),
}


def lr_contributions(lr_pipeline: Any, X: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contribution to the LR log-odds: coefficient x standardized value."""
    scaler, lr = lr_pipeline.named_steps["scale"], lr_pipeline.named_steps["lr"]
    z = scaler.transform(X[list(scaler.feature_names_in_)])
    return pd.DataFrame(z * lr.coef_[0], columns=scaler.feature_names_in_, index=X.index)


def reason_codes(row: pd.Series, rules_fired: list[str], contributions: pd.Series, top_n: int = 5) -> list[dict]:
    """Top drivers for one payment: fired rules first, then the largest positive LR contributions."""
    reasons = [{"code": rid, "text": rules.RULE_TEXT[rid], "source": "rule"} for rid in rules_fired if rid]
    for feat, contrib in contributions.sort_values(ascending=False).items():
        if len(reasons) >= top_n or contrib <= 0.25:  # ignore tiny nudges
            break
        if feat in ("customer_account_age_days",):  # an old account is not a reason to worry
            continue
        reasons.append({"code": feat, "text": _TEMPLATES[feat](row[feat], row), "source": "model",
                        "contribution": round(float(contrib), 2)})
    return reasons[:top_n]


def _scammy_memo(row: pd.Series) -> bool:
    """Keyword list OR the memo model says the memo reads like a scam."""
    return bool(row["memo_risk_keyword"]) or row["memo_scam_score"] >= MEMO_SCAM_THRESHOLD


def likely_pattern(row: pd.Series) -> str:
    """Best-guess scam pattern, used ONLY to choose the wording of the customer warning."""
    if row["is_new_device"] and (row["recent_password_reset"] or row["login_to_send_seconds"] < 90):
        return "account_takeover"
    if row["payee_pass_through_ratio"] > 0.3 or row["payee_out_degree_to_hub"] > 0:
        return "mule"
    if row["pct_of_balance"] > 0.5 and (row["payee_name_match_score"] < 0.6 or _scammy_memo(row)):
        return "impersonation"
    if row["escalation_flag"] or _scammy_memo(row):
        return "romance_investment"
    return "general"


WARNINGS = {
    "impersonation": ("Has someone asked you to move your money?",
                      "Prairie Digital Bank, the IRS and government agencies will never ask you to move money "
                      "to a 'safe account' or pay to 'verify' your identity.",
                      "Did someone contact you by phone, text or email and tell you to send this payment?"),
    "romance_investment": ("Take a moment before you send",
                           "Scammers build trust over weeks, then ask for money for investments, fees, travel or "
                           "emergencies. Payments sent now usually cannot be returned.",
                           "Have you met this person face-to-face, and did they ask you to send this money?"),
    "account_takeover": ("Please confirm this is you",
                         "We noticed a new device and recent sign-in changes on your account.",
                         "Are you the person sending this payment from this device right now?"),
    "mule": ("Check who you are paying",
             "This recipient's account shows unusual activity. Job offers, prize claims and 'refunds' that ask "
             "you to send money are common scams.",
             "Do you personally know this recipient, and are you paying for something you have received?"),
    "general": ("Please double-check this payment",
                "Instant payments are final once sent and usually cannot be recalled.",
                "Do you know and trust this recipient, and did you verify their details yourself?"),
}


def customer_warning(pattern: str) -> dict[str, str]:
    """Customer-facing warning for the CONFIRM tier: title, body, the one question to answer."""
    title, body, question = WARNINGS.get(pattern, WARNINGS["general"])
    return {"pattern": pattern, "title": title, "body": body, "question": question}


def _num(v: Any) -> Any:
    """JSON-friendly rounding so numbers in the packet are easy to cite and check."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 2)
    return v


def evidence_packet(payment: dict, row: pd.Series, result: dict, customer_stats: dict) -> dict[str, Any]:
    """Exactly the facts the GenAI case summary is allowed to use (flat dict, field -> value)."""
    packet: dict[str, Any] = {
        "payment_id": payment.get("payment_id", "LIVE"), "customer_id": payment["customer_id"],
        "payee_id": payment.get("payee_id", ""), "amount": payment["amount"], "memo": payment.get("memo", ""),
        "payee_name_entered": payment.get("payee_name_entered", ""), "rail": payment.get("rail", "RTP"),
        "pausepoint_score": result["score"], "tier": result["tier"],
        "rules_score": result["detector_scores"]["rules"], "anomaly_score": result["detector_scores"]["anomaly"],
        "supervised_score": result["detector_scores"]["supervised"],
        "rules_fired": "; ".join(rules.RULE_TEXT[r] for r in result["rules_fired"]) or "none",
        "reason_codes": "; ".join(r["text"] for r in result["top_reasons"]),
    }
    packet.update({k: row[k] for k in FEATURE_DESCRIPTIONS})
    packet.update(customer_stats)
    return {k: _num(v) for k, v in packet.items()}
