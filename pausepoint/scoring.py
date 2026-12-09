# ============================================================================
# FILE: pausepoint/scoring.py
#
# WHAT IT IS: Scores ONE payment from start to finish.
# Checks the input, builds its features, runs the detectors, picks SEND / CONFIRM / HOLD,
# and lists the reasons. Powers the "Send a payment" demo. If anything goes wrong it
# fails safe: the payment is held for a human.
# ============================================================================
"""Score ONE payment end-to-end: validate -> features -> detectors -> tier -> reasons -> warning.

This powers the live "Send a Payment" demo and the analyst case view, so it
must be fast and must never crash: bad input returns {"ok": False, "error"},
and any unexpected failure while scoring routes the payment to HOLD (fail
safe: if we cannot score it, a human looks at it).
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from pausepoint import config, explain, generate, models
from pausepoint.features import (GraphState, behavioral_features, day_number, run_graph, segment_stats,
                                 usual_pairs)

MAX_AMOUNT = 1_000_000.0  # demo cap; real RTP/FedNow limits are set per bank


@dataclass
class Engine:
    """Everything scoring needs, loaded once (Streamlit caches it with st.cache_resource)."""

    bundle: dict[str, Any]
    customers: pd.DataFrame
    payees: pd.DataFrame
    payments: pd.DataFrame
    seg_stats: dict[str, dict[str, float]]
    graph: GraphState
    now: pd.Timestamp  # the demo happens the day after the data ends


@lru_cache(maxsize=1)
def load_engine() -> Engine:
    """Load data + models and replay history into the graph state (a few seconds, once)."""
    t = generate.load()
    pay = t["payments"].sort_values("timestamp").reset_index(drop=True)
    _, state = run_graph(pay, t["transfers"], usual_pairs(t["customers"]), collect=False)
    now = pd.Timestamp(config.START_DATE) + pd.Timedelta(days=config.N_DAYS)
    state.flush_day(day_number(now))
    return Engine(models.load_bundle(), t["customers"], t["payees"], pay,
                  segment_stats(pay, t["customers"]), state, now)


def _bool(v: Any) -> bool:
    """Lenient boolean parsing for form/JSON input."""
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y", "on")
    return bool(v)


def _validate(p: dict, eng: Engine, history: pd.DataFrame) -> tuple[dict | None, str | None]:
    """Clean and check a raw payment dict. Returns (clean, None) or (None, error message)."""
    if not isinstance(p, dict):
        return None, "Payment must be a dictionary."
    cid = str(p.get("customer_id", "")).strip()
    if cid not in set(eng.customers.customer_id):
        return None, f"Unknown customer '{cid}'."
    try:
        amount = round(float(p.get("amount")), 2)
    except (TypeError, ValueError):
        return None, "Amount must be a number."
    if not np.isfinite(amount) or amount <= 0:
        return None, "Amount must be greater than $0."
    if amount > MAX_AMOUNT:
        return None, f"Amount exceeds the ${MAX_AMOUNT:,.0f} instant-payment limit."
    try:
        hour = int(float(p.get("hour", 12))) % 24
        login_s = max(0.0, float(p.get("login_to_send_seconds", 180)))
        payee_age = max(0.0, float(p.get("payee_account_age_days", 365)))
    except (TypeError, ValueError):
        return None, "Hour, login seconds and payee account age must be numbers."
    last = history.iloc[-1] if len(history) else None
    default_bal = float(last.balance_before - last.amount) if last is not None else 1000.0
    raw_bal = p.get("balance_before")
    try:  # only a missing balance falls back to history; an entered $0 is a real $0
        balance = max(default_bal, 0.0) if raw_bal is None or str(raw_bal).strip() == "" else float(raw_bal)
    except (TypeError, ValueError):
        return None, "Balance must be a number."
    if not np.isfinite(balance):
        return None, "Balance must be a number."
    if amount > balance:
        return None, f"Insufficient funds: balance is ${balance:,.2f} (instant payments cannot overdraw)."
    payee_id = str(p.get("payee_id") or "").strip()
    known_payee = payee_id in set(eng.payees.payee_id)
    entered = str(p.get("payee_name_entered") or "").strip()[:80]
    registered = str(p.get("payee_registered_name") or entered).strip()[:80]
    if not known_payee and not registered:
        return None, "Enter the recipient's name."
    new_device = _bool(p.get("is_new_device", False))
    device = (f"D-{cid}-demo-new" if new_device
              else (str(last.device_id) if last is not None else f"D-{cid}-0"))
    return {
        "payment_id": str(p.get("payment_id", "LIVE")), "customer_id": cid,
        "payee_id": payee_id if known_payee else f"NEW-{zlib.crc32(registered.lower().encode()) % 10**6:06d}",
        "payee_registered_name": None if known_payee else registered,
        "payee_account_age_days_input": None if known_payee else payee_age,
        "amount": amount, "memo": str(p.get("memo") or "")[:140], "device_id": device,
        "is_new_device": new_device, "recent_password_reset": _bool(p.get("recent_password_reset", False)),
        "hour": hour, "login_to_send_seconds": login_s, "balance_before": balance,
        "payee_name_entered": entered or registered, "rail": str(p.get("rail", "RTP")),
    }, None


def customer_stats(history: pd.DataFrame, cust: pd.Series) -> dict[str, Any]:
    """Short customer-history summary for the analyst / evidence packet (no age_band: not needed)."""
    return {
        "customer_segment": cust.segment, "customer_tenure_days": int(cust.account_age_days),
        "customer_prior_payments_90d": int(len(history)),
        "customer_median_payment": float(history.amount.median()) if len(history) else 0.0,
        "customer_largest_prior_payment": float(history.amount.max()) if len(history) else 0.0,
        "customer_usual_payee_count": int(len(cust.usual_payees)),
    }


def score_features(X: pd.DataFrame, eng: Engine, confirm_cutoff: float = config.CONFIRM_CUTOFF,
                   hold_cutoff: float = config.HOLD_CUTOFF) -> dict[str, Any]:
    """Score a one-row feature frame (needs FEATURE_COLUMNS + amount) into the result dict."""
    s = models.score_frame(eng.bundle, X).iloc[0]
    tier = str(models.tier_for([s.final_score], [s.hard_override], confirm_cutoff, hold_cutoff)[0])
    row = X.iloc[0]
    fired = [r for r in s.rules_fired.split(",") if r]
    contrib = explain.lr_contributions(eng.bundle["logistic_regression"], X).iloc[0]
    reasons = explain.reason_codes(row, fired, contrib)
    warning = explain.customer_warning(explain.likely_pattern(row)) if tier == "CONFIRM" else None
    return {
        "ok": True, "score": float(s.final_score), "tier": tier, "hard_override": bool(s.hard_override),
        "detector_scores": {"rules": float(s.rules_score), "anomaly": round(float(s.anomaly_score), 1),
                            "supervised": round(float(s.supervised_score), 1),
                            "logistic_regression": round(100 * float(s.lr_prob), 1),
                            "gradient_boosting": round(100 * float(s.gb_prob), 1)},
        "rules_fired": fired, "top_reasons": reasons, "customer_warning": warning,
        "customer_warning_text": f"{warning['title']}. {warning['body']} {warning['question']}" if warning else "",
        "features": {k: float(row[k]) for k in eng.bundle["feature_columns"]},
    }


def score_payment(payment: dict, customer_history: pd.DataFrame | None = None, engine: Engine | None = None,
                  confirm_cutoff: float = config.CONFIRM_CUTOFF, hold_cutoff: float = config.HOLD_CUTOFF) -> dict:
    """Score one new payment. customer_history defaults to that customer's past payments in the data."""
    try:
        eng = engine or load_engine()
        cid = str(payment.get("customer_id", "")) if isinstance(payment, dict) else ""
        history = (customer_history if customer_history is not None
                   else eng.payments[eng.payments.customer_id == cid])
        clean, err = _validate(payment, eng, history)
        if err:
            return {"ok": False, "error": err}
    except Exception as exc:  # noqa: BLE001 - input layer must never crash the app
        return {"ok": False, "error": f"Could not read payment: {exc}"}
    try:
        ts = eng.now + pd.Timedelta(hours=clean["hour"])
        new = pd.DataFrame([{**clean, "timestamp": ts, "day": config.N_DAYS + 1,
                             "login_timestamp": ts - pd.Timedelta(seconds=clean["login_to_send_seconds"])}])
        both = pd.concat([history, new], ignore_index=True)
        both["timestamp"] = pd.to_datetime(both.timestamp)
        both["login_timestamp"] = pd.to_datetime(both.login_timestamp)
        beh = behavioral_features(both, eng.customers, eng.payees, eng.seg_stats).iloc[[-1]]
        graph = eng.graph.query_payment(day_number(ts), clean["customer_id"], clean["payee_id"], clean["device_id"])
        X = beh.assign(amount=clean["amount"], **graph).reset_index(drop=True)
        result = score_features(X, eng, confirm_cutoff, hold_cutoff)
        cust = eng.customers.set_index("customer_id").loc[clean["customer_id"]]
        result["payment"] = clean
        result["evidence_packet"] = explain.evidence_packet(clean, X.iloc[0], result, customer_stats(history, cust))
        return result
    except Exception as exc:  # noqa: BLE001 - fail safe: unscorable payments go to a human
        return {"ok": True, "score": 100.0, "tier": "HOLD", "hard_override": True, "detector_scores": {},
                "rules_fired": [], "customer_warning": None, "customer_warning_text": "",
                "top_reasons": [{"code": "ERROR", "text": f"Could not score ({exc}); held for human review",
                                 "source": "system"}], "features": {}, "payment": clean, "evidence_packet": {}}


def case_for_existing(payment_id: str, features: pd.DataFrame, engine: Engine | None = None,
                      confirm_cutoff: float = config.CONFIRM_CUTOFF, hold_cutoff: float = config.HOLD_CUTOFF) -> dict:
    """Rebuild the scoring result for a historical payment (analyst queue), from the saved features.

    Takes the same cutoffs as the queue, so a case opened from the queue shows the tier it was queued under.
    """
    eng = engine or load_engine()
    X = features[features.payment_id == payment_id].reset_index(drop=True)
    p = eng.payments[eng.payments.payment_id == payment_id].iloc[0]
    result = score_features(X, eng, confirm_cutoff, hold_cutoff)
    history = eng.payments[(eng.payments.customer_id == p.customer_id) & (eng.payments.timestamp < p.timestamp)]
    cust = eng.customers.set_index("customer_id").loc[p.customer_id]
    payment = p.to_dict()
    result["payment"] = payment
    result["evidence_packet"] = explain.evidence_packet(payment, X.iloc[0], result, customer_stats(history, cust))
    return result
