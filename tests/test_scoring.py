# ============================================================================
# FILE: tests/test_scoring.py
#
# WHAT IT IS: Automated test (run with `pytest`; needs build_all first).
# Checks that scoring one payment is fast, gives sensible decisions, and never crashes
# on bad input.
# ============================================================================
"""score_payment must be fast, sensible, and never crash. Needs `python -m scripts.build_all` run first."""
import pytest

from pausepoint import config, scoring

pytestmark = pytest.mark.skipif(not (config.MODELS_DIR / "pausepoint_models.joblib").exists(),
                                reason="run python -m scripts.build_all first")


@pytest.fixture(scope="module")
def eng():
    return scoring.load_engine()


@pytest.fixture(scope="module")
def customer(eng):
    return eng.customers[eng.customers.segment == "personal"].iloc[0]


def test_normal_payment_to_usual_payee_is_sent(eng, customer):
    hist = eng.payments[eng.payments.customer_id == customer.customer_id]
    usual = hist[hist.label == 0].iloc[-1]
    r = scoring.score_payment({"customer_id": customer.customer_id, "payee_id": usual.payee_id,
                               "payee_name_entered": usual.payee_name_entered, "amount": float(usual.amount),
                               "hour": 14}, engine=eng)
    assert r["ok"] and r["tier"] == "SEND", r


def test_account_takeover_is_held(eng, customer):
    r = scoring.score_payment({"customer_id": customer.customer_id, "payee_registered_name": "Quick Cash Holdings",
                               "payee_name_entered": "Quick Cash Holdings", "payee_account_age_days": 12,
                               "amount": 2500, "balance_before": 3000, "is_new_device": True,
                               "recent_password_reset": True, "login_to_send_seconds": 30, "hour": 3}, engine=eng)
    assert r["ok"] and r["tier"] == "HOLD" and r["hard_override"]
    assert r["top_reasons"] and "R4" in r["rules_fired"]


@pytest.mark.parametrize("bad", [
    None, "not a dict", {}, {"customer_id": "NOPE", "amount": 10},
    {"customer_id": "C0000", "amount": -5}, {"customer_id": "C0000", "amount": "abc"},
    {"customer_id": "C0000", "amount": float("nan")}, {"customer_id": "C0000", "amount": 1e12},
    {"customer_id": "C0000", "amount": 50, "hour": "noon"},
])
def test_bad_input_returns_error_not_exception(eng, bad):
    r = scoring.score_payment(bad, engine=eng)
    assert r["ok"] is False and r["error"]


def test_scoring_is_fast_enough_for_instant_payments(eng, customer):
    """Instant rails settle in seconds; pre-send scoring must take well under one second."""
    import time
    t0 = time.perf_counter()
    for _ in range(5):
        scoring.score_payment({"customer_id": customer.customer_id, "payee_registered_name": "Ann Lee",
                               "amount": 100}, engine=eng)
    assert (time.perf_counter() - t0) / 5 < 1.0


def test_scoring_crash_fails_safe_to_hold(eng, customer, monkeypatch):
    """If anything breaks mid-scoring, the payment goes to a human, never straight through."""
    def boom(*a, **k):
        raise RuntimeError("feature store down")
    monkeypatch.setattr(scoring, "behavioral_features", boom)
    r = scoring.score_payment({"customer_id": customer.customer_id, "payee_registered_name": "Ann Lee",
                               "amount": 100}, engine=eng)
    assert r["ok"] and r["tier"] == "HOLD" and r["top_reasons"][0]["code"] == "ERROR"


def test_insufficient_funds_rejected(eng, customer):
    r = scoring.score_payment({"customer_id": customer.customer_id, "payee_registered_name": "X Y",
                               "amount": 5000, "balance_before": 100}, engine=eng)
    assert r["ok"] is False and "Insufficient" in r["error"]


def test_entered_zero_balance_is_a_real_zero(eng, customer):
    """$0 typed in the form means $0, not 'missing, use the customer's history'."""
    r = scoring.score_payment({"customer_id": customer.customer_id, "payee_registered_name": "X Y",
                               "amount": 10, "balance_before": 0}, engine=eng)
    assert r["ok"] is False and "Insufficient" in r["error"]


def test_historical_case_uses_the_queue_cutoffs(eng):
    """A case opened from the analyst queue must show the tier it was queued under, not the default one."""
    import pandas as pd
    S = pd.read_parquet(config.DATA_DIR / "scored.parquet")
    mid = S[(S.final_score >= 50) & (S.final_score < config.HOLD_CUTOFF) & ~S.hard_override].iloc[0]
    F = pd.read_parquet(config.DATA_DIR / "features.parquet")
    assert scoring.case_for_existing(mid.payment_id, F, eng)["tier"] == "CONFIRM"  # defaults 40 / 75
    assert scoring.case_for_existing(mid.payment_id, F, eng, 40, 50)["tier"] == "HOLD"


def test_evidence_packet_has_no_age_band(eng, customer):
    r = scoring.score_payment({"customer_id": customer.customer_id, "payee_registered_name": "Ann Lee",
                               "amount": 100}, engine=eng)
    assert r["ok"] and "age_band" not in r["evidence_packet"]
