# ============================================================================
# FILE: tests/test_features.py
#
# WHAT IT IS: Automated test (run with `pytest`).
# Proves on a tiny hand-made example that features never peek at future payments.
# ============================================================================
"""No-future-leakage proof on a tiny hand-made example, plus the age_band guard."""
import pandas as pd
import pytest

from pausepoint import features as f

T0 = pd.Timestamp("2026-09-10 10:00")
SEG = {"personal": {"log_mean": 4.5, "log_std": 1.0, "amt_mean": 100.0}}


def _tables():
    customers = pd.DataFrame({
        "customer_id": ["A", "B"], "segment": ["personal", "personal"], "age_band": ["18-34", "65+"],
        "account_age_days": [400, 900], "usual_payees": [["P1"], ["P1"]],
    })
    payees = pd.DataFrame({"payee_id": ["P1", "M"], "payee_name": ["Ann Olson", "Joe Mule"],
                           "payee_type": ["individual", "mule"], "opened_day": [-500.0, 5.0]})

    def pay(pid, mins, cust, payee, amt, dev="d1"):
        ts = T0 + pd.Timedelta(minutes=mins)
        return {"payment_id": pid, "timestamp": ts, "day": 10, "customer_id": cust, "payee_id": payee,
                "amount": amt, "memo": "", "device_id": dev, "is_new_device": False,
                "login_timestamp": ts - pd.Timedelta(seconds=120), "recent_password_reset": False,
                "balance_before": 1000.0, "payee_name_entered": "Joe Mule" if payee == "M" else "Ann Olson",
                "label": int(payee == "M"), "scenario_type": "x", "event_id": "", "fraud_reported_at": pd.NaT}

    payments = pd.DataFrame([
        pay("p1", 0, "A", "P1", 50), pay("p2", 10, "A", "M", 200), pay("p3", 20, "A", "M", 300),
        pay("p4", 30, "B", "M", 400, dev="d1"),
    ])
    transfers = pd.DataFrame({"timestamp": [T0 + pd.Timedelta(minutes=25)], "sender_id": ["M"],
                              "receiver_id": ["HUB"], "amount": [450.0]})
    return customers, payees, payments, transfers


def _features(customers, payees, payments, transfers):
    beh = f.behavioral_features(payments, customers, payees, SEG)
    graph, _ = f.run_graph(payments, transfers)
    return pd.concat([payments[["payment_id"]], beh], axis=1).join(graph, on="payment_id").set_index("payment_id")


def test_hand_computed_values():
    X = _features(*_tables())
    # p3: A's 2 earlier payments are in the last hour; M is a new payee (first payment was p2)
    assert X.loc["p3", "velocity_count_1h"] == 2
    assert X.loc["p3", "velocity_sum_1h"] == 250
    assert X.loc["p2", "is_first_time_payee"] == 1 and X.loc["p3", "is_first_time_payee"] == 0
    assert X.loc["p1", "is_first_time_payee"] == 0          # P1 is a usual payee
    assert X.loc["p3", "escalation_flag"] == 1               # 300 > 200 to the same new payee
    # p4: M was paid by A only (p2, p3) before -> in-degree 1; M forwarded 450 of 500 within 24h
    assert X.loc["p4", "payee_in_degree_7d"] == 1
    assert X.loc["p4", "payee_pass_through_ratio"] == pytest.approx(0.9)
    assert X.loc["p4", "shared_device_across_customers"] == 1  # A used d1 earlier
    # p2: nothing was known about M before p2
    assert X.loc["p2", "payee_in_degree_7d"] == 0 and X.loc["p2", "payee_pass_through_ratio"] == 0


def test_future_payments_do_not_change_past_features():
    customers, payees, payments, transfers = _tables()
    before = _features(customers, payees, payments, transfers)
    future = payments.iloc[[-1]].copy()
    future["payment_id"], future["amount"] = "p5", 99_999.0
    future["timestamp"] = future["timestamp"] + pd.Timedelta(minutes=5)
    future["login_timestamp"] = future["timestamp"] - pd.Timedelta(seconds=10)
    more_transfers = pd.concat([transfers, pd.DataFrame({
        "timestamp": [T0 + pd.Timedelta(hours=2)], "sender_id": ["M"], "receiver_id": ["HUB"], "amount": [5000.0]})])
    after = _features(customers, payees, pd.concat([payments, future], ignore_index=True), more_transfers)
    pd.testing.assert_frame_equal(before, after.loc[before.index], check_dtype=False)


def test_same_timestamp_payments_cannot_see_each_other():
    customers, payees, payments, transfers = _tables()
    payments.loc[3, "timestamp"] = payments.loc[2, "timestamp"]  # p4 at the same second as p3
    X = _features(customers, payees, payments, transfers.iloc[0:0])
    assert X.loc["p4", "payee_in_degree_7d"] == 1  # sees p2 only, not p3


def test_graph_queries_do_not_change_state():
    """The live engine is shared; a late query must not hide history from an earlier-time query."""
    _, _, payments, transfers = _tables()
    _, state = f.run_graph(payments, transfers, collect=False)
    t_early = f.day_number(T0 + pd.Timedelta(days=6))
    before = state.query_payment(t_early, "B", "M", "d9")
    state.query_payment(t_early + 3, "B", "M", "d9")        # a later query (outside the 7-day window)
    assert state.query_payment(t_early, "B", "M", "d9") == before
    assert before["payee_in_degree_7d"] == 2


def test_age_band_is_never_a_model_feature():
    assert "age_band" not in f.FEATURE_COLUMNS
    assert not any("age" in c and "band" in c for c in f.FEATURE_COLUMNS)
