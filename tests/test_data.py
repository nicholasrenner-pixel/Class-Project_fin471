# ============================================================================
# FILE: tests/test_data.py
#
# WHAT IT IS: Automated test (run with `pytest`).
# Checks the fake data: same seed gives the same data, the fraud rate is realistic, and
# every fraud scenario shows up.
# ============================================================================
"""Synthetic data sanity: reproducible, realistic fraud rate, every scenario where it should be."""
import pandas as pd
import pytest

from pausepoint import config, generate

FRAUD = ["account_takeover", "romance_investment_scam", "impersonation_scam", "mule_ring"]
LOOKALIKES = list(config.N_LOOKALIKES)


@pytest.fixture(scope="module")
def tables():
    return generate.generate(config.SEED)


def test_same_seed_same_data(tables):
    again = generate.generate(config.SEED)
    pd.testing.assert_frame_equal(tables["payments"], again["payments"])


def test_fraud_rate_in_target_range(tables):
    rate = tables["payments"].label.mean()
    assert 0.010 <= rate <= 0.015, rate


def test_every_scenario_in_both_periods_and_drift_only_in_test(tables):
    p = tables["payments"]
    test = p.day > config.TRAIN_END_DAY
    for s in FRAUD + LOOKALIKES:
        assert (p[~test].scenario_type == s).any(), f"{s} missing from training period"
        assert (p[test].scenario_type == s).any(), f"{s} missing from test period"
    drift = p.scenario_type == "marketplace_overpayment_scam"
    assert drift.any() and (p[drift].day > config.TRAIN_END_DAY).all()


def test_labels_match_scenarios(tables):
    p = tables["payments"]
    assert (p[p.scenario_type.isin(FRAUD)].label == 1).all()
    assert (p[p.scenario_type.isin(LOOKALIKES + ["normal"])].label == 0).all()
    assert (p.fraud_reported_at.notna() == (p.label == 1)).all()
    assert (p[p.label == 1].fraud_reported_at > p[p.label == 1].timestamp).all()


def test_balances_never_negative(tables):
    p = tables["payments"]
    assert (p.balance_before >= p.amount).all()
