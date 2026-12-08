# ============================================================================
# FILE: tests/test_memo_model.py
#
# WHAT IT IS: Automated test (run with `pytest`).
# Checks the memo model: scam wording scores high, everyday memos score low, blank memos
# score zero.
# ============================================================================
"""The memo model: scam wording scores high, everyday memos low, blanks zero, and it reaches the features."""
from __future__ import annotations

import pandas as pd

from pausepoint import features, memo_model


def test_scam_memos_score_above_everyday_memos():
    # none of these are in the training examples: the model must generalize from letter chunks
    scam = ["Scam!!", "scammer", "giftcards", "bitcoins", "IRS verification", "crypto platform fees"]
    everyday = ["thanks!", "groceries", "first month rent", "concert tix", "repair", "tuition"]
    s, e = memo_model.scam_score(scam), memo_model.scam_score(everyday)
    assert s.min() > 0.6, dict(zip(scam, s))
    assert e.max() < 0.4, dict(zip(everyday, e))


def test_blank_memo_scores_zero_and_output_matches_input():
    out = memo_model.scam_score(["", None, "   ", "scam", float("nan")])
    assert len(out) == 5
    assert out[0] == out[1] == out[2] == out[4] == 0.0
    assert 0.0 < out[3] <= 1.0


def test_memo_score_is_a_model_feature():
    assert "memo_scam_score" in features.FEATURE_COLUMNS
    memos = pd.Series(["this is a scam", "lunch"])
    a, b = memo_model.scam_score(memos)
    assert a > b
