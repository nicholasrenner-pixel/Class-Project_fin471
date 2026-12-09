# ============================================================================
# FILE: tests/test_app.py
#
# WHAT IT IS: Automated test (run with `pytest`; needs build_all first).
# Checks that the Overview charts' numbers add up, and that every page of the app
# opens without an error (Streamlit's AppTest runs the pages without a browser).
# ============================================================================
"""The Overview's daily numbers add up, and every page runs. Needs `python -m scripts.build_all` run first."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from pausepoint import config, evaluate, models

pytestmark = pytest.mark.skipif(not (config.MODELS_DIR / "pausepoint_models.joblib").exists(),
                                reason="run python -m scripts.build_all first")

PAGES = ["home", "send_payment", "analyst_queue", "network_explorer", "model_validation", "cost_thresholds",
         "governance", "audit_log", "downloads"]


def test_daily_outcomes_add_up_to_the_test_period():
    S = pd.read_parquet(config.DATA_DIR / "scored.parquet")
    T = S[S.day > config.TRAIN_END_DAY]
    daily = evaluate.daily_outcomes(S, 40, 75)
    tier = models.tier_for(T.final_score, T.hard_override, 40, 75)
    assert len(daily) == config.N_DAYS - config.TRAIN_END_DAY  # one row per test day
    assert daily.CONFIRM.sum() == (tier == "CONFIRM").sum() and daily.HOLD.sum() == (tier == "HOLD").sum()
    fraud_dollars = T.amount[T.label == 1].sum()
    assert daily[["Held", "Warned", "Slipped through"]].to_numpy().sum() == pytest.approx(fraud_dollars)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_opens_without_an_error(page):
    at = AppTest.from_file("../app.py", default_timeout=90).run()
    at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, at.exception
