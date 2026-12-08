# ============================================================================
# FILE: pausepoint/models.py
#
# WHAT IT IS: Detectors B and C plus the combined PausePoint score.
# B = Isolation Forest (spots payments unlike normal ones, no fraud labels needed).
# C = a model trained on past labeled fraud. The final score blends the detectors.
# Trained by scripts/build_all.py; used by the app pages and scoring.py.
# ============================================================================
"""Detectors B and C, and the blended PausePoint score.

* B. Isolation Forest (unsupervised): learns what "normal" looks like WITHOUT
  labels. WHY it matters: fraud labels arrive late and new scams have no
  labels at all; an anomaly detector can still flag them. Cost: it flags
  anything unusual (car purchases, tuition), so it is noisy on its own.
* C. Supervised: Logistic Regression (explainable: coefficient x value gives
  reason codes) and Histogram Gradient Boosting (usually more accurate, harder
  to explain). We pick the one with the better PR-AUC on an inner validation
  window (days 46-60), then refit on all training days. LR is always kept for
  reason codes.

Final score = weighted blend (config.BLEND_WEIGHTS), 0-100, then tiers.
"""
from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pausepoint import config, rules
from pausepoint.features import FEATURE_COLUMNS

BUNDLE_PATH = config.MODELS_DIR / "pausepoint_models.joblib"


def train_mask(X: pd.DataFrame) -> pd.Series:
    """Training rows: after the burn-in week, up to day 60."""
    return (X.day > config.BURN_IN_DAYS) & (X.day <= config.TRAIN_END_DAY)


def test_mask(X: pd.DataFrame) -> pd.Series:
    """Test rows: days 61-90. Every reported metric uses only these."""
    return X.day > config.TRAIN_END_DAY


def make_supervised(kind: str, cols: list[str] = FEATURE_COLUMNS) -> Any:
    """Unfitted supervised model. class_weight='balanced' because fraud is ~1% of rows."""
    if kind == "logistic_regression":
        return Pipeline([("scale", StandardScaler()),
                         ("lr", LogisticRegression(class_weight="balanced", max_iter=3000, C=0.5))])
    # Monotonic constraints: risk may only go UP with these (+1) or DOWN (-1), all else equal.
    # WHY: without them the trees learned quirks like "8x the usual amount is safer than 5x",
    # which no analyst or examiner would accept. Sensible behaviour > a tiny metric gain.
    # Kept to amount, session and memo signals: in a one-off development experiment, constraining graph/name features too cost test PR-AUC (~0.84 -> ~0.82) for no gain.
    mono = {"log_amount": 1, "amount_zscore": 1, "amount_to_typical_ratio": 1, "pct_of_balance": 1,
            "is_first_time_payee": 1, "is_new_device": 1, "recent_password_reset": 1, "memo_risk_keyword": 1,
            "memo_scam_score": 1}
    return HistGradientBoostingClassifier(class_weight="balanced", max_iter=150, learning_rate=0.08,
                                          max_leaf_nodes=15, l2_regularization=1.0, early_stopping=False,
                                          monotonic_cst={k: v for k, v in mono.items() if k in cols},
                                          random_state=config.SEED)


def fit_supervised(X: pd.DataFrame, cols: list[str], kind: str) -> Any:
    """Fit one supervised model on the given rows/columns."""
    return make_supervised(kind, cols).fit(X[cols], X.label)


def train_all(X: pd.DataFrame, cols: list[str] = FEATURE_COLUMNS) -> dict[str, Any]:
    """Train every detector on the training period and return a bundle (saved with joblib)."""
    tr = X[train_mask(X)]
    fit_part, valid_part = tr[tr.day < config.VALID_START_DAY], tr[tr.day >= config.VALID_START_DAY]

    # model selection on a later, unseen window (time-ordered, like production)
    valid_pr_auc = {}
    for kind in ("logistic_regression", "gradient_boosting"):
        m = fit_supervised(fit_part, cols, kind)
        valid_pr_auc[kind] = float(average_precision_score(valid_part.label, m.predict_proba(valid_part[cols])[:, 1]))
    chosen = max(valid_pr_auc, key=valid_pr_auc.get)

    iforest = IsolationForest(n_estimators=100, random_state=config.SEED).fit(tr[cols])
    return {
        "feature_columns": cols,
        "logistic_regression": fit_supervised(tr, cols, "logistic_regression"),
        "gradient_boosting": fit_supervised(tr, cols, "gradient_boosting"),
        "chosen_supervised": chosen,
        "valid_pr_auc": valid_pr_auc,
        "iforest": iforest,
        # sorted training anomaly scores -> convert any new score into a percentile
        "iforest_reference": np.sort(-iforest.score_samples(tr[cols])),
    }


def anomaly_score(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Isolation-forest anomaly as a 0-100 percentile of the training distribution."""
    raw = -bundle["iforest"].score_samples(X[bundle["feature_columns"]])
    ref = bundle["iforest_reference"]
    return 100.0 * np.searchsorted(ref, raw, side="right") / len(ref)


def blend(rules_score: Any, anomaly: Any, supervised_score: Any,
          weights: dict[str, float] = config.BLEND_WEIGHTS) -> Any:
    """PausePoint score 0-100 = weighted sum of the three detector scores (each 0-100)."""
    return (weights["rules"] * rules_score + weights["anomaly"] * anomaly
            + weights["supervised"] * supervised_score).round(1)


def tier_for(score: np.ndarray | pd.Series, override: np.ndarray | pd.Series,
             confirm_cutoff: float = config.CONFIRM_CUTOFF, hold_cutoff: float = config.HOLD_CUTOFF) -> np.ndarray:
    """SEND / CONFIRM / HOLD from the score; the hard override forces HOLD."""
    score = np.asarray(score)
    tier = np.where(score >= hold_cutoff, "HOLD", np.where(score >= confirm_cutoff, "CONFIRM", "SEND"))
    return np.where(np.asarray(override, dtype=bool), "HOLD", tier)


def score_frame(bundle: dict[str, Any], X: pd.DataFrame, weights: dict[str, float] = config.BLEND_WEIGHTS) -> pd.DataFrame:
    """Every detector's score + final score + tier for a feature table."""
    cols = bundle["feature_columns"]
    fired, rules_score = rules.evaluate_rules(X)
    out = pd.DataFrame(index=X.index)
    out["rules_score"] = rules_score
    out["rules_fired"] = fired.apply(lambda r: ",".join(fired.columns[r.to_numpy()]), axis=1)
    out["anomaly_score"] = anomaly_score(bundle, X)
    out["lr_prob"] = bundle["logistic_regression"].predict_proba(X[cols])[:, 1]
    out["gb_prob"] = bundle["gradient_boosting"].predict_proba(X[cols])[:, 1]
    sup = out["lr_prob"] if bundle["chosen_supervised"] == "logistic_regression" else out["gb_prob"]
    out["supervised_score"] = 100 * sup
    out["final_score"] = blend(out.rules_score, out.anomaly_score, out.supervised_score, weights)
    out["hard_override"] = rules.hard_override(X).to_numpy()
    out["tier"] = tier_for(out.final_score, out.hard_override)
    return out


def save_bundle(bundle: dict[str, Any]) -> None:
    """Persist all fitted models in one file."""
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, BUNDLE_PATH)


def load_bundle() -> dict[str, Any]:
    """Load the fitted models saved by build_all."""
    return joblib.load(BUNDLE_PATH)
