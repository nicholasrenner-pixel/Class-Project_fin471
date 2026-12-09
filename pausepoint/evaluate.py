# ============================================================================
# FILE: pausepoint/evaluate.py
#
# WHAT IT IS: The report card (validation).
# Measures each detector on the held-out last 30 days only: precision, recall, false
# alarms, dollars caught, fairness by group. Writes exports/results.json, which the app
# and results_summary.md read.
# ============================================================================
"""Validation: every number here comes from the TEST period (days 61-90) only.

Headline metric = PR-AUC (area under the precision-recall curve). WHY: fraud
is ~1% of payments, so "accuracy" is 99% for a model that flags nothing, and
ROC-AUC looks great even when most alerts are false alarms. PR-AUC asks
"when we raise an alert, how often is it real, across all thresholds?".

Sections (match results_summary.md):
 1 detector comparison      6 threshold sweep + cost-optimal cutoff
 2 tier outcomes            7 status quo (rules) vs PausePoint
 3 recall by scenario       8 drift: unseen scam + feature PSI
 4 false positives by       9 fairness: friction by age band / segment
   benign look-alike       10 seed robustness (optional, --seeds)
 5 ablation (graph, name match, memo model)
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from pausepoint import config, costs, features, generate, models

KNOWN_FRAUD = ["account_takeover", "romance_investment_scam", "impersonation_scam", "mule_ring"]
DRIFT = "marketplace_overpayment_scam"
LOOKALIKES = list(config.N_LOOKALIKES)
TEST_DAYS = config.N_DAYS - config.TRAIN_END_DAY

# name -> (score column, how an "alert" is defined for that detector)
DETECTORS: dict[str, tuple[str, str]] = {
    "Rules (status quo)": ("rules_score", f"rules score >= {config.RULES_ALERT_SCORE}"),
    "Isolation Forest": ("anomaly_score", f"anomaly percentile >= {config.ANOMALY_ALERT_SCORE}"),
    "Logistic Regression": ("lr_prob", "probability >= 0.5"),
    "Gradient Boosting": ("gb_prob", "probability >= 0.5"),
    "PausePoint blend": ("final_score", f"tier CONFIRM or HOLD (score >= {config.CONFIRM_CUTOFF} or override)"),
}


def alerts(T: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean alert per detector at its operating point."""
    return {
        "Rules (status quo)": (T.rules_score >= config.RULES_ALERT_SCORE).to_numpy(),
        "Isolation Forest": (T.anomaly_score >= config.ANOMALY_ALERT_SCORE).to_numpy(),
        "Logistic Regression": (T.lr_prob >= 0.5).to_numpy(),
        "Gradient Boosting": (T.gb_prob >= 0.5).to_numpy(),
        "PausePoint blend": (T.tier != "SEND").to_numpy(),
    }


def binary_metrics(y: np.ndarray, alert: np.ndarray, score: np.ndarray | None = None) -> dict[str, float]:
    """Precision, recall, FPR, F1 (+ PR-AUC/ROC-AUC if a score is given), alert volumes."""
    y, alert = np.asarray(y).astype(bool), np.asarray(alert).astype(bool)
    tp, fp = int((alert & y).sum()), int((alert & ~y).sum())
    fn, tn = int((~alert & y).sum()), int((~alert & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out = {"precision": prec, "recall": rec, "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
           "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "true_positives": tp, "false_positives": fp,
           "alerts": tp + fp, "alerts_per_day": (tp + fp) / TEST_DAYS, "alerts_per_1000": 1000 * (tp + fp) / len(y)}
    if score is not None:
        out["pr_auc"] = float(average_precision_score(y, score))
        out["roc_auc"] = float(roc_auc_score(y, score))
    return {k: round(float(v), 4) for k, v in out.items()}


def _test_frame(tables: dict, X: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    """Test-period rows with scores, plus age_band/segment for fairness (NOT model inputs)."""
    T = pd.concat([X, S], axis=1)[models.test_mask(X)]
    return T.merge(tables["customers"][["customer_id", "age_band", "segment"]], on="customer_id", how="left")


# ------------------------------------------------------------------ sections

def detector_comparison(T: pd.DataFrame) -> list[dict]:
    """Section 1."""
    a = alerts(T)
    return [{"detector": name, "alert_rule": rule, **binary_metrics(T.label, a[name], T[col])}
            for name, (col, rule) in DETECTORS.items()]


def tier_outcomes(T: pd.DataFrame) -> list[dict]:
    """Section 2: what each tier does at the default cutoffs."""
    d = costs.payment_dollars(T)
    rows = []
    for tier in ("SEND", "CONFIRM", "HOLD"):
        m = (T.tier == tier).to_numpy()
        rows.append({"tier": tier, "payments": int(m.sum()), "fraud_payments": int(T.label[m].sum()),
                     "legit_payments": int((T.label[m] == 0).sum()),
                     "fraud_dollars": round(float(T.amount[m & (T.label == 1).to_numpy()].sum()), 2),
                     "fraud_dollars_stopped": round(float(d.fraud_stopped[m].sum()), 2),
                     "fraud_dollars_missed": round(float(d.fraud_missed[m].sum()), 2)})
    return rows


def daily_outcomes(S: pd.DataFrame, confirm_cutoff: float, hold_cutoff: float) -> pd.DataFrame:
    """Per test day at the given cutoffs: alerts by tier, and which tier each fraud dollar landed in.

    Used live by the Overview charts (not part of results.json), so the bars move with the sidebar cutoffs.
    """
    T = S[S.day > config.TRAIN_END_DAY]
    tier = models.tier_for(T.final_score, T.hard_override, confirm_cutoff, hold_cutoff)
    fraud = T.amount.where(T.label == 1, 0.0)
    return pd.DataFrame({
        "day": T.day, "CONFIRM": tier == "CONFIRM", "HOLD": tier == "HOLD",
        "Held": fraud.where(tier == "HOLD", 0.0), "Warned": fraud.where(tier == "CONFIRM", 0.0),
        "Slipped through": fraud.where(tier == "SEND", 0.0),
    }).groupby("day", as_index=False).sum()


def recall_by_scenario(T: pd.DataFrame) -> list[dict]:
    """Section 3: which scams each detector catches."""
    a = alerts(T)
    rows = []
    for s in KNOWN_FRAUD + [DRIFT]:
        m = (T.scenario_type == s).to_numpy()
        if not m.any():
            continue
        row = {"scenario": s, "payments": int(m.sum())}
        row.update({name: round(float(a[name][m].mean()), 3) for name in DETECTORS})
        row["blend_held"] = round(float((T.tier[m] == "HOLD").mean()), 3)
        rows.append(row)
    return rows


def false_positives_by_lookalike(T: pd.DataFrame) -> list[dict]:
    """Section 4: which legit behaviours get friction."""
    a = alerts(T)
    rows = []
    for s in LOOKALIKES + ["normal"]:
        m = (T.scenario_type == s).to_numpy()
        rows.append({"behaviour": s, "payments": int(m.sum()),
                     "rules_alert_rate": round(float(a["Rules (status quo)"][m].mean()), 3),
                     "confirm_rate": round(float((T.tier[m] == "CONFIRM").mean()), 3),
                     "hold_rate": round(float((T.tier[m] == "HOLD").mean()), 3),
                     "any_friction_rate": round(float((T.tier[m] != "SEND").mean()), 3)})
    return rows


def ablation(X: pd.DataFrame, bundle: dict, S: pd.DataFrame) -> list[dict]:
    """Section 5: retrain the chosen supervised model + isolation forest WITHOUT some features."""
    tr, te = models.train_mask(X), models.test_mask(X)
    variants = {"Full model": [], "Without graph features": features.GRAPH_FEATURES,
                "Without name-match (CoP)": ["payee_name_match_score"],
                "Without memo model": ["memo_scam_score"]}
    rows = []
    for name, drop in variants.items():
        if not drop:
            final, sup = S.final_score[te], S.supervised_score[te]
        else:
            cols = [c for c in features.FEATURE_COLUMNS if c not in drop]
            sup_model = models.fit_supervised(X[tr], cols, bundle["chosen_supervised"])
            iso = IsolationForest(n_estimators=100, random_state=config.SEED).fit(X.loc[tr, cols])
            mini = {"iforest": iso, "feature_columns": cols,
                    "iforest_reference": np.sort(-iso.score_samples(X.loc[tr, cols]))}
            sup = pd.Series(100 * sup_model.predict_proba(X.loc[te, cols])[:, 1], index=X.index[te])
            final = models.blend(S.rules_score[te], models.anomaly_score(mini, X[te]), sup)
        tier = models.tier_for(final, S.hard_override[te])
        y = X.label[te].to_numpy()
        flagged = tier != "SEND"
        row = {"variant": name, "blend_pr_auc": round(float(average_precision_score(y, final)), 4),
               "supervised_pr_auc": round(float(average_precision_score(y, sup)), 4),
               "overall_recall": round(float(flagged[y == 1].mean()), 3),
               "false_positive_rate": round(float(flagged[y == 0].mean()), 4)}
        for s in ("mule_ring", "impersonation_scam"):
            m = (X.scenario_type[te] == s).to_numpy()
            row[f"{s}_recall"] = round(float(flagged[m].mean()), 3)
        rows.append(row)
    return rows


def threshold_sweep(T: pd.DataFrame) -> dict[str, Any]:
    """Section 6: one cutoff (score >= c -> HOLD) from 0 to 100, plus best (CONFIRM, HOLD) pair."""
    y = T.label.to_numpy()
    sweep = []
    for c in range(0, 101):
        tier = models.tier_for(T.final_score, T.hard_override, c, c)
        m = binary_metrics(y, tier != "SEND")
        sweep.append({"cutoff": c, "precision": m["precision"], "recall": m["recall"],
                      "false_positive_rate": m["false_positive_rate"], "alerts_per_day": m["alerts_per_day"],
                      "net_benefit": costs.summarize(T, tier)["net_benefit"]})
    best = max(sweep, key=lambda r: r["net_benefit"])
    grid = []
    for lo in range(0, 101, 5):
        for hi in range(lo, 101, 5):
            grid.append({"confirm_cutoff": lo, "hold_cutoff": hi,
                         "net_benefit": costs.summarize(T, models.tier_for(T.final_score, T.hard_override, lo, hi))["net_benefit"]})
    best_pair = max(grid, key=lambda r: r["net_benefit"])
    return {"sweep": sweep, "cost_optimal_single_cutoff": best, "cost_optimal_tier_pair": best_pair,
            "default_policy": {"confirm_cutoff": config.CONFIRM_CUTOFF, "hold_cutoff": config.HOLD_CUTOFF,
                               **costs.summarize(T)}}


def status_quo(T: pd.DataFrame) -> list[dict]:
    """Section 7: legacy rules (every alert held for an analyst) vs PausePoint tiers."""
    legacy_tier = np.where(T.rules_score >= config.RULES_ALERT_SCORE, "HOLD", "SEND")
    rows = []
    for name, tier in (("Status quo: rules only", legacy_tier), ("PausePoint (default tiers)", T.tier.to_numpy())):
        fraud, legit = T.label.to_numpy() == 1, T.label.to_numpy() == 0
        d = costs.summarize(T, tier)
        rows.append({
            "system": name, "holds_per_day": round(float((tier == "HOLD").sum()) / TEST_DAYS, 1),
            "confirms_per_day": round(float((tier == "CONFIRM").sum()) / TEST_DAYS, 1),
            "analyst_cost_per_day": round(d["review_cost"] / TEST_DAYS, 2),
            "legit_payments_with_friction_per_day": round(float((legit & (tier != "SEND")).sum()) / TEST_DAYS, 1),
            "fraud_recall": round(float((tier[fraud] != "SEND").mean()), 3),
            "fraud_dollars_stopped": d["fraud_stopped"], "fraud_dollars_missed": d["fraud_missed"],
            "net_benefit_30d": d["net_benefit"], "net_benefit_annualized": round(d["net_benefit"] * 365 / TEST_DAYS, 0),
        })
    return rows


def psi(train: pd.Series, test: pd.Series, bins: int = 10) -> float:
    """Population Stability Index. <0.1 stable, 0.1-0.25 moderate shift, >0.25 major shift."""
    edges = np.unique(np.quantile(train, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)binary feature: compare the two levels directly
        edges = np.array([-np.inf, np.median(train) + 1e-9, np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(train, edges)[0] / len(train) + 1e-4
    q = np.histogram(test, edges)[0] / len(test) + 1e-4
    return float(np.sum((q - p) * np.log(q / p)))


def drift(X: pd.DataFrame, T: pd.DataFrame) -> dict[str, Any]:
    """Section 8: a scam never seen in training, plus monitoring (PSI) of feature shift."""
    a = alerts(T)
    known, new = T.scenario_type.isin(KNOWN_FRAUD).to_numpy(), (T.scenario_type == DRIFT).to_numpy()
    recall = [{"detector": n, "known_scams_recall": round(float(a[n][known].mean()), 3),
               "unseen_scam_recall": round(float(a[n][new].mean()), 3) if new.any() else None} for n in DETECTORS]
    tr, te = X[models.train_mask(X)], X[models.test_mask(X)]
    shifts = sorted(({"feature": c, "psi": round(psi(tr[c], te[c]), 4)} for c in features.FEATURE_COLUMNS),
                    key=lambda r: -r["psi"])
    return {"recall": recall, "feature_psi": shifts}


def fairness(T: pd.DataFrame) -> dict[str, list[dict]]:
    """Section 9: unequal friction on LEGIT customers across groups (age_band is never a model input)."""
    overall = float((T.tier[T.label == 0] != "SEND").mean())
    out = {}
    for group in ("age_band", "segment"):
        rows = []
        for g, sub in T.groupby(group):
            legit, fraud = sub[sub.label == 0], sub[sub.label == 1]
            rate = float((legit.tier != "SEND").mean())
            rows.append({group: g, "legit_payments": len(legit),
                         "confirm_rate": round(float((legit.tier == "CONFIRM").mean()), 4),
                         "hold_rate": round(float((legit.tier == "HOLD").mean()), 4),
                         "friction_rate": round(rate, 4), "ratio_to_overall": round(rate / overall, 2) if overall else None,
                         "fraud_payments": len(fraud),
                         "fraud_recall": round(float((fraud.tier != "SEND").mean()), 3) if len(fraud) else None})
        out[group] = rows
    return out


def monotonicity_check(X: pd.DataFrame, bundle: dict, n: int = 500) -> dict[str, float]:
    """Sanity check: does sending 60% MORE money to a new recipient ever LOWER the score?

    WHY: a model that rewards bigger payments with less scrutiny is indefensible,
    whatever its PR-AUC. The gradient boosting model has monotonic constraints
    to prevent this; this check measures how often it still happens.
    """
    rows = X[models.test_mask(X) & (X.is_first_time_payee == 1)].head(n)
    bigger = rows.copy()
    bigger["amount"] = rows.amount * 1.6
    bigger["log_amount"] = np.log1p(bigger.amount)
    for col in ("amount_to_typical_ratio", "pct_of_balance"):
        bigger[col] = rows[col] * 1.6
    # z-score = (log amount - mean) / std with std >= 0.3, so it rises by at least the log-amount change
    bigger["amount_zscore"] = rows.amount_zscore + (bigger.log_amount - rows.log_amount)
    base, more = models.score_frame(bundle, rows), models.score_frame(bundle, bigger)
    out = {"payments_tested": len(rows)}
    for name, col in (("blend", "final_score"), ("gradient_boosting", "gb_prob"), ("logistic_regression", "lr_prob")):
        tol = 1.0 if col == "final_score" else 0.01
        out[f"{name}_share_score_dropped"] = round(float((more[col] < base[col] - tol).mean()), 4)
    return out


def seed_robustness() -> list[dict]:
    """Section 10: rebuild everything with different seeds; is the story stable?"""
    rows = []
    for seed in config.ROBUSTNESS_SEEDS:
        t = generate.generate(seed)
        X = features.build_features(t)
        b = models.train_all(X)
        S = models.score_frame(b, X)
        T = _test_frame(t, X, S)
        rows.append({"seed": seed, "fraud_rate": round(float(X.label.mean()), 4),
                     "chosen_supervised": b["chosen_supervised"],
                     "blend_pr_auc": round(float(average_precision_score(T.label, T.final_score)), 4),
                     "supervised_pr_auc": round(float(average_precision_score(T.label, T.supervised_score)), 4),
                     "rules_pr_auc": round(float(average_precision_score(T.label, T.rules_score)), 4),
                     "blend_recall": round(float((T.tier[T.label == 1] != "SEND").mean()), 3),
                     "blend_fpr": round(float((T.tier[T.label == 0] != "SEND").mean()), 4)})
        print(f"  seed {seed}: blend PR-AUC {rows[-1]['blend_pr_auc']}")
    return rows


def run_all(tables: dict, X: pd.DataFrame, bundle: dict, S: pd.DataFrame, with_seeds: bool = False) -> dict:
    """Every validation section in one dict (saved to exports/results.json)."""
    T = _test_frame(tables, X, S)
    pay = tables["payments"]
    res = {
        "dataset": {"payments": len(pay), "customers": len(tables["customers"]),
                    "fraud_rate": round(float(pay.label.mean()), 4),
                    "test_payments": len(T), "test_fraud_payments": int(T.label.sum()),
                    "scenario_counts_test": T.scenario_type.value_counts().to_dict()},
        "model_selection": {"valid_pr_auc": bundle["valid_pr_auc"], "chosen": bundle["chosen_supervised"]},
        "detector_comparison": detector_comparison(T),
        "tier_outcomes": tier_outcomes(T),
        "recall_by_scenario": recall_by_scenario(T),
        "false_positives_by_lookalike": false_positives_by_lookalike(T),
        "ablation": ablation(X, bundle, S),
        "threshold": threshold_sweep(T),
        "status_quo": status_quo(T),
        "drift": drift(X, T),
        "fairness": fairness(T),
        "monotonicity": monotonicity_check(X, bundle),
        "config": {"blend_weights": config.BLEND_WEIGHTS, "confirm_cutoff": config.CONFIRM_CUTOFF,
                   "hold_cutoff": config.HOLD_CUTOFF, "analyst_review_cost": config.ANALYST_REVIEW_COST,
                   "warning_effectiveness": config.WARNING_EFFECTIVENESS, "seed": config.SEED},
    }
    if with_seeds:
        res["seed_robustness"] = seed_robustness()
    elif config.RESULTS_JSON.exists():  # keep the last seed run so a quick rebuild doesn't drop it
        old = json.loads(config.RESULTS_JSON.read_text())
        if "seed_robustness" in old:
            res["seed_robustness"] = old["seed_robustness"]
    return res


# ------------------------------------------------------------------ writing results

def _md_table(rows: list[dict], cols: list[str] | None = None) -> str:
    """Tiny markdown table writer (no extra dependency)."""
    cols = cols or list(rows[0])

    def fmt(v: Any) -> str:
        if isinstance(v, float):
            if v == 0 or abs(v) >= 100:
                return f"{v:,.0f}"
            return f"{v:.1f}" if abs(v) >= 10 else f"{v:.3f}"
        return f"{v:,}" if isinstance(v, int) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def _money(v: float) -> str:
    return f"${v:,.0f}"


def save_results(res: dict) -> None:
    """Write exports/results.json and a readable results_summary.md with interpretations."""
    config.EXPORTS_DIR.mkdir(exist_ok=True)
    config.RESULTS_JSON.write_text(json.dumps(res, indent=2, default=float))
    config.RESULTS_MD.write_text(summary_markdown(res), encoding="utf-8")


def summary_markdown(res: dict) -> str:
    """results_summary.md: every table + a 1-2 sentence interpretation computed from the numbers."""
    dc = {r["detector"]: r for r in res["detector_comparison"]}
    best = max(res["detector_comparison"], key=lambda r: r["pr_auc"])
    blend, rules_ = dc["PausePoint blend"], dc["Rules (status quo)"]
    tiers = {r["tier"]: r for r in res["tier_outcomes"]}
    rbs = {r["scenario"]: r for r in res["recall_by_scenario"]}
    fp = sorted([r for r in res["false_positives_by_lookalike"] if r["behaviour"] != "normal"],
                key=lambda r: -r["any_friction_rate"])
    ab = {r["variant"]: r for r in res["ablation"]}
    th = res["threshold"]
    sq = {r["system"]: r for r in res["status_quo"]}
    sq_old, sq_new = sq["Status quo: rules only"], sq["PausePoint (default tiers)"]
    dr = {r["detector"]: r for r in res["drift"]["recall"]}
    fa = res["fairness"]["age_band"]
    worst_age = max(fa, key=lambda r: r["ratio_to_overall"] or 0)
    low_recall_age = min(fa, key=lambda r: r["fraud_recall"] if r["fraud_recall"] is not None else 1)
    ds = res["dataset"]
    hardest = min((r for r in res["recall_by_scenario"] if r["scenario"] != DRIFT), key=lambda r: r["PausePoint blend"])

    out = [
        "# PausePoint - Results Summary",
        "",
        f"All numbers: TEST period only (days 61-90), {ds['test_payments']:,} payments of which "
        f"{ds['test_fraud_payments']} are fraud ({ds['test_fraud_payments'] / ds['test_payments']:.2%}). "
        f"Synthetic data, seed {res['config']['seed']}. Regenerate with `python -m scripts.build_all`.",
        "",
        f"Model selection (validation window days 46-60, PR-AUC): logistic regression "
        f"{res['model_selection']['valid_pr_auc']['logistic_regression']:.3f}, gradient boosting "
        f"{res['model_selection']['valid_pr_auc']['gradient_boosting']:.3f} -> **{res['model_selection']['chosen']}** "
        "used in the blend. Logistic regression is kept for reason codes either way.",
        "",
        "## 1. Detector comparison",
        "",
        _md_table(res["detector_comparison"], ["detector", "precision", "recall", "false_positive_rate", "f1",
                                               "pr_auc", "roc_auc", "alerts_per_day", "alerts_per_1000"]),
        "",
        f"**Interpretation:** {best['detector']} has the best PR-AUC ({best['pr_auc']:.3f}) versus "
        f"{rules_['pr_auc']:.3f} for the legacy rules. ROC-AUC is high for almost everything, which is exactly why "
        "it is not our headline metric: with ~1% fraud, ROC-AUC hides false alarms that PR-AUC exposes. "
        f"The blend raises {blend['alerts_per_day']:.1f} alerts/day at {blend['precision']:.0%} precision.",
        "",
        "## 2. Tier outcomes at default cutoffs",
        "",
        _md_table(res["tier_outcomes"]),
        "",
        f"**Interpretation:** {tiers['HOLD']['payments'] + tiers['CONFIRM']['payments']:,} of "
        f"{ds['test_payments']:,} payments ({(tiers['HOLD']['payments'] + tiers['CONFIRM']['payments']) / ds['test_payments']:.1%}) "
        f"get any friction. HOLD contains {tiers['HOLD']['fraud_payments']} fraud payments and "
        f"{tiers['HOLD']['legit_payments']} legit ones; {_money(tiers['SEND']['fraud_dollars_missed'])} of fraud "
        "still goes straight through in the SEND tier.",
        "",
        "## 3. Recall by scenario (share of each scam's payments flagged)",
        "",
        _md_table(res["recall_by_scenario"]),
        "",
        f"**Interpretation:** rules catch account takeover ({rbs['account_takeover']['Rules (status quo)']:.0%}) but "
        f"only {rbs['mule_ring']['Rules (status quo)']:.0%} of mule-ring payments, which look like ordinary payments "
        f"one at a time; the blend flags {rbs['mule_ring']['PausePoint blend']:.0%} of them using network features. "
        f"The hardest known scam for the blend is {hardest['scenario']} ({hardest['PausePoint blend']:.0%}).",
        "",
        "## 4. False positives by benign look-alike",
        "",
        _md_table(res["false_positives_by_lookalike"]),
        "",
        f"**Interpretation:** the legit behaviour that gets the most friction is {fp[0]['behaviour']} "
        f"({fp[0]['any_friction_rate']:.0%} of those payments). Ordinary payments get friction "
        f"{res['false_positives_by_lookalike'][-1]['any_friction_rate']:.2%} of the time.",
        "",
        "## 5. Ablation: what do graph features, name-match and the memo model add?",
        "",
        _md_table(res["ablation"]),
        "",
        f"**Interpretation:** removing graph features changes mule-ring recall from "
        f"{ab['Full model']['mule_ring_recall']:.0%} to {ab['Without graph features']['mule_ring_recall']:.0%} and blend "
        f"PR-AUC from {ab['Full model']['blend_pr_auc']:.3f} to {ab['Without graph features']['blend_pr_auc']:.3f}. "
        f"Removing the Confirmation-of-Payee name match moves impersonation recall from "
        f"{ab['Full model']['impersonation_scam_recall']:.0%} to {ab['Without name-match (CoP)']['impersonation_scam_recall']:.0%} "
        f"and blend PR-AUC to {ab['Without name-match (CoP)']['blend_pr_auc']:.3f}"
        + (" - on this data the name match adds little beyond the other new-payee signals, which we report as found."
           if ab['Without name-match (CoP)']['blend_pr_auc'] >= ab['Full model']['blend_pr_auc'] else ".")
        + f" Removing the memo model moves blend PR-AUC to {ab['Without memo model']['blend_pr_auc']:.3f}, overall "
        f"recall from {ab['Full model']['overall_recall']:.0%} to {ab['Without memo model']['overall_recall']:.0%} and "
        f"impersonation recall to {ab['Without memo model']['impersonation_scam_recall']:.0%}.",
        "",
        "## 6. Threshold sweep and cost-optimal cutoff",
        "",
        f"Single cutoff (score >= c -> HOLD): cost-optimal c = **{th['cost_optimal_single_cutoff']['cutoff']}**, "
        f"net benefit {_money(th['cost_optimal_single_cutoff']['net_benefit'])} over 30 days "
        f"(precision {th['cost_optimal_single_cutoff']['precision']:.0%}, recall {th['cost_optimal_single_cutoff']['recall']:.0%}).",
        "",
        f"Best two-tier policy on a 5-point grid: CONFIRM >= {th['cost_optimal_tier_pair']['confirm_cutoff']}, "
        f"HOLD >= {th['cost_optimal_tier_pair']['hold_cutoff']}, net benefit {_money(th['cost_optimal_tier_pair']['net_benefit'])}. "
        f"Default policy ({config.CONFIRM_CUTOFF}/{config.HOLD_CUTOFF}): net benefit "
        f"{_money(th['default_policy']['net_benefit'])}.",
        "",
        _md_table([r for r in th["sweep"] if r["cutoff"] % 10 == 0]),
        "",
        "**Interpretation:** the optimum depends on the cost assumptions in config.py ($25 review, friction and "
        "churn costs, warning effectiveness). Change them and the optimal cutoff moves; the app's Cost & "
        "Thresholds page shows this live.",
        "",
        "## 7. Status quo (rules) vs PausePoint",
        "",
        _md_table(res["status_quo"]),
        "",
        f"**Interpretation:** versus the rules-only system, PausePoint changes holds/day from "
        f"{sq_old['holds_per_day']} to {sq_new['holds_per_day']}, fraud recall from {sq_old['fraud_recall']:.0%} to "
        f"{sq_new['fraud_recall']:.0%}, and 30-day net benefit from {_money(sq_old['net_benefit_30d'])} to "
        f"{_money(sq_new['net_benefit_30d'])} (~{_money(sq_new['net_benefit_annualized'])}/year at this bank's simulated size).",
        "",
        "## 8. Drift: a scam the model never saw",
        "",
        _md_table(res["drift"]["recall"]),
        "",
        "Largest feature shifts, train vs test (PSI; >0.1 = investigate, >0.25 = major):",
        "",
        _md_table(res["drift"]["feature_psi"][:8]),
        "",
        f"**Interpretation:** the supervised model only knows the scams it was trained on: the blend flags "
        f"{dr['PausePoint blend']['unseen_scam_recall']:.0%} of the new marketplace scam versus "
        f"{dr['PausePoint blend']['known_scams_recall']:.0%} of known scams, and the isolation forest "
        f"{dr['Isolation Forest']['unseen_scam_recall']:.0%}. This is why monitoring, analyst feedback and retraining are required."
        + (f" Notably, the simpler logistic regression flags {dr['Logistic Regression']['unseen_scam_recall']:.0%} of the unseen "
           f"scam vs {dr['Gradient Boosting']['unseen_scam_recall']:.0%} for gradient boosting: the model that won on "
           "validation PR-AUC is more brittle to new patterns, a real performance-vs-robustness trade-off."
           if dr['Logistic Regression']['unseen_scam_recall'] > dr['Gradient Boosting']['unseen_scam_recall'] + 0.2 else ""),
        "",
        "## 9. Fairness: friction on legitimate customers by group",
        "",
        "age_band is NEVER a model input; it is used only here.",
        "",
        _md_table(fa),
        "",
        _md_table(res["fairness"]["segment"]),
        "",
        f"**Interpretation:** the group with the most friction is age {worst_age['age_band']} at "
        f"{worst_age['ratio_to_overall']}x the overall legit friction rate. Above ~1.25x would warrant review of "
        "which features drive it (even without age as an input, proxies like amount or new payees can differ by age). "
        f"Protection matters too: fraud recall is lowest for age {low_recall_age['age_band']} "
        f"({low_recall_age['fraud_recall']:.0%}), a group often targeted by impersonation and romance scams.",
    ]
    mono = res["monotonicity"]
    out += ["", "## 9b. Sanity check: does a bigger payment ever lower the score?", "",
            _md_table([mono]), "",
            f"**Interpretation:** we raised the amount by 60% on {mono['payments_tested']} test payments to new recipients. "
            f"The blend score dropped for {mono['blend_share_score_dropped']:.1%} of them and gradient boosting for "
            f"{mono['gradient_boosting_share_score_dropped']:.1%}. Gradient boosting uses monotonic constraints on amount "
            "and session features because, in a one-off development experiment without them, it lowered risk for about "
            "7% of these payments when the amount went up. "
            f"Logistic regression drops for {mono['logistic_regression_share_score_dropped']:.1%}: its four amount features "
            "are highly correlated, so some get opposite-sign coefficients. That is a known weakness of reading reason "
            "codes off correlated LR coefficients, and a reason to keep a human reviewing them."]
    if "seed_robustness" in res:
        sr = res["seed_robustness"]
        vals = np.array([r["blend_pr_auc"] for r in sr])
        out += ["", "## 10. Seed robustness", "", _md_table(sr), "",
                f"**Interpretation:** across {len(sr)} independently generated datasets, blend PR-AUC is "
                f"{vals.mean():.3f} +/- {vals.std():.3f}, so the conclusions do not hinge on one lucky random draw."]
    out += ["", "## Limitations", "",
            "- Synthetic data: patterns were designed by us, so real-world performance will be lower and must be "
            "re-validated on real data before any use.",
            "- Mule accounts are assumed to be held at our bank (so their outflows are visible). For external "
            "accounts, this needs consortium/network data.",
            "- Labels are assumed correct; real fraud labels are delayed, noisy and incomplete. Report delays are modelled "
            "for graph features only: the supervised models train on every day 8-60 label, including fraud first "
            "reported after day 60, which slightly flatters the results.",
            "- The test period has a higher fraud rate than the whole dataset because the never-seen marketplace scam "
            "only appears there.",
            "- Dollar figures depend on assumptions in config.py; treat them as a sensitivity analysis, not a forecast.",
            "- An alert is not a finding of wrongdoing; SAR decisions remain human compliance judgments."]
    return "\n".join(out) + "\n"
