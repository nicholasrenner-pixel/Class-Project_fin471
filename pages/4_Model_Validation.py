"""Model Validation: does it actually work?

Every number on this page comes from the TEST period (days 61-90), which no
model saw during training or model selection. The numbers are read from
exports/results.json (built by scripts/build_all.py) so the page, the slides
and results_summary.md always agree.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from pausepoint import config, ui, viz

ui.header("Model Validation", "Does PausePoint actually catch fraud, and at what cost in false alarms?")
confirm_cut, hold_cut = ui.cutoffs()  # shared sidebar; this page reports the saved default-cutoff results

R = ui.results()
data = R["dataset"]
scored = ui.scored()
T = scored[scored.day > config.TRAIN_END_DAY]  # test period only
TRAIN = f"days {config.BURN_IN_DAYS + 1}-{config.TRAIN_END_DAY}"
FIT = f"days {config.BURN_IN_DAYS + 1}-{config.VALID_START_DAY - 1}"
VALID = f"days {config.VALID_START_DAY}-{config.TRAIN_END_DAY}"
TEST = f"days {config.TRAIN_END_DAY + 1}-{config.N_DAYS}"

PCT = "percent"  # Streamlit's built-in format: 0.25 -> 25.00%


def pct(label: str) -> st.column_config.NumberColumn:
    """Column shown as a percentage (values are stored as 0-1 fractions)."""
    return st.column_config.NumberColumn(label, format=PCT)


def num(label: str, fmt: str = "%.3f") -> st.column_config.NumberColumn:
    """Column shown as a plain number."""
    return st.column_config.NumberColumn(label, format=fmt)


# ---------------------------------------------------------------- why PR-AUC
st.markdown(
    f"**How we test.** Models train on {TRAIN} and are judged on {TEST} only: "
    f"**{data['test_payments']:,} payments, {data['test_fraud_payments']} of them fraud "
    f"({data['test_fraud_payments'] / data['test_payments']:.2%})**.\n\n"
    f"**Why PR-AUC is the headline metric.** Fraud is rare, so a model that never flags anything is "
    f"{1 - data['test_fraud_payments'] / data['test_payments']:.1%} *accurate* and useless. ROC-AUC also "
    "flatters: it counts correctly ignored legit payments, which are almost all of them. PR-AUC (area under "
    "the precision-recall curve) asks the two questions a bank cares about: *of the fraud, how much do we "
    "catch?* (recall) and *of our alerts, how many are real?* (precision). Random guessing scores about "
    f"{data['test_fraud_payments'] / data['test_payments']:.3f}.")

# ---------------------------------------------------------------- model selection
st.header(f"Model selection (validation window, {VALID})")
sel = R["model_selection"]
ms = pd.DataFrame({"model": list(sel["valid_pr_auc"]), "validation_pr_auc": list(sel["valid_pr_auc"].values())})
st.dataframe(ms, hide_index=True, width="content",
             column_config={"model": "Model", "validation_pr_auc": num("Validation PR-AUC")})
st.markdown(f"Both supervised models were fit on {FIT} and compared on {VALID} (still before the test "
            f"period, so choosing cannot peek at test data). **{sel['chosen'].replace('_', ' ')}** scored higher "
            f"({max(sel['valid_pr_auc'].values()):.3f}) and is the one used in the blend; logistic regression is "
            "kept anyway because its coefficients give readable reason codes.")

# ---------------------------------------------------------------- 1 detector comparison
st.header("1. Detector comparison")
st.plotly_chart(viz.detector_pr_auc_bars(R), width="stretch")
det = pd.DataFrame(R["detector_comparison"])
st.dataframe(det[["detector", "alert_rule", "precision", "recall", "false_positive_rate", "f1", "pr_auc", "roc_auc",
                  "alerts_per_day", "alerts_per_1000"]], hide_index=True, width="stretch", column_config={
    "detector": "Detector", "alert_rule": "Alerts when", "precision": pct("Precision"), "recall": pct("Recall"),
    "false_positive_rate": pct("False-positive rate"), "f1": num("F1"), "pr_auc": num("PR-AUC"),
    "roc_auc": num("ROC-AUC"), "alerts_per_day": num("Alerts / day", "%.1f"),
    "alerts_per_1000": num("Alerts per 1,000", "%.1f")})
best = det.loc[det.pr_auc.idxmax()]
rules = det.set_index("detector").loc["Rules (status quo)"]
blend = det.set_index("detector").loc["PausePoint blend"]
high_roc = det[det.roc_auc > 0.9]
st.markdown(f"**{best.detector}** ranks fraud best (PR-AUC {best.pr_auc:.3f}) versus {rules.pr_auc:.3f} for the "
            f"legacy rules. The PausePoint blend catches {blend.recall:.0%} of fraud payments with "
            f"{blend.precision:.0%} of alerts being real ({blend.alerts_per_day:.1f} alerts/day), against "
            f"{rules.recall:.0%} recall for the rules. {len(high_roc)} detectors score ROC-AUC above 0.9, yet "
            f"their PR-AUC spans {high_roc.pr_auc.min():.2f}-{high_roc.pr_auc.max():.2f}: PR-AUC shows the "
            "differences in false alarms that ROC-AUC hides.")
st.plotly_chart(viz.pr_curves(T), width="stretch")
st.caption("Each curve shows every possible cutoff for one detector: further up and to the right is better. "
           "The dotted line is what random guessing achieves.")

# ---------------------------------------------------------------- 2 tier outcomes
st.header("2. What happens in each tier (default cutoffs)")
tiers = pd.DataFrame(R["tier_outcomes"])
st.dataframe(tiers, hide_index=True, width="stretch", column_config={
    "tier": "Tier", "payments": num("Payments", "%d"), "fraud_payments": num("Fraud payments", "%d"),
    "legit_payments": num("Legit payments", "%d"), "fraud_dollars": num("Fraud $", "dollar"),
    "fraud_dollars_stopped": num("Fraud $ stopped", "dollar"), "fraud_dollars_missed": num("Fraud $ missed", "dollar")})
st.plotly_chart(viz.tier_dollars(R), width="stretch")
t = tiers.set_index("tier")
friction = t.loc[["CONFIRM", "HOLD"], "payments"].sum()
st.markdown(f"Only {friction:,} of {t.payments.sum():,} payments ({friction / t.payments.sum():.1%}) get any "
            f"friction. HOLD contains {t.loc['HOLD', 'fraud_payments']} fraud and {t.loc['HOLD', 'legit_payments']} "
            f"legit payments; ${t.loc['SEND', 'fraud_dollars_missed']:,.0f} of fraud still goes straight through "
            f"in SEND (cutoffs {config.CONFIRM_CUTOFF}/{config.HOLD_CUTOFF} from config.py).")

# ---------------------------------------------------------------- 3 recall by scenario
st.header("3. Which scams are caught?")
st.plotly_chart(viz.recall_heatmap(R), width="stretch")
rec = pd.DataFrame(R["recall_by_scenario"]).set_index("scenario")
rules_missed = [s.replace("_", " ") for s in rec.index if rec.loc[s, "Rules (status quo)"] < 0.1]
blend_low = rec["PausePoint blend"].idxmin()
unseen = "; the scam that never appears in training, see section 8" if blend_low.startswith("marketplace") else ""
st.markdown(f"The legacy rules flag under 10% of: **{', '.join(rules_missed) or 'none'}**; these scams look like "
            f"ordinary payments one at a time. The blend's weakest scenario is **{blend_low.replace('_', ' ')}** "
            f"({rec.loc[blend_low, 'PausePoint blend']:.0%} flagged{unseen}). Every other scenario the blend flags "
            f"at {rec['PausePoint blend'].drop(blend_low).min():.0%} or better.")

# ---------------------------------------------------------------- 4 false positives
st.header("4. False alarms on legitimate look-alikes")
st.plotly_chart(viz.lookalike_friction(R), width="stretch")
fp = pd.DataFrame(R["false_positives_by_lookalike"])
st.dataframe(fp, hide_index=True, width="stretch", column_config={
    "behaviour": "Legit behaviour", "payments": num("Payments", "%d"), "rules_alert_rate": pct("Rules alert"),
    "confirm_rate": pct("CONFIRM"), "hold_rate": pct("HOLD"), "any_friction_rate": pct("Any friction")})
worst = fp.loc[fp.any_friction_rate.idxmax()]
rules_worst = fp.loc[fp.rules_alert_rate.idxmax()]
st.markdown(f"These are real customers doing unusual but honest things. The legacy rules alert on "
            f"{rules_worst.rules_alert_rate:.0%} of {rules_worst.behaviour.replace('_', ' ')} payments; PausePoint's "
            f"worst case is {worst.behaviour.replace('_', ' ')} at {worst.any_friction_rate:.0%}"
            + (", mostly a CONFIRM warning rather than a hold." if worst.confirm_rate >= worst.hold_rate else "."))

# ---------------------------------------------------------------- 5 ablation
st.header("5. Ablation: do the new features earn their place?")
ab = pd.DataFrame(R["ablation"])
st.dataframe(ab, hide_index=True, width="stretch", column_config={
    "variant": "Model", "blend_pr_auc": num("Blend PR-AUC"), "supervised_pr_auc": num("Supervised PR-AUC"),
    "overall_recall": pct("Recall"), "false_positive_rate": pct("False-positive rate"),
    "mule_ring_recall": pct("Mule-ring recall"), "impersonation_scam_recall": pct("Impersonation recall")})
a = ab.set_index("variant")
full, ng, nn = a.loc["Full model"], a.loc["Without graph features"], a.loc["Without name-match (CoP)"]
st.markdown(f"Removing graph features moves mule-ring recall from {full.mule_ring_recall:.0%} to "
            f"{ng.mule_ring_recall:.0%} and blend PR-AUC from {full.blend_pr_auc:.3f} to {ng.blend_pr_auc:.3f}. "
            f"Removing the name match moves impersonation recall from {full.impersonation_scam_recall:.0%} to "
            f"{nn.impersonation_scam_recall:.0%} and blend PR-AUC to {nn.blend_pr_auc:.3f}"
            + (" - on this data it adds little, and we report that as found." if nn.blend_pr_auc >= full.blend_pr_auc
               else "."))

# ---------------------------------------------------------------- 8 drift
st.header("8. Drift: a scam the model never saw")
dr = pd.DataFrame(R["drift"]["recall"])
st.dataframe(dr, hide_index=True, width="content", column_config={
    "detector": "Detector", "known_scams_recall": pct("Known scams recall"),
    "unseen_scam_recall": pct("Unseen scam recall")})
d = dr.set_index("detector")
lr, gb = d.loc["Logistic Regression"], d.loc["Gradient Boosting"]
better = "Logistic regression" if lr.unseen_scam_recall > gb.unseen_scam_recall else "Gradient boosting"
st.markdown(f"The marketplace overpayment scam appears only in the test period. The blend flags "
            f"{d.loc['PausePoint blend', 'unseen_scam_recall']:.0%} of it versus "
            f"{d.loc['PausePoint blend', 'known_scams_recall']:.0%} of known scams. **{better} generalises better** "
            f"to the new scam ({lr.unseen_scam_recall:.0%} for logistic regression vs {gb.unseen_scam_recall:.0%} "
            "for gradient boosting)"
            + (": the simpler model learned broad signals, while the tree model fit the known patterns very "
               "precisely" if better == "Logistic regression" else "")
            + ". Supervised models only know what they were shown, so monitoring, analyst feedback and "
            "retraining are required.")
psi = pd.DataFrame(R["drift"]["feature_psi"]).head(8)
st.dataframe(psi, hide_index=True, width="content", column_config={"feature": "Feature", "psi": num("PSI")})
status = "stable" if psi.psi.max() < 0.1 else ("moderate shift" if psi.psi.max() <= 0.25 else "major shift")
st.markdown(f"PSI (population stability index) compares each feature's distribution in training vs test. Rule of "
            f"thumb: **< 0.1 stable, 0.1-0.25 moderate, > 0.25 major**. The largest here is "
            f"{psi.iloc[0].feature} at {psi.psi.max():.3f} (**{status}**)"
            + (": the inputs did not drift, so the drop on the unseen scam is a new *pattern*, not changed data."
               if status == "stable" else ": investigate these features before trusting the model."))

# ---------------------------------------------------------------- 10 seed robustness
st.header("10. Seed robustness")
if "seed_robustness" in R:
    sr = pd.DataFrame(R["seed_robustness"])
    st.dataframe(sr, hide_index=True, width="stretch", column_config={
        "seed": num("Seed", "%d"), "fraud_rate": pct("Fraud rate"), "chosen_supervised": "Chosen model",
        "blend_pr_auc": num("Blend PR-AUC"), "supervised_pr_auc": num("Supervised PR-AUC"),
        "rules_pr_auc": num("Rules PR-AUC"), "blend_recall": pct("Blend recall"), "blend_fpr": pct("Blend FPR")})
    st.markdown(f"Across {len(sr)} independently generated datasets, blend PR-AUC is {sr.blend_pr_auc.mean():.3f} "
                f"+/- {sr.blend_pr_auc.std():.3f} (rules: {sr.rules_pr_auc.mean():.3f}), so the conclusions do not "
                "hinge on one lucky random draw.")
else:
    st.info("Seed robustness has not been run yet. It regenerates the data and retrains everything with "
            f"{len(config.ROBUSTNESS_SEEDS)} different random seeds (~4 extra minutes):\n\n"
            "`python -m scripts.build_all --seeds`")

with st.expander("Limitations of this validation"):
    st.markdown(
        "- **Synthetic data designed by us.** The fraud patterns follow our own assumptions, so real-world "
        "performance will be lower and must be re-validated on real data.\n"
        "- **Labels assumed correct.** Real fraud labels arrive late and are noisy and incomplete.\n"
        "- **One 30-day test window.** A different month (holidays, a new scam wave) could look different.\n"
        "- **Mule accounts assumed to be at our bank**, so we can see their outflows. For accounts elsewhere, "
        "graph features need consortium or network data.\n"
        "- **Dollar figures depend on assumptions** in config.py (review cost, churn, warning effectiveness): "
        "treat them as a sensitivity analysis, not a forecast.")

ui.footer()
