# ============================================================================
# FILE: app_pages/governance.py
#
# WHAT IT IS: App page: "Governance & limits".
# Explains how a bank would control this system: who makes final decisions, how it is
# monitored, which rules apply, fairness checks, and where the prototype is weak.
# ============================================================================
"""Governance & Limitations: how PausePoint would be controlled, monitored and defended at a bank.

WHY this page exists: a fraud model is only usable at a bank if people can show WHO decides,
HOW it is monitored, WHICH rules apply, and WHERE it is weak. Every number below is read from
exports/results.json (via ui.results()), so the text stays true after a rebuild.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from pausepoint import config, ui, viz

ui.header("Governance and limitations", "Who decides, how the model is controlled, which rules apply, and where it "
          "falls short.", icon=":material/policy:")
confirm_cut, hold_cut = ui.cutoffs()
R = ui.results()


def by_detector(rows: list[dict], name: str) -> dict:
    """The row for one detector from a results list (e.g. detector_comparison)."""
    return next(r for r in rows if r["detector"] == name)


sel = R["model_selection"]
lr_v, gb_v = sel["valid_pr_auc"]["logistic_regression"], sel["valid_pr_auc"]["gradient_boosting"]
drift = R["drift"]["recall"]
lr_d, gb_d = by_detector(drift, "Logistic Regression"), by_detector(drift, "Gradient Boosting")
blend_d = by_detector(drift, "PausePoint blend")

st.markdown("A fraud model is only usable at a bank if people can show **who decides**, **how it is monitored**, "
            "**which rules apply** and **where it is weak**. Every number here is read from the last build.")
t_over, t_fair, t_reg, t_drift, t_lim = st.tabs([
    ":material/supervisor_account: Oversight and AI RMF", ":material/balance: Fairness",
    ":material/gavel: Regulation and vendors", ":material/monitoring: Drift and monitoring",
    ":material/rule: Limitations"])


def in_short(text: str) -> None:
    """One-line takeaway at the top of a tab; the detail below stays for anyone who wants it."""
    st.markdown(f":material/lightbulb: **In short:** {text}")


# ------------------------------------------------------------------ a + b + c. oversight, NIST, model choice
with t_over:
    in_short("the model advises and people decide. Every HOLD goes to an analyst, GenAI only drafts, and every "
             "step is written to the audit log.")
    c1, c2 = st.columns(2)
    with c1, ui.card("oversight", height="stretch"):
        st.subheader("Human oversight: the model advises, people decide", icon=":material/supervisor_account:")
        st.markdown(
            "- **An alert is not a finding of wrongdoing.** A high score means *pause and check*, nothing more.\n"
            "- **A model score is not a SAR decision.** Filing a Suspicious Activity Report under the BSA/AML rules "
            "is a human compliance judgment made outside PausePoint.\n"
            f"- **Every HOLD (score >= {hold_cut}) goes to an analyst**, who approves or rejects the payment and "
            "records why.\n"
            "- **Hard-override rules are a bright-line backstop:** e.g. new device + recent password reset + "
            "first-time recipient + more than 50% of the balance is always held, whatever the models say. Rules are "
            "easy to audit and do not drift."
        )
    with c2, ui.card("genai", height="stretch"):
        st.subheader("GenAI only drafts; it never decides", icon=":material/smart_toy:")
        st.markdown(
            "1. **Retrieve** a restricted evidence packet (payment facts, scores, reason codes; no name/age/address)\n"
            "2. **Draft** a case summary that cites a packet field for every claim\n"
            "3. **Validate**: reject cited fields or numbers not in the packet; on failure show a template instead\n"
            "4. **Human approval**: the analyst reads, edits or ignores the draft and makes the call\n"
            "5. **Audit record**: score, draft pass/fail and the human decision are hash-chained (Audit log page)"
        )

    with ui.card("rmf"):
        st.subheader("NIST AI Risk Management Framework (AI RMF 1.0)", icon=":material/account_tree:")
        st.table(pd.DataFrame([
            ("GOVERN", "Culture, roles, accountability",
             "config.py is the single source of every assumption; named model owner; humans hold decision rights "
             "(analysts decide HOLDs, compliance decides SARs); hash-chained audit log of every event."),
            ("MAP", "Context and known limits",
             "Use case = pre-send risk scoring of authorized push payment (APP) scams and account takeover on "
             "RTP/FedNow. Affected: every sending customer (friction) and scam victims (protection). Known limits "
             "listed under Limitations."),
            ("MEASURE", "Test, evaluate, track",
             "PR-AUC (not ROC-AUC, because fraud is rare), recall by scam scenario, false-positive rate, friction and "
             "recall by age band, PSI feature drift, unseen-scam recall, seed-robustness check."),
            ("MANAGE", "Respond to and reduce risk",
             "Tier cutoffs tuned to dollar costs; template fallback when GenAI fails validation or times out; "
             "retraining trigger on drift or recall drop; analyst decisions feed future labels."),
        ], columns=["Function", "What it asks", "PausePoint control"]).set_index("Function"))

    with st.container(border=True):  # plain container: ui.kpis below already fades in (no double animation)
        st.subheader("Model choice: performance, explainability, robustness", icon=":material/model_training:")
        ui.kpis("model-kpis", [
            {"label": "Validation PR-AUC: logistic regression", "value": f"{lr_v:.3f}", "icon": ":material/functions:"},
            {"label": "Validation PR-AUC: gradient boosting", "value": f"{gb_v:.3f}", "icon": ":material/forest:"},
            {"label": "Chosen for the blend", "value": sel["chosen"].replace("_", " "), "icon": ":material/check_circle:"},
        ])
        st.markdown(
            f"- **Performance:** we pick the supervised model by validation PR-AUC (days {config.VALID_START_DAY}-"
            f"{config.TRAIN_END_DAY}), so **{sel['chosen'].replace('_', ' ')}** was chosen "
            f"({max(lr_v, gb_v):.3f} vs {min(lr_v, gb_v):.3f}).\n"
            f"- **Robustness:** on the scam it never saw in training, logistic regression flags "
            f"**{lr_d['unseen_scam_recall']:.0%}** vs gradient boosting **{gb_d['unseen_scam_recall']:.0%}**. "
            "The simpler model generalizes better to new patterns; the flexible one fits the known scams more "
            "tightly."
        )
        with st.expander("Explainability", icon=":material/info:"):
            st.markdown(
                "Reason codes ALWAYS come from logistic regression (coefficient x standardized value). "
                "Those contributions are exact and easy to defend to a customer, an examiner or a model validator; "
                "explaining gradient boosting would need extra tooling (e.g. SHAP) we chose not to add."
            )

# ------------------------------------------------------------------ d. fairness
with t_fair:
    ages = R["fairness"]["age_band"]
    most = max(ages, key=lambda r: r["ratio_to_overall"])
    least_protected = min(ages, key=lambda r: r["fraud_recall"])
    lowest_recall = (f"also the lowest fraud recall ({least_protected['fraud_recall']:.0%})"
                     if least_protected["age_band"] == most["age_band"] else
                     f"age {least_protected['age_band']} the lowest fraud recall "
                     f"({least_protected['fraud_recall']:.0%})")
    in_short(f"age is never a model input, yet age {most['age_band']} gets the most friction "
             f"({most['ratio_to_overall']:.2f}x the average) and {lowest_recall}. Both are monitored.")
    st.info("`age_band` is **never** a model input (a unit test enforces this). It is used only here, to measure "
            "whether some groups get more warnings and holds than others.", title="Fairness is measured, not assumed",
            icon=":material/balance:")
    f1, f2 = st.columns(2)
    with f1, ui.card("fair-age", height="stretch"):
        st.plotly_chart(viz.fairness_bars(R, "age_band"), width="stretch",
                        alt=f"Friction and fraud recall by age band; age {most['age_band']} sees the most friction")
    with f2, ui.card("fair-segment", height="stretch"):
        st.plotly_chart(viz.fairness_bars(R, "segment"), width="stretch",
                        alt="Friction and fraud recall by customer segment")
    with ui.card("fair-findings"):
        st.markdown(
            f"- Most friction: age **{most['age_band']}** at **{most['ratio_to_overall']:.2f}x** the overall legit "
            "friction rate. Proxies (amount, new payees, device changes) can still create unequal friction even "
            "though age is not an input, so this is monitored, not assumed away.\n"
            f"- Protection gap: fraud recall is lowest for age **{least_protected['age_band']}** "
            f"(**{least_protected['fraud_recall']:.0%}**). Missing fraud against a group is a fairness issue too, "
            "especially for older customers often targeted by impersonation and romance scams."
        )
        st.dataframe(pd.DataFrame(ages)[["age_band", "legit_payments", "friction_rate", "fraud_payments",
                                         "fraud_recall"]], hide_index=True, width="stretch",
                     alt=f"Friction rate and fraud recall by age band; recall is lowest for {least_protected['age_band']}",
                     column_config={
                         "age_band": "Age band",
                         "legit_payments": st.column_config.NumberColumn("Legit payments", format="localized"),
                         "friction_rate": st.column_config.ProgressColumn("Friction rate (legit)", format="percent",
                                                                          min_value=0.0, max_value=1.0),
                         "fraud_payments": st.column_config.NumberColumn("Fraud payments", format="localized"),
                         "fraud_recall": st.column_config.ProgressColumn("Fraud recall", format="percent",
                                                                         min_value=0.0, max_value=1.0)})

# ------------------------------------------------------------------ f + g + h + i. data, vendors, sanctions, regulation
with t_reg:
    in_short("instant payments are final, so the only control point is before sending. SAR filing and sanctions "
             "screening stay separate, human-owned processes.")
    with ui.card("reg-table"):
        st.subheader("Regulatory and financial feasibility", icon=":material/gavel:")
        st.caption("General educational summary, not legal advice; production use would require legal review.")
        st.table(pd.DataFrame([
            ("Regulation E / EFTA", "Unauthorized transfers (like account takeover) are generally the bank's "
             "liability; authorized push payment scams are generally not covered today.",
             "Holding ATO protects the bank's own money; warnings protect customers where the bank has no "
             "reimbursement duty."),
            ("BSA/AML", "Suspicious activity reporting is a regulated compliance process.",
             "SAR decisions stay human; PausePoint only supplies evidence."),
            ("UDAAP / consumer communication", "Customer messages must not be unfair, deceptive or abusive.",
             "Warnings are short, clear, non-accusatory and ask one question."),
            ("RTP / FedNow rails", "Payments are final and irrevocable once sent.",
             "Pre-send is the only control point; after sending, recovery depends on the receiver's cooperation."),
            ("Model risk management (SR 11-7 / OCC 2011-12)", "Models need independent validation, documentation "
             "and ongoing monitoring.", "results.json, config.py, tests and this page are the start of a model file."),
            ("Confirmation of Payee", "The UK mandates it; the US generally has no mandatory equivalent.",
             "Our name-match feature simulates it; a real version needs a vendor or network service."),
        ], columns=["Rule / area", "What it generally means", "Implication for PausePoint"]).set_index("Rule / area"))
        st.markdown(
            "**Technical feasibility:** scoring one payment takes about 0.2-0.4 s on a development laptop (a test "
            "requires under 1 s), well inside instant-payment latency budgets. Production would need a streaming "
            "feature store so velocity and network features are fresh at send time."
        )
    with ui.card("data-vendors"):
        st.subheader("Data, vendors and sanctions", icon=":material/shield_lock:")
        with st.expander("Data governance and privacy", expanded=True, icon=":material/info:"):
            st.markdown(
                "- **Synthetic data only.** No real customer data is used anywhere in this prototype.\n"
                "- **Data minimization:** the LLM sees only the evidence packet: no name, age or address.\n"
                "- The API key is read from an environment variable or `st.secrets`, never written in code.\n"
                "- The validator checks every draft, and both pass and fail are written to the audit log."
            )
        with st.expander("Vendor / third-party risk", icon=":material/info:"):
            st.table(pd.DataFrame([
                ("LLM provider: availability", "Offline template fallback; "
                 f"{config.GENAI_TIMEOUT_SECONDS} s timeout so a slow API never blocks an analyst."),
                ("LLM provider: output risk", "Validator rejects uncited fields and numbers; human approves every "
                                              "case."),
                ("LLM provider: data handling", "Review the provider's data-retention terms and sign a contract "
                                                "before production use; not assessed in this prototype."),
                ("Name matching (Confirmation-of-Payee style)", "In the US this would need an account-validation "
                                                                 "vendor to supply the registered account name."),
            ], columns=["Risk", "Control"]).set_index("Risk"))
        with st.expander("Sanctions screening (OFAC) is a separate process", icon=":material/info:"):
            st.markdown(
                "Screening parties against OFAC's Specially Designated Nationals (SDN) list is a **legal compliance "
                "check** with its own rules, owners and procedures. PausePoint **does not** do sanctions screening "
                "and must not be confused with it: a low fraud score says nothing about sanctions exposure."
            )

# ------------------------------------------------------------------ e. monitoring & drift
with t_drift:
    psi = pd.DataFrame(R["drift"]["feature_psi"]).head(5)
    in_short(f"the inputs {'barely moved' if psi.psi.max() < 0.1 else 'shifted'} (largest PSI "
             f"{psi.psi.max():.3f}), and the blend caught only "
             f"{blend_d['unseen_scam_recall']:.0%} of a scam it never saw, so retraining triggers and analyst "
             "feedback are required.")
    d1, d2 = st.columns([2, 3])
    with d1, ui.card("psi", height="stretch"):
        st.subheader("Feature drift (PSI)", icon=":material/monitoring:")
        st.dataframe(psi, hide_index=True, width="stretch",
                     alt=f"Top five feature shifts; the largest is {psi.iloc[0]['feature']}",
                     column_config={"feature": "Feature", "psi": st.column_config.NumberColumn("PSI", format="%.3f")})
        st.caption("Population Stability Index, train vs test. Rule of thumb: < 0.1 stable, "
                   "0.1-0.25 investigate, > 0.25 major shift.")
    with d2, ui.card("monitoring", height="stretch"):
        st.subheader("What monitoring must catch", icon=":material/radar:")
        st.markdown(
            f"- Largest shift: **{psi.iloc[0]['feature']}** (PSI {psi.iloc[0]['psi']:.3f}), so inputs look stable.\n"
            f"- But stable inputs do not mean a safe model: the blend flags **{blend_d['known_scams_recall']:.0%}** "
            f"of known scams and only **{blend_d['unseen_scam_recall']:.0%}** of the new marketplace overpayment "
            "scam.\n"
            "- **Retraining triggers:** any feature PSI > 0.25, recall on newly confirmed fraud below its validated "
            "level, analysts reporting a new pattern, or a rise in customer fraud claims on SENT payments.\n"
            "- **Feedback loop:** analyst decisions and customer reports become future labels.\n"
            "- **Labels arrive late:** scam victims usually report only after the scam ends, so recent weeks always "
            "look cleaner than they are; monitoring must wait for labels to mature."
        )

# ------------------------------------------------------------------ j. limitations
with t_lim:
    blend = by_detector(R["detector_comparison"], "PausePoint blend")
    gb = by_detector(R["detector_comparison"], "Gradient Boosting")
    blend_vs_gb = (f"The blend's test PR-AUC ({blend['pr_auc']:.3f}) is **below** gradient boosting alone "
                   f"({gb['pr_auc']:.3f}): the rules and isolation-forest weights cost ranking quality. We keep them "
                   "for transparent bright-line rules and some coverage of unusual behaviour, and report the cost."
                   if blend["pr_auc"] < gb["pr_auc"] else
                   f"The blend's test PR-AUC ({blend['pr_auc']:.3f}) is at least as good as gradient boosting alone "
                   f"({gb['pr_auc']:.3f}).")
    test_days = config.N_DAYS - config.TRAIN_END_DAY
    in_short(f"synthetic data, one {test_days}-day test window and assumption-driven dollar figures. Treat the "
             "results as a proof of concept to re-validate on real data.")
    with ui.card("limits"):
        st.subheader("Limitations (honest list)", icon=":material/rule:")
        st.markdown(
            "- **Synthetic data designed by the team:** the patterns are ones we chose, so real performance will be "
            "lower and must be re-validated on real data.\n"
            "- **Labels assumed correct;** real fraud labels are delayed, noisy and incomplete.\n"
            "- **Mule accounts assumed to be at our bank,** so their outflows are visible. For external accounts "
            "this needs consortium or network data.\n"
            f"- **Single {test_days}-day test window** (days {config.TRAIN_END_DAY + 1}-{config.N_DAYS}); no "
            "seasonality.\n"
            "- **Dollar figures are assumption-driven** (config.py costs and warning effectiveness): a sensitivity "
            "analysis, not a forecast.\n"
            f"- {blend_vs_gb}\n"
            f"- **New scam types are mostly missed until labeled:** the blend caught "
            f"{blend_d['unseen_scam_recall']:.0%} of the unseen marketplace scam."
        )

ui.footer()
