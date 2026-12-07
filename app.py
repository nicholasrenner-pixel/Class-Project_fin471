"""PausePoint home page: the problem, how the engine works, and the headline results.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from pausepoint import config, ui

ui.header("PausePoint", "A pre-send risk engine for instant payments at Prairie Digital Bank (fictional)")
ui.cutoffs()
res = ui.results()
dc = {r["detector"]: r for r in res["detector_comparison"]}
sq = {r["system"]: r for r in res["status_quo"]}
blend, rules = dc["PausePoint blend"], dc["Rules (status quo)"]
old, new = sq["Status quo: rules only"], sq["PausePoint (default tiers)"]

st.markdown(
    "**The problem.** RTP and FedNow settle in seconds, 24/7, and payments are generally final. "
    "That is great for customers, but it moves risk *before* the money leaves: once a scam victim "
    "(romance, investment, impersonation) or an account-takeover attacker hits *send*, there is almost no "
    "window to recover the money, and mule networks move it on within hours. Blocking good payments "
    "is costly too: each analyst review costs about $25, and frustrated customers leave."
)
st.markdown("**The question (RegTech lecture):** *can AI reduce financial crime without blocking legitimate customers?*")

st.subheader("How it works")
c1, c2, c3 = st.columns(3)
c1.success("**SEND**: low risk. Goes straight through, no friction.")
c2.warning("**CONFIRM**: medium risk. The customer sees a scam-specific warning and must actively confirm.")
c3.error("**HOLD**: high risk. Payment paused; an analyst reviews it with an AI-drafted, validated case summary.")
st.markdown(
    "Every payment is scored **before** it is sent by three detectors: readable **rules** (the status quo), "
    "an **Isolation Forest** that flags unusual behavior without labels, and a **supervised model** trained on past "
    "fraud. Behavioral features (amount vs. the customer's own history, new payee, new device, login speed) are "
    "combined with **network features** (who else pays this recipient, how fast it forwards money) that catch mule "
    "rings where every single payment looks normal. A human makes every final decision, and every event is "
    "written to a **hash-chained audit log**."
)

st.subheader(f"Headline results (test period: days {config.TRAIN_END_DAY + 1}-{config.N_DAYS}, synthetic data)")
m = st.columns(4)
m[0].metric("Fraud caught (recall)", f"{new['fraud_recall']:.0%}", f"{new['fraud_recall'] - old['fraud_recall']:+.0%} vs rules")
m[1].metric("Alerts that are real (precision)", f"{blend['precision']:.0%}", f"{blend['precision'] - rules['precision']:+.0%} vs rules")
m[2].metric("PR-AUC (headline metric)", f"{blend['pr_auc']:.2f}", f"{blend['pr_auc'] - rules['pr_auc']:+.2f} vs rules")
m[3].metric("Net benefit, 30 days", f"${new['net_benefit_30d']:,.0f}",
            f"${new['net_benefit_30d'] - old['net_benefit_30d']:+,.0f} vs rules")
st.caption(
    f"Legit payments given any friction: {new['legit_payments_with_friction_per_day']}/day "
    f"(rules: {old['legit_payments_with_friction_per_day']}/day). Dollar figures depend on the cost assumptions in "
    "config.py; see the Cost & Thresholds page to change them."
)

st.subheader("Demo path")
st.markdown(
    "1. **Send a Payment**: score a normal payment, then an account takeover, an impersonation scam and a "
    "legit first rent payment.\n"
    "2. **Analyst Queue**: open a held payment, draft the AI case summary, approve or reject with a note.\n"
    "3. **Network Explorer**: see the mule ring that amount-based rules miss.\n"
    "4. **Model Validation** and **Cost & Thresholds**: the evidence, and the dollar trade-off of each cutoff.\n"
    "5. **Governance & Limitations** and **Audit Log**: oversight, fairness, drift, and the tamper-evident trail."
)
ui.footer()
