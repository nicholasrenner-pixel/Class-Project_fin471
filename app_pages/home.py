# ============================================================================
# FILE: app_pages/home.py
#
# WHAT IT IS: App page: "Overview" (the first page you see).
# Explains the problem (instant-payment fraud), how PausePoint decides SEND / CONFIRM /
# HOLD, and shows the headline results.
# ============================================================================
"""Overview page: the problem, how the engine works, and the headline results."""
from __future__ import annotations

import streamlit as st

from pausepoint import config, ui

ui.cutoffs()
res = ui.results()
dc = {r["detector"]: r for r in res["detector_comparison"]}
sq = {r["system"]: r for r in res["status_quo"]}
blend, rules = dc["PausePoint blend"], dc["Rules (status quo)"]
old, new = sq["Status quo: rules only"], sq["PausePoint (default tiers)"]

# ------------------------------------------------------------------ hero
with st.container(key="pp-hero"):
    st.title("PausePoint", icon=":material/pause_circle:")
    st.markdown("#### Stop the scam *before* the instant payment leaves the bank")
    st.markdown("A pre-send risk engine for RTP and FedNow payments at Prairie Digital Bank (fictional). "
                "Every payment is scored in about a quarter of a second and routed to one of three tiers.")

st.space("small")
ui.kpis("headline", [
    {"label": "Fraud caught", "value": f"{new['fraud_recall']:.0%}",
     "delta": f"{new['fraud_recall'] - old['fraud_recall']:+.0%} vs rules", "icon": ":material/shield:",
     "help": "Share of fraud payments in the test period that were held or warned."},
    {"label": "Alerts that are real", "value": f"{blend['precision']:.0%}",
     "delta": f"{blend['precision'] - rules['precision']:+.0%} vs rules", "icon": ":material/verified_user:",
     "help": "Precision: of the payments we flagged, how many were actually fraud."},
    {"label": "PR-AUC", "value": f"{blend['pr_auc']:.2f}",
     "delta": f"{blend['pr_auc'] - rules['pr_auc']:+.2f} vs rules", "icon": ":material/query_stats:",
     "help": "Headline ranking metric for rare events (1.0 is perfect; random is about the fraud rate)."},
    {"label": "Net benefit, 30 days", "value": f"${new['net_benefit_30d'] / 1000:,.0f}k",
     "delta": f"${(new['net_benefit_30d'] - old['net_benefit_30d']) / 1000:+,.0f}k vs rules",
     "icon": ":material/savings:", "help": "Fraud stopped minus review and friction costs (assumptions in config.py)."},
])
st.caption(f"Test period: days {config.TRAIN_END_DAY + 1}-{config.N_DAYS}, synthetic data. Legit payments given any "
           f"friction: {new['legit_payments_with_friction_per_day']}/day (rules: "
           f"{old['legit_payments_with_friction_per_day']}/day).")

# ------------------------------------------------------------------ tiers
st.subheader("Three tiers, one decision per payment", icon=":material/route:")
tiers = [
    ("SEND", "Low risk", "Goes straight through. No friction for the ~99% of normal payments."),
    ("CONFIRM", "Medium risk", "The customer sees a calm, scam-specific warning and must actively confirm."),
    ("HOLD", "High risk", "Paused. An analyst reviews it with a validated, AI-drafted case summary and decides."),
]
for col, (tier, risk, text) in zip(st.columns(3), tiers):
    with col, ui.card(f"tier-{tier.lower()}", height="stretch"):
        ui.tier_badge(tier)
        st.markdown(f"**{risk}**")
        st.caption(text)

# ------------------------------------------------------------------ problem + engine
left, right = st.columns(2)
with left, ui.card("problem", height="stretch"):
    st.subheader("Why now", icon=":material/bolt:")
    st.markdown(
        "- **Seconds, 24/7, final.** Once a scam victim or an account-takeover attacker hits *send*, there is "
        "almost no window to get the money back.\n"
        "- **Mules move it on within hours**, so recovery after the fact rarely works.\n"
        "- **Friction is costly too:** each analyst review costs about $25, and annoyed customers leave.")
    st.caption("Research question (RegTech lecture): *can AI reduce financial crime without blocking legitimate "
               "customers?*")
with right, ui.card("engine", height="stretch"):
    st.subheader("How the score is built", icon=":material/psychology:")
    st.markdown(
        "- :blue-badge[Rules] readable red flags, today's status quo\n"
        "- :violet-badge[Anomaly] Isolation Forest flags unusual behavior, no labels needed\n"
        "- :green-badge[Supervised] model trained on past fraud\n"
        "- :orange-badge[Network] who else pays this recipient and how fast it forwards money")
    st.caption("A human makes every final decision; every event goes to a hash-chained audit log.")

# ------------------------------------------------------------------ demo path
st.subheader("Demo path", icon=":material/timeline:")
steps = [
    ("app_pages/send_payment.py", "Send a payment", ":material/send_money:",
     "Normal, account takeover, scam, legit look-alike."),
    ("app_pages/analyst_queue.py", "Analyst queue", ":material/inbox:", "AI case summary, human decision."),
    ("app_pages/network_explorer.py", "Network explorer", ":material/hub:", "The mule ring rules miss."),
    ("app_pages/model_validation.py", "Model validation", ":material/query_stats:", "The evidence."),
    ("app_pages/governance.py", "Governance & limits", ":material/policy:", "Fairness, drift, audit trail."),
]
with st.container(key="pp-card-demo"):
    grid = st.grid(len(steps), gap="small")
    for i, (path, title, icon, text) in enumerate(steps, 1):
        with grid.cell(), st.container(border=True, height="stretch"):
            st.page_link(path, label=f"{i}. {title}", icon=icon)
            st.caption(text)
ui.footer()
