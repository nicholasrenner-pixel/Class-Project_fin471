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

from pausepoint import config, evaluate, ui, viz

confirm_cut, hold_cut = ui.cutoffs()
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

# ------------------------------------------------------------------ live monitoring at the sidebar cutoffs
daily = evaluate.daily_outcomes(ui.scored(), confirm_cut, hold_cut)
fraud_total = daily[["Held", "Warned", "Slipped through"]].to_numpy().sum()
held, warned, slipped = (daily[c].sum() / fraud_total for c in ("Held", "Warned", "Slipped through"))
with ui.card("monitor"):
    st.subheader(f"The last {len(daily)} days at your cutoffs", icon=":material/monitoring:")
    st.markdown(f"About **{daily.CONFIRM.mean():.0f} warnings** and **{daily.HOLD.mean():.0f} holds** a day. Of the "
                f"fraud dollars, **{held:.0%}** were held, **{warned:.0%}** got a warning and **{slipped:.0%}** "
                "slipped through.")
    st.caption("Test period, synthetic data. Move the cutoffs in the sidebar and the bars follow.")
    alerts_col, dollars_col = st.columns(2)
    with alerts_col:
        st.markdown("**Payments flagged per day**")
        st.bar_chart(daily, x="day", y=["CONFIRM", "HOLD"], x_label="Day", y_label="Payments",
                     color=[viz.TIER_COLORS["CONFIRM"], viz.TIER_COLORS["HOLD"]],
                     alt=f"About {daily.CONFIRM.mean():.0f} warnings and {daily.HOLD.mean():.0f} holds a day")
    with dollars_col:
        st.markdown("**Fraud dollars per day, by what happened to them**")
        st.bar_chart(daily, x="day", y=["Held", "Warned", "Slipped through"], x_label="Day", y_label="Fraud $",
                     color=[viz.TIER_COLORS["HOLD"], viz.TIER_COLORS["CONFIRM"], "#9ca3af"],  # missed = gray, not green
                     alt=f"{held:.0%} of fraud dollars held, {warned:.0%} warned, {slipped:.0%} slipped through")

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

# ------------------------------------------------------------------ decision flow
# Translucent fills + colored borders: Streamlit themes the text, so the diagram reads in light and dark mode.
confirm_band = f"{confirm_cut} to {hold_cut - 1}" if hold_cut > confirm_cut else "never (cutoffs equal)"
FLOW = f"""
flowchart LR
    pay([Customer presses Send]) --> rules[Rules<br/>red flags] & anom[Anomaly<br/>unusual behavior] & sup[Supervised<br/>learned from fraud] & net[Network<br/>mule-ring signals]
    rules & anom & sup & net --> score{{{{Blend score<br/>0-100}}}}
    score -->|"below {confirm_cut}"| send[SEND<br/>goes straight through]
    score -->|"{confirm_band}"| confirm[CONFIRM<br/>scam warning]
    score -->|"{hold_cut}+ or hard override"| hold[HOLD<br/>paused]
    confirm --> cust[Customer confirms<br/>or cancels]
    hold --> analyst[Analyst + AI draft<br/>release or stop]
    send & cust & analyst --> audit[(Hash-chained<br/>audit log)]
    classDef sendTier fill:{viz.TIER_COLORS["SEND"]}33,stroke:{viz.TIER_COLORS["SEND"]},stroke-width:2px
    classDef confirmTier fill:{viz.TIER_COLORS["CONFIRM"]}33,stroke:{viz.TIER_COLORS["CONFIRM"]},stroke-width:2px
    classDef holdTier fill:{viz.TIER_COLORS["HOLD"]}33,stroke:{viz.TIER_COLORS["HOLD"]},stroke-width:2px
    class send sendTier
    class confirm,cust confirmTier
    class hold,analyst holdTier
"""
with ui.card("flow"):
    st.subheader("How a payment flows", icon=":material/account_tree:")
    st.caption("The cutoffs on the arrows are the ones set in the sidebar.")
    st.mermaid_chart(FLOW, alt="Four detectors feed one score, which routes each payment to SEND, CONFIRM or HOLD; "
                               "every outcome ends in the audit log")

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
