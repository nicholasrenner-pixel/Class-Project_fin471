# ============================================================================
# FILE: app.py
#
# WHAT IT IS: The front door of the app. Run `streamlit run app.py` to start PausePoint.
# Sets up the browser tab, builds the left-hand menu of pages (Overview, Send a payment,
# Analyst queue, ...) and opens whichever page the user clicks. The pages themselves
# live in the app_pages/ folder.
# ============================================================================
"""PausePoint entry point: page setup, grouped navigation, motion layer.

Run locally:  streamlit run app.py
Pages live in app_pages/ (Streamlit's st.navigation API; the old pages/ auto-discovery is not used).
"""
from __future__ import annotations

import streamlit as st

from pausepoint import ui

st.set_page_config(page_title="PausePoint", page_icon=":material/pause_circle:", layout="wide",
                   initial_sidebar_state="expanded")

page = st.navigation({
    "": [
        st.Page("app_pages/home.py", title="Overview", icon=":material/home:", default=True,
                help="The problem, how the three tiers work, and the headline results versus today's rules."),
    ],
    "Live demo": [
        st.Page("app_pages/send_payment.py", title="Send a payment", icon=":material/send_money:",
                help="Customer view: score a payment before it is sent. Presets replay six scenarios."),
        st.Page("app_pages/analyst_queue.py", title="Analyst queue", icon=":material/inbox:",
                help="Held payments wait here. Draft the AI case summary, then approve or reject with a note."),
    ],
    "Evidence": [
        st.Page("app_pages/network_explorer.py", title="Network explorer", icon=":material/hub:",
                help="Mule rings: money flow around a recipient that single-payment rules cannot see."),
        st.Page("app_pages/model_validation.py", title="Model validation", icon=":material/query_stats:",
                help="Every validation result on the test period: detectors, scams caught, false alarms, drift."),
        st.Page("app_pages/cost_thresholds.py", title="Cost & thresholds", icon=":material/payments:",
                help="Dollar trade-off of each cutoff. Change the cost assumptions and watch the curves move."),
    ],
    "Oversight": [
        st.Page("app_pages/governance.py", title="Governance & limits", icon=":material/policy:",
                help="NIST AI RMF mapping, fairness by age band, regulation notes and known limitations."),
        st.Page("app_pages/audit_log.py", title="Audit log", icon=":material/receipt_long:",
                help="The hash-chained record of every score, warning and decision, with a tamper test."),
        st.Page("app_pages/downloads.py", title="Download report", icon=":material/download:",
                help="The validation results as a PDF report, an Excel workbook, or any table as a CSV."),
    ],
})

ui.motion()
with st.sidebar:
    st.caption(":material/shield: PausePoint · Prairie Digital Bank (fictional) · synthetic data")
# a new key per page re-mounts the wrapper, so the fade-in plays on every page switch
with st.container(key=f"pp-page-{page.url_path or 'home'}"):
    page.run()
