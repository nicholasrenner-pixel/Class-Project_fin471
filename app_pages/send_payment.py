# ============================================================================
# FILE: app_pages/send_payment.py
#
# WHAT IT IS: App page: "Send a payment" (the live demo).
# A pretend customer fills in a payment; PausePoint scores it BEFORE the money moves and
# shows the decision (SEND, CONFIRM with a warning, or HOLD for an analyst) and why.
# Preset scenarios make the demo repeatable.
# ============================================================================
"""Live demo: a customer sends an instant payment; PausePoint scores it BEFORE it is sent.

Presets fill the form with a realistic scenario for the chosen customer, so the
demo is repeatable; every field can still be edited by hand.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from pausepoint import audit, scoring, ui, viz
from pausepoint.features import FEATURE_DESCRIPTIONS

ui.header("Send a payment", "Customer view: every instant payment is scored before it leaves the bank",
          icon=":material/send_money:")
confirm_cut, hold_cut = ui.cutoffs()
eng = ui.engine()

PRESETS = ["Normal: pay a usual recipient", "Account takeover", "Impersonation scam ('IRS')",
           "Romance / investment scam", "Mule ring victim", "Look-alike: first rent to a new landlord"]
SHORT = {"Normal: pay a usual recipient": ":material/check_circle: Normal",
         "Account takeover": ":material/lock_reset: Account takeover",
         "Impersonation scam ('IRS')": ":material/gavel: Impersonation (IRS)",
         "Romance / investment scam": ":material/trending_up: Romance / investment",
         "Mule ring victim": ":material/hub: Mule ring victim",
         "Look-alike: first rent to a new landlord": ":material/home: Look-alike: first rent"}

# ------------------------------------------------------------------ customer + scenario toolbar
counts = eng.payments.groupby("customer_id").size()
personal = eng.customers[(eng.customers.segment == "personal")
                         & eng.customers.customer_id.isin(counts[counts >= 15].index)]
# persist_state="session" on every input below: choices and form entries survive a visit to another page
with ui.card("toolbar"):
    who, what = st.columns([1, 4], vertical_alignment="bottom")
    cid = who.selectbox("Customer", personal.customer_id.head(60), index=3, key="customer", persist_state="session")
    picked = what.pills("Demo scenario (fills the form; every field stays editable)", PRESETS,
                        default=PRESETS[0], format_func=SHORT.get, key="scenario", persist_state="session",
                        wrap=True)  # in a column pills stay on one scrolling row; wrap so all six are visible
choice = picked or st.session_state.get("_preset_for", (PRESETS[0], None))[0]  # pills can be cleared

hist = eng.payments[eng.payments.customer_id == cid]
legit = hist[hist.label == 0]
typical = float(legit.amount.median())
balance = max(float(hist.iloc[-1].balance_before - hist.iloc[-1].amount), 500.0)
ui.kpis("customer", [
    {"label": "Usual payment (median)", "value": f"${typical:,.0f}", "icon": ":material/payments:"},
    {"label": "Payments in last 90 days", "value": len(hist), "icon": ":material/receipt_long:"},
    {"label": "Usual recipients", "value": len(eng.customers.set_index("customer_id").loc[cid, "usual_payees"]),
     "icon": ":material/group:"},
    {"label": "Available balance", "value": f"${balance:,.0f}", "icon": ":material/account_balance:"},
])


def _mule_payee() -> tuple[str, str]:
    """A recipient that is forwarding money onward right now (highest pass-through in the last 10 days)."""
    F = ui.features()
    recent = F[F.day >= F.day.max() - 10].sort_values(["payee_pass_through_ratio", "payee_in_degree_7d"])
    pid = recent.iloc[-1].payee_id
    return pid, eng.payees.set_index("payee_id").loc[pid, "payee_name"]


def preset(name: str) -> dict:
    """Form values for each demo scenario, sized to this customer's own habits."""
    usual = legit.iloc[-1]
    base = {"payee_id": "", "payee_name_entered": "", "payee_registered_name": "", "payee_account_age_days": 365,
            "amount": round(typical, 2), "memo": "", "hour": 14, "is_new_device": False,
            "recent_password_reset": False, "login_to_send_seconds": 180, "balance_before": round(balance, 2)}
    if name == "Normal: pay a usual recipient":
        base.update(payee_id=usual.payee_id, payee_name_entered=usual.payee_name_entered, memo="thanks!")
    elif name == "Account takeover":
        base.update(payee_name_entered="Quick Cash Holdings LLC", payee_registered_name="Quick Cash Holdings LLC",
                    payee_account_age_days=12, amount=round(0.7 * balance, 2), hour=3,  # attackers drain the account
                    is_new_device=True, recent_password_reset=True, login_to_send_seconds=35)
    elif name == "Impersonation scam ('IRS')":
        base.update(payee_name_entered="IRS Payment Center", payee_registered_name="Kyle Dorsey",
                    payee_account_age_days=30, amount=round(0.8 * balance, 2), memo="IRS verification",
                    hour=11, login_to_send_seconds=60)
    elif name == "Romance / investment scam":
        # early, small payment of a romance/investment scam: name matches, own device, normal hour -> medium risk,
        # warn the customer. A vague memo on purpose: "crypto platform fees" reads so scam-like to the memo model
        # that it goes straight to HOLD (try it: type it into the memo).
        base.update(payee_name_entered="Northern Plains Asset Partners",
                    payee_registered_name="Northern Plains Asset Partners LLC", payee_account_age_days=40,
                    amount=round(2 * typical, 2), memo="help", hour=19)
    elif name == "Mule ring victim":
        pid, pname = _mule_payee()
        base.update(payee_id=pid, payee_name_entered=pname, amount=round(2 * typical, 2), memo="job deposit return",
                    hour=13)
    elif name == "Look-alike: first rent to a new landlord":
        base.update(payee_name_entered="Riverview Apartments", payee_registered_name="Riverview Property Mgmt LLC",
                    payee_account_age_days=900, amount=round(min(1450.0, 0.6 * balance), 2), memo="first month rent",
                    hour=10)
    return base


if st.session_state.get("_preset_for") != (choice, cid):  # new preset or customer -> refill the form
    for k, v in preset(choice).items():
        st.session_state[f"f_{k}"] = v
    st.session_state["_preset_for"] = (choice, cid)
    st.session_state.pop("last_result", None)

form_col, result_col = st.columns([3, 2], gap="medium")

# ------------------------------------------------------------------ payment form
with form_col, st.form("payment"):
    st.subheader("Payment details", icon=":material/edit_note:")
    st.caption("Rail: instant. Final once sent.")
    l, r = st.columns(2)
    with l:
        st.markdown("**Recipient**")
        st.text_input("Existing recipient ID (blank = new recipient)", key="f_payee_id", persist_state="session")
        st.text_input("Recipient name typed by the customer", key="f_payee_name_entered", persist_state="session")
        st.text_input("Registered name at recipient's bank", key="f_payee_registered_name", persist_state="session",
                      help="Confirmation-of-Payee lookup: for a new recipient, the name on the account at the "
                           "receiving bank.")
        st.number_input("Recipient account age (days)", min_value=0, key="f_payee_account_age_days",
                        persist_state="session")
        st.text_input("Memo", key="f_memo", persist_state="session")
    with r:
        st.markdown("**Payment and session**")
        st.number_input("Amount ($)", min_value=0.0, step=10.0, key="f_amount", persist_state="session")
        st.number_input("Balance before payment ($)", min_value=0.0, step=100.0, key="f_balance_before",
                        persist_state="session")
        st.slider("Hour of day", 0, 23, key="f_hour", persist_state="session")
        st.number_input("Seconds from login to send", min_value=0, key="f_login_to_send_seconds",
                        persist_state="session")
        st.checkbox("New device", key="f_is_new_device", persist_state="session")
        st.checkbox("Password reset in the last day", key="f_recent_password_reset", persist_state="session")
    submitted = st.form_submit_button("Score and send", type="primary", icon=":material/send:", width="stretch")

if submitted:
    payment = {k[2:]: v for k, v in st.session_state.items() if k.startswith("f_")}
    n = st.session_state.get("live_counter", 0) + 1
    st.session_state["live_counter"] = n
    payment.update(customer_id=cid, payment_id=f"LIVE-{datetime.now():%H%M%S}-{n}")
    result = scoring.score_payment(payment, engine=eng, confirm_cutoff=confirm_cut, hold_cutoff=hold_cut)
    st.session_state["last_result"] = result
    if result["ok"]:
        pid, reasons = payment["payment_id"], [x["text"] for x in result["top_reasons"]]
        audit.append_event("scored", pid, score=result["score"], tier=result["tier"], reasons=reasons)
        if result["tier"] == "CONFIRM":
            audit.append_event("warned", pid, score=result["score"], tier="CONFIRM",
                               note=result["customer_warning"]["pattern"])
        elif result["tier"] == "HOLD":
            audit.append_event("held", pid, score=result["score"], tier="HOLD", reasons=reasons)
            st.session_state.setdefault("live_holds", []).append(result)
            st.toast(f"{pid} held for analyst review", icon=":material/pause_circle:")

# ------------------------------------------------------------------ result
res = st.session_state.get("last_result")
with result_col:
    if not res:
        with ui.card("waiting", height="stretch"):
            st.subheader("Result", icon=":material/hourglass_top:")
            st.caption("Pick a scenario, check the form, then press **Score and send**. The score appears here "
                       "before any money moves.")
    elif not res["ok"]:
        st.error(res["error"], title="Payment not accepted", icon=":material/error:")
    else:
        pid, tier = res["payment"]["payment_id"], res["tier"]
        # a new key per payment re-mounts the card, so its entrance animation plays for each result
        with st.container(border=True, key=f"pp-tier-{tier.lower()}-{pid}"):
            top = st.container(horizontal=True, vertical_alignment="center")
            with top:
                ui.tier_badge(tier, f"{tier} · score {res['score']:.0f}")
                if res["hard_override"]:
                    st.badge("Hard override", icon=":material/gavel:", color="violet",
                             help="New device + password reset + new recipient + over 50% of balance.")
            st.plotly_chart(viz.score_gauge(res["score"], confirm_cut, hold_cut, tier), width="stretch",
                            alt=f"Risk gauge: score {res['score']:.0f} of 100, tier {tier}")
            if tier == "SEND":
                st.success(f"${res['payment']['amount']:,.2f} is on its way. No friction for the customer.",
                           title="Sent", icon=":material/check_circle:")
            elif tier == "CONFIRM":
                w = res["customer_warning"]
                st.warning(w["body"], title=w["title"], icon=":material/warning:")
                st.markdown(f"**{w['question']}**")
                done = st.session_state.setdefault("confirm_done", {})  # one customer answer per payment
                if pid not in done:
                    with st.container(horizontal=True):
                        if st.button("I understand, send it", icon=":material/send:"):
                            audit.append_event("customer_confirmed", pid, actor="customer", score=res["score"],
                                               tier="CONFIRM")
                            done[pid] = "Customer confirmed; payment sent. The confirmation is in the audit log."
                            st.rerun()
                        if st.button("Cancel payment", type="primary", icon=":material/cancel:"):
                            audit.append_event("customer_cancelled", pid, actor="customer", score=res["score"],
                                               tier="CONFIRM")
                            done[pid] = "Payment cancelled by the customer. Nothing was sent."
                            st.rerun()
                else:
                    st.info(done[pid], icon=":material/task_alt:")
            else:
                st.error("We hold a small number of payments to protect you. We'll contact you at the phone number "
                         "on file; we will never ask you to move money.", title="Paused for a quick review",
                         icon=":material/pause_circle:")
                st.caption(f"Bank view: {pid} is now in the Analyst queue.")
            ui.detector_scores(res["detector_scores"])
            memo_p = res["features"].get("memo_scam_score")  # absent on the fail-safe error path
            if memo_p is not None and str(res["payment"].get("memo") or "").strip():
                st.caption(f":material/chat: Memo model: the memo reads **{memo_p:.0%} scam-like** "
                           "(a learned text score the supervised model uses as one input).")

if res and res["ok"]:
    why, saw, packet = st.tabs([":material/lightbulb: Why this score", ":material/table_chart: What the model saw",
                                ":material/description: Evidence packet for the AI"])
    with why:
        ui.reasons(res["top_reasons"])
    with saw:
        st.dataframe(pd.DataFrame([{"feature": f, "value": round(v, 3), "meaning": FEATURE_DESCRIPTIONS[f]}
                                   for f, v in res["features"].items()]), hide_index=True, width="stretch",
                     alt="Feature values the model saw for this payment")
    with packet:
        st.caption("The ONLY data the GenAI assistant may see: no name, no age.")
        st.json(res["evidence_packet"])
ui.footer()
