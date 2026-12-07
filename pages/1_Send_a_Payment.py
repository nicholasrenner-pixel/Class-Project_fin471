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

ui.header("Send a Payment", "Customer view: every instant payment is scored before it leaves the bank")
confirm_cut, hold_cut = ui.cutoffs()
eng = ui.engine()

# ------------------------------------------------------------------ customer
counts = eng.payments.groupby("customer_id").size()
personal = eng.customers[(eng.customers.segment == "personal")
                         & eng.customers.customer_id.isin(counts[counts >= 15].index)]
cid = st.selectbox("Customer", personal.customer_id.head(60), index=3)
hist = eng.payments[eng.payments.customer_id == cid]
legit = hist[hist.label == 0]
typical = float(legit.amount.median())
balance = max(float(hist.iloc[-1].balance_before - hist.iloc[-1].amount), 500.0)
a, b, c, d = st.columns(4)
a.metric("Usual payment (median)", f"${typical:,.0f}")
b.metric("Payments in last 90 days", len(hist))
c.metric("Usual recipients", len(eng.customers.set_index("customer_id").loc[cid, "usual_payees"]))
d.metric("Available balance", f"${balance:,.0f}")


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
        # early payment of an investment scam: name matches, own device, normal hour -> medium risk, warn the customer
        base.update(payee_name_entered="Northern Plains Asset Partners",
                    payee_registered_name="Northern Plains Asset Partners LLC", payee_account_age_days=40,
                    amount=round(3 * typical, 2), memo="crypto platform fees", hour=19)
    elif name == "Mule ring victim":
        pid, pname = _mule_payee()
        base.update(payee_id=pid, payee_name_entered=pname, amount=round(2 * typical, 2), memo="job deposit return",
                    hour=13)
    elif name == "Look-alike: first rent to a new landlord":
        base.update(payee_name_entered="Riverview Apartments", payee_registered_name="Riverview Property Mgmt LLC",
                    payee_account_age_days=900, amount=round(min(1450.0, 0.6 * balance), 2), memo="first month rent",
                    hour=10)
    return base


PRESETS = ["Normal: pay a usual recipient", "Account takeover", "Impersonation scam ('IRS')",
           "Romance / investment scam", "Mule ring victim", "Look-alike: first rent to a new landlord"]
choice = st.radio("Demo scenario (fills the form; you can still edit it)", PRESETS, horizontal=True)
if st.session_state.get("_preset_for") != (choice, cid):  # new preset or customer -> refill the form
    for k, v in preset(choice).items():
        st.session_state[f"f_{k}"] = v
    st.session_state["_preset_for"] = (choice, cid)
    st.session_state.pop("last_result", None)

# ------------------------------------------------------------------ payment form
with st.form("payment"):
    st.markdown("**Payment details** (rail: instant, final once sent)")
    l, r = st.columns(2)
    l.text_input("Existing recipient ID (blank = new recipient)", key="f_payee_id")
    l.text_input("Recipient name typed by the customer", key="f_payee_name_entered")
    l.text_input("Registered name at recipient's bank (Confirmation-of-Payee lookup)", key="f_payee_registered_name",
                 help="For a new recipient, the name on the account at the receiving bank.")
    l.number_input("Recipient account age (days)", min_value=0, key="f_payee_account_age_days")
    l.text_input("Memo", key="f_memo")
    r.number_input("Amount ($)", min_value=0.0, step=10.0, key="f_amount")
    r.number_input("Balance before payment ($)", min_value=0.0, step=100.0, key="f_balance_before")
    r.slider("Hour of day", 0, 23, key="f_hour")
    r.number_input("Seconds from login to send", min_value=0, key="f_login_to_send_seconds")
    r.checkbox("New device", key="f_is_new_device")
    r.checkbox("Password reset in the last day", key="f_recent_password_reset")
    submitted = st.form_submit_button("Score and send", type="primary")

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

# ------------------------------------------------------------------ result
res = st.session_state.get("last_result")
if res and not res["ok"]:
    st.error(f"Payment not accepted: {res['error']}")
elif res:
    pid = res["payment"]["payment_id"]
    g, info = st.columns([1, 2])
    g.plotly_chart(viz.score_gauge(res["score"], confirm_cut, hold_cut, res["tier"]), width="stretch")
    with info:
        if res["tier"] == "SEND":
            st.success(f"**Sent.** ${res['payment']['amount']:,.2f} is on its way. No friction for the customer.")
        elif res["tier"] == "CONFIRM":
            w = res["customer_warning"]
            with st.container(border=True):
                st.markdown(f"#### {w['title']}")
                st.write(w["body"])
                st.markdown(f"**{w['question']}**")
                done = st.session_state.setdefault("confirm_done", {})  # one customer answer per payment
                y, n_ = st.columns(2)
                if pid not in done and y.button("I understand, send it"):
                    audit.append_event("customer_confirmed", pid, actor="customer", score=res["score"], tier="CONFIRM")
                    done[pid] = "Customer confirmed; payment sent. The confirmation is in the audit log."
                if pid not in done and n_.button("Cancel payment", type="primary"):
                    audit.append_event("customer_cancelled", pid, actor="customer", score=res["score"], tier="CONFIRM")
                    done[pid] = "Payment cancelled by the customer. Nothing was sent."
                if pid in done:
                    st.info(done[pid])
        else:
            st.error("**Paused for a quick review.** We hold a small number of payments to protect you. "
                     "We'll contact you at the phone number on file; we will never ask you to move money.")
            st.caption(f"Bank view: {pid} is now in the Analyst Queue.")
        ds = res["detector_scores"]
        k = st.columns(3)
        k[0].metric("Rules", f"{ds.get('rules', 0):.0f}")
        k[1].metric("Anomaly (Isolation Forest)", f"{ds.get('anomaly', 0):.0f}")
        k[2].metric("Supervised model", f"{ds.get('supervised', 0):.0f}")
        if res["hard_override"]:
            st.warning("Hard override fired: new device + password reset + new recipient + over 50% of balance.")

    st.markdown("**Why this score** (top reasons: rules first, then the model's largest contributions)")
    for reason in res["top_reasons"]:
        st.markdown(f"- {reason['text']}  `{reason['code']}`")
    with st.expander("What the model saw (features)"):
        st.dataframe(pd.DataFrame([{"feature": f, "value": round(v, 3), "meaning": FEATURE_DESCRIPTIONS[f]}
                                   for f, v in res["features"].items()]), hide_index=True, width="stretch")
    with st.expander("Evidence packet (the ONLY data the GenAI assistant may see)"):
        st.json(res["evidence_packet"])
ui.footer()
