"""Analyst view: held payments, AI-drafted (and validated) case summaries, human decisions.

The AI drafts; the analyst decides. Every summary attempt and every decision
goes to the hash-chained audit log.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from pausepoint import audit, config, genai, models, scoring, ui

ui.header("Analyst queue", "Held payments wait here for a human decision", icon=":material/inbox:")
confirm_cut, hold_cut = ui.cutoffs()
if "flash" in st.session_state:  # message from the decision made just before the rerun
    flash = st.session_state.pop("flash")
    st.success(flash, title="Decision recorded", icon=":material/task_alt:")
    st.toast(flash, icon=":material/task_alt:")
eng = ui.engine()
S = ui.scored()

# ------------------------------------------------------------------ build the queue
test = S[S.day > config.TRAIN_END_DAY].copy()
test["tier"] = models.tier_for(test.final_score, test.hard_override, confirm_cut, hold_cut)
held = test[test.tier == "HOLD"]
live = {r["payment"]["payment_id"]: r for r in st.session_state.get("live_holds", [])}
decisions = {r["payment_id"]: r for r in audit.read_log() if r["event_type"] in ("analyst_approved", "analyst_rejected")}

rows = [{"payment_id": pid, "when": "just now (live demo)", "customer_id": r["payment"]["customer_id"],
         "amount": r["payment"]["amount"], "score": r["score"]} for pid, r in reversed(list(live.items()))]
rows += [{"payment_id": p.payment_id, "when": f"{p.timestamp:%b %d %H:%M}", "customer_id": p.customer_id,
          "amount": p.amount, "score": p.final_score} for p in held.sort_values("final_score", ascending=False).itertuples()]
queue = pd.DataFrame(rows)
queue["status"] = queue.payment_id.map(
    lambda p: {"analyst_approved": "released", "analyst_rejected": "stopped"}.get(decisions.get(p, {}).get("event_type"), "pending"))

days = config.N_DAYS - config.TRAIN_END_DAY
ui.kpis("queue-kpis", [
    {"label": "Cases in queue", "value": len(queue), "icon": ":material/inbox:"},
    {"label": "Pending", "value": int((queue.status == "pending").sum()), "icon": ":material/pending_actions:"},
    {"label": "Holds per day (test period)", "value": f"{len(held) / days:.1f}", "icon": ":material/pause_circle:"},
    {"label": "Analyst cost per day", "value": f"${len(held) / days * config.ANALYST_REVIEW_COST:,.0f}",
     "icon": ":material/payments:", "help": f"${config.ANALYST_REVIEW_COST:.0f} per review (course figure)"},
])

only_pending = st.toggle("Show pending only", value=True)
view = queue[queue.status == "pending"] if only_pending else queue
with ui.card("queue"):
    st.dataframe(view, hide_index=True, width="stretch", height=240, alt="Held payments waiting for review, highest score first",
                 column_config={"payment_id": "Payment", "when": "When", "customer_id": "Customer",
                                "amount": st.column_config.NumberColumn("Amount", format="dollar"),
                                "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
                                "status": "Status"})
if view.empty:
    st.caption("No cases to show. Send a risky payment on page 1, or lower the HOLD cutoff in the sidebar.")
    ui.footer()
    st.stop()

pid = st.selectbox("Open case", view.payment_id, icon=":material/folder_open:")


@st.cache_data(show_spinner=False)
def historical_case(payment_id: str) -> dict:
    """Rebuild score, reasons and evidence packet for a stored payment (cached per case)."""
    return scoring.case_for_existing(payment_id, ui.features(), eng)


case = live.get(pid) or historical_case(pid)
pay, packet = case["payment"], case["evidence_packet"]

# ------------------------------------------------------------------ case file
st.subheader(f"Case {pid}", icon=":material/folder_open:")
c1, c2 = st.columns([3, 2])
with c1, ui.card("case", height="stretch"):
    st.markdown(f"**${pay['amount']:,.2f}** from **{pay['customer_id']}** to "
                f"**{pay.get('payee_name_entered') or pay['payee_id']}** (recipient id `{pay['payee_id']}`); "
                f"memo: *{pay.get('memo') or '(blank)'}*")
    st.markdown(f"PausePoint score **{case['score']:.0f}** -> {ui.tier_md(case['tier'])}"
                + (" :violet-badge[Hard override]" if case["hard_override"] else ""))
    st.markdown("**Reason codes**")
    for r in case["top_reasons"]:
        st.markdown(f"- {r['text']}  `{r['code']}`")
with c2, ui.card("history", height="stretch"):
    st.markdown("**Customer history**")
    st.dataframe(pd.DataFrame({"fact": [k.replace("customer_", "").replace("_", " ") for k in packet if k.startswith("customer_")],
                               "value": [str(packet[k]) for k in packet if k.startswith("customer_")]}),
                 hide_index=True, width="stretch", alt="Facts about the customer from the evidence packet",
                 column_config={"fact": "Fact", "value": "Value"})

# ------------------------------------------------------------------ GenAI draft
st.subheader("Case summary draft", icon=":material/smart_toy:")
st.caption("Drafted only from the evidence packet; numbers and cited fields are checked by a validator before "
           "you see them. It is a draft for you to verify, not a decision.")
who, go = st.columns([2, 1], vertical_alignment="bottom")
analyst = who.text_input("Analyst name", value=st.session_state.get("analyst", "Analyst 1"))
st.session_state["analyst"] = analyst
drafts = st.session_state.setdefault("drafts", {})
if go.button("Draft case summary", icon=":material/auto_awesome:"):
    with st.spinner("Drafting and validating..."):
        drafts[pid] = genai.generate_summary(packet, actor=analyst)
if pid in drafts:
    d = drafts[pid]
    badge = {"ai": st.success, "template": st.info}[d["source"]]
    badge(d["badge"], icon=":material/smart_toy:")
    if d["problems"]:
        with st.expander("Why the AI draft was rejected", icon=":material/info:"):
            for p in d["problems"]:
                st.write(f"- {p}")
    s = d["summary"]
    with ui.card("draft"):
        st.write(s["summary"])
        st.markdown("**Key evidence** (each claim cites the packet field it came from)")
        for ev in s["key_evidence"]:
            st.markdown(f"- {ev['claim']}  `{ev['field']}`")
        st.markdown(f"**Pattern hypothesis:** {s['risk_pattern_hypothesis']}")
        q, n = st.columns(2)
        q.markdown("**Unresolved questions**\n" + "\n".join(f"- {x}" for x in s["unresolved_questions"]))
        n.markdown("**Suggested next steps**\n" + "\n".join(f"- {x}" for x in s["suggested_next_steps"]))

# ------------------------------------------------------------------ human decision
st.subheader("Decision", icon=":material/gavel:")
with ui.card("decision"):
    if pid in decisions:
        dec = decisions[pid]
        st.info(f"Already decided: **{dec['event_type'].replace('analyst_', '')}** by {dec['actor']} at "
                f"{dec['timestamp']}. Note: {dec['note']}  (record hash `{dec['record_hash'][:12]}...`)",
                icon=":material/task_alt:")
    else:
        note = st.text_area("Decision note (required): what did you verify, and why?")
        refer = st.checkbox("Refer to the BSA/AML team for SAR consideration",
                            help="A SAR is a separate human compliance judgment, never an automatic result of a score.")
        choice = None
        with st.container(horizontal=True):
            if st.button("Approve: release payment", icon=":material/check_circle:"):
                choice = "analyst_approved"
            if st.button("Reject: stop payment", type="primary", icon=":material/cancel:"):
                choice = "analyst_rejected"
        if choice and not note.strip():
            st.warning("Please write a decision note first; the audit trail needs the rationale.",
                       icon=":material/edit_note:")
        elif choice:
            full_note = note.strip() + (" | Referred to BSA/AML for SAR consideration." if refer else "")
            rec = audit.append_event(choice, pid, actor=analyst, score=case["score"], tier=case["tier"],
                                     reasons=[r["text"] for r in case["top_reasons"]], note=full_note)
            st.session_state["flash"] = f"Decision on {pid} recorded (audit hash `{rec['record_hash'][:12]}...`)."
            st.rerun()

# Ground truth is hidden from analysts; revealing it is for demo Q&A and validation only.
if not pid.startswith("LIVE") and st.toggle("Reveal synthetic ground truth (demo only)"):
    truth = S.set_index("payment_id").loc[pid]
    st.caption(f"Label: **{'fraud' if truth.label else 'legitimate'}**, scenario: `{truth.scenario_type}`")
ui.footer()
