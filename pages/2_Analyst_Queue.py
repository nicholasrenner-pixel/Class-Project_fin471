"""Analyst view: held payments, AI-drafted (and validated) case summaries, human decisions.

The AI drafts; the analyst decides. Every summary attempt and every decision
goes to the hash-chained audit log.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from pausepoint import audit, config, genai, models, scoring, ui

ui.header("Analyst Queue", "Held payments wait here for a human decision")
confirm_cut, hold_cut = ui.cutoffs()
if "flash" in st.session_state:  # message from the decision made just before the rerun
    st.success(st.session_state.pop("flash"))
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
m = st.columns(4)
m[0].metric("Cases in queue", len(queue))
m[1].metric("Pending", int((queue.status == "pending").sum()))
m[2].metric("Holds per day (test period)", f"{len(held) / days:.1f}")
m[3].metric("Analyst cost per day", f"${len(held) / days * config.ANALYST_REVIEW_COST:,.0f}",
            help=f"${config.ANALYST_REVIEW_COST:.0f} per review (course figure)")

only_pending = st.toggle("Show pending only", value=True)
view = queue[queue.status == "pending"] if only_pending else queue
st.dataframe(view, hide_index=True, width="stretch", height=240,
             column_config={"amount": st.column_config.NumberColumn(format="$%.2f"),
                            "score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f")})
if view.empty:
    st.info("No cases to show. Send a risky payment on page 1, or lower the HOLD cutoff in the sidebar.")
    ui.footer()
    st.stop()

pid = st.selectbox("Open case", view.payment_id)


@st.cache_data(show_spinner=False)
def historical_case(payment_id: str) -> dict:
    """Rebuild score, reasons and evidence packet for a stored payment (cached per case)."""
    return scoring.case_for_existing(payment_id, ui.features(), eng)


case = live.get(pid) or historical_case(pid)
pay, packet = case["payment"], case["evidence_packet"]

# ------------------------------------------------------------------ case file
st.subheader(f"Case {pid}")
c1, c2 = st.columns([3, 2])
with c1:
    st.markdown(f"**${pay['amount']:,.2f}** from **{pay['customer_id']}** to "
                f"**{pay.get('payee_name_entered') or pay['payee_id']}** (recipient id `{pay['payee_id']}`); "
                f"memo: *{pay.get('memo') or '(blank)'}*")
    st.markdown(f"PausePoint score **{case['score']:.0f}** -> **{case['tier']}**"
                + ("  (hard override)" if case["hard_override"] else ""))
    st.markdown("**Reason codes**")
    for r in case["top_reasons"]:
        st.markdown(f"- {r['text']}  `{r['code']}`")
with c2:
    st.markdown("**Customer history**")
    st.dataframe(pd.DataFrame({"fact": [k.replace("customer_", "").replace("_", " ") for k in packet if k.startswith("customer_")],
                               "value": [str(packet[k]) for k in packet if k.startswith("customer_")]}),
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ GenAI draft
st.markdown("#### Case summary draft")
st.caption("Drafted only from the evidence packet; numbers and cited fields are checked by a validator before "
           "you see them. It is a draft for you to verify, not a decision.")
analyst = st.text_input("Analyst name", value=st.session_state.get("analyst", "Analyst 1"))
st.session_state["analyst"] = analyst
drafts = st.session_state.setdefault("drafts", {})
if st.button("Draft case summary"):
    with st.spinner("Drafting and validating..."):
        drafts[pid] = genai.generate_summary(packet, actor=analyst)
if pid in drafts:
    d = drafts[pid]
    badge = {"ai": st.success, "template": st.info}[d["source"]]
    badge(d["badge"])
    if d["problems"]:
        with st.expander("Why the AI draft was rejected"):
            for p in d["problems"]:
                st.write(f"- {p}")
    s = d["summary"]
    st.write(s["summary"])
    st.markdown("**Key evidence** (each claim cites the packet field it came from)")
    for ev in s["key_evidence"]:
        st.markdown(f"- {ev['claim']}  `{ev['field']}`")
    st.markdown(f"**Pattern hypothesis:** {s['risk_pattern_hypothesis']}")
    q, n = st.columns(2)
    q.markdown("**Unresolved questions**\n" + "\n".join(f"- {x}" for x in s["unresolved_questions"]))
    n.markdown("**Suggested next steps**\n" + "\n".join(f"- {x}" for x in s["suggested_next_steps"]))

# ------------------------------------------------------------------ human decision
st.markdown("#### Decision")
if pid in decisions:
    dec = decisions[pid]
    st.info(f"Already decided: **{dec['event_type'].replace('analyst_', '')}** by {dec['actor']} at "
            f"{dec['timestamp']}. Note: {dec['note']}  (record hash `{dec['record_hash'][:12]}...`)")
else:
    note = st.text_area("Decision note (required): what did you verify, and why?")
    refer = st.checkbox("Refer to the BSA/AML team for SAR consideration",
                        help="A SAR is a separate human compliance judgment, never an automatic result of a score.")
    a_col, r_col = st.columns(2)
    choice = None
    if a_col.button("Approve: release payment"):
        choice = "analyst_approved"
    if r_col.button("Reject: stop payment", type="primary"):
        choice = "analyst_rejected"
    if choice and not note.strip():
        st.warning("Please write a decision note first; the audit trail needs the rationale.")
    elif choice:
        full_note = note.strip() + (" | Referred to BSA/AML for SAR consideration." if refer else "")
        rec = audit.append_event(choice, pid, actor=analyst, score=case["score"], tier=case["tier"],
                                 reasons=[r["text"] for r in case["top_reasons"]], note=full_note)
        st.session_state["flash"] = f"Decision on {pid} recorded (audit hash `{rec['record_hash'][:12]}...`)."
        st.rerun()

# Ground truth is hidden from analysts; revealing it is for demo Q&A and validation only.
if not pid.startswith("LIVE") and st.toggle("Reveal synthetic ground truth (demo only)"):
    truth = S.set_index("payment_id").loc[pid]
    st.write(f"Label: **{'fraud' if truth.label else 'legitimate'}**, scenario: `{truth.scenario_type}`")
ui.footer()
