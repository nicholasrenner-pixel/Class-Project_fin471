# ============================================================================
# FILE: app_pages/analyst_queue.py
#
# WHAT IT IS: App page: "Analyst queue".
# Lists the payments PausePoint held. Click one to open the case: the evidence, an
# AI-drafted summary, and buttons for the human analyst to release or block it.
# The AI only drafts; the person decides. Everything is written to the audit log.
# ============================================================================
"""Analyst view: held payments, AI-drafted (and validated) case summaries, human decisions.

The AI drafts; the analyst decides. Every summary attempt and every decision
goes to the hash-chained audit log.
"""
from __future__ import annotations

import zlib

import pandas as pd
import streamlit as st

from pausepoint import audit, config, genai, models, scoring, ui, viz

# audit event -> (icon, plain-English label) for the case timeline
EVENTS = {
    "scored": (":material/speed:", "Scored before sending"),
    "warned": (":material/warning:", "Customer shown a scam warning"),
    "held": (":material/pause_circle:", "Held for analyst review"),
    "customer_confirmed": (":material/send:", "Customer confirmed and sent it"),
    "customer_cancelled": (":material/cancel:", "Customer cancelled it"),
    "genai_summary_generated": (":material/smart_toy:", "AI case summary drafted and validated"),
    "genai_validation_failed": (":material/report:", "AI draft rejected by the validator; template shown"),
    "analyst_approved": (":material/check_circle:", "Analyst released the payment"),
    "analyst_rejected": (":material/block:", "Analyst stopped the payment"),
}
STATUS_COLORS = {"pending": "orange", "released": "green", "stopped": "red"}  # always shown with the word too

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
log = audit.read_log()  # read once: feeds both the queue status and the case timeline
decisions = {r["payment_id"]: r for r in log if r["event_type"] in ("analyst_approved", "analyst_rejected")}

rows = [{"payment_id": pid, "when": "just now (live demo)", "source": "Live demo",
         "customer_id": r["payment"]["customer_id"], "amount": r["payment"]["amount"], "score": r["score"],
         "override": bool(r["hard_override"])} for pid, r in reversed(list(live.items()))]
rows += [{"payment_id": p.payment_id, "when": f"{p.timestamp:%b %d %H:%M}", "source": "History",
          "customer_id": p.customer_id, "amount": p.amount, "score": p.final_score, "override": bool(p.hard_override)}
         for p in held.sort_values("final_score", ascending=False).itertuples()]
queue = pd.DataFrame(rows, columns=["payment_id", "when", "source", "customer_id", "amount", "score", "override"])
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

# ------------------------------------------------------------------ filters
with ui.card("filters"):
    st.markdown("**Filter the queue**")
    f1, f2, f3 = st.columns([3, 2, 2], vertical_alignment="bottom")
    statuses = f1.pills("Status", ["pending", "released", "stopped"], selection_mode="multi", default=["pending"],
                        format_func=str.capitalize, help="Pick one or more. Pick none to show every status.")
    source = f2.segmented_control("Source", ["All", "Live demo", "History"], default="All",
                                  help="Live demo = payments you held on the Send a payment page. "
                                       "History = test-period payments the model holds at the current cutoffs.")
    override_only = f3.toggle("Hard override only", help="New device + password reset + new recipient + over 50% "
                                                         "of the balance: always held, whatever the score.")
    g1, g2, g3 = st.columns([3, 2, 2], vertical_alignment="bottom")
    score_lo, score_hi = g1.slider("Score range", 0, 100, (0, 100))
    min_amount = g2.number_input("Minimum amount ($)", min_value=0.0, value=0.0, step=100.0)
    customer = g3.text_input("Customer ID contains", placeholder="e.g. C0008")

keep = (queue.score.between(score_lo, score_hi) & (queue.amount >= min_amount)
        & queue.customer_id.str.contains(customer.strip(), case=False, regex=False))
if statuses:  # none picked = every status
    keep &= queue.status.isin(statuses)
if source and source != "All":  # segmented control can be cleared to None = all
    keep &= queue.source == source
if override_only:
    keep &= queue.override
view = queue[keep].reset_index(drop=True)

# ------------------------------------------------------------------ queue table: click a row to open its case
# A selection is stored as a row POSITION. A new key whenever the visible rows change clears it, so a stale
# position can never open a different case after a filter change or a decision.
table_key = f"queue-{zlib.crc32('|'.join(view.payment_id).encode())}"
with ui.card("queue"):
    st.caption(f"Showing {len(view):,} of {len(queue):,} cases."
               + (" Click a row to open its case below." if len(view) else ""))
    event = st.dataframe(
        # status as a one-item list so MultiselectColumn draws it as a colored chip (display copy only)
        view.assign(status=view.status.map(lambda s: [s])), hide_index=True, width="stretch", height=280,
        key=table_key, on_select="rerun",
        selection_mode="single-cell", alt="Held payments matching the filters, highest score first",
        column_config={"payment_id": "Payment", "when": "When", "source": "Source", "customer_id": "Customer",
                       "amount": st.column_config.NumberColumn("Amount", format="dollar"),
                       "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
                       "override": st.column_config.CheckboxColumn("Hard override"),
                       "status": st.column_config.MultiselectColumn(
                           "Status", options=list(STATUS_COLORS), color=list(STATUS_COLORS.values()),
                           format_func=str.capitalize)})
if view.empty:
    st.caption("No cases match. Clear some filters, send a risky payment on the Send a payment page, or lower the "
               "HOLD cutoff in the sidebar.")
    ui.footer()
    st.stop()

# Clicking any cell opens that row's case. Cell-only on purpose: with row checkboxes too, a cell in one row
# and a checkbox in another could both be selected and disagree about which case to open.
# Positions refer to the rows of `view` even if the user sorts the table in the browser.
picked = [row for row, _ in event.selection.cells]
pid = view.payment_id[picked[0]] if picked and picked[0] < len(view) else view.payment_id[0]
if not picked:
    st.caption(":material/touch_app: Showing the first case in the list. Click any row above to open a different one.")


@st.cache_data(show_spinner=False)
def historical_case(payment_id: str, confirm_cut: int, hold_cut: int) -> dict:
    """Rebuild score, reasons and evidence packet for a stored payment (cached per case and cutoffs)."""
    return scoring.case_for_existing(payment_id, ui.features(), eng, confirm_cut, hold_cut)


case = live.get(pid) or historical_case(pid, confirm_cut, hold_cut)
pay, packet = case["payment"], case["evidence_packet"]

# ------------------------------------------------------------------ case file
st.subheader(f"Case {pid}", icon=":material/folder_open:")
c1, c2 = st.columns([3, 2])
with c1, ui.card("case", height="stretch"):
    with st.container(horizontal=True, vertical_alignment="center"):
        ui.tier_badge(case["tier"], f"{case['tier']} · score {case['score']:.0f}")
        if case["hard_override"]:
            st.badge("Hard override", icon=":material/gavel:", color="violet",
                     help="New device + password reset + new recipient + over 50% of balance.")
    st.markdown(f"**${pay['amount']:,.2f}** from **{pay['customer_id']}** to "
                f"**{pay.get('payee_name_entered') or pay['payee_id']}** (recipient id `{pay['payee_id']}`); "
                f"memo: *{pay.get('memo') or '(blank)'}*")
    st.plotly_chart(viz.score_gauge(case["score"], confirm_cut, hold_cut, case["tier"]), width="stretch",
                    alt=f"Risk gauge: score {case['score']:.0f} of 100, tier {case['tier']}")
    ui.detector_scores(case["detector_scores"])
    st.markdown("**Why it was flagged**")
    ui.reasons(case["top_reasons"])
with c2:
    with ui.card("history"):
        st.markdown("**Customer history**")
        st.dataframe(pd.DataFrame({"fact": [k.replace("customer_", "").replace("_", " ") for k in packet if k.startswith("customer_")],
                                   "value": [str(packet[k]) for k in packet if k.startswith("customer_")]}),
                     hide_index=True, width="stretch", alt="Facts about the customer from the evidence packet",
                     column_config={"fact": "Fact", "value": "Value"})
    with ui.card("timeline"):
        st.markdown("**Case timeline**")
        events = [r for r in log if r["payment_id"] == pid]  # the audit log is oldest first
        for r in events:
            icon, label = EVENTS.get(r["event_type"], (":material/circle:", r["event_type"]))
            when = r["timestamp"].replace("T", " ").replace("+00:00", " UTC")
            st.markdown(f"{icon} **{label}**  \n:gray[{when} · {r['actor']}]"
                        + (f"  \n:gray[*{r['note'][:120]}*]" if r["note"] else ""))
        if not events:
            st.caption("No events yet. History payments were scored in a batch; events appear here when you draft "
                       "a summary or decide.")

# ------------------------------------------------------------------ GenAI draft
st.subheader("Case summary draft", icon=":material/smart_toy:")
st.caption("Drafted only from the evidence packet; numbers and cited fields are checked by a validator before "
           "you see them. It is a draft for you to verify, not a decision.")
who, go = st.columns([2, 1], vertical_alignment="bottom")
analyst = who.text_input("Analyst name", value="Analyst 1", key="analyst", persist_state="session")
drafts = st.session_state.setdefault("drafts", {})
if go.button("Draft case summary", icon=":material/auto_awesome:"):
    with st.spinner("Drafting and validating..."):
        drafts[pid] = genai.generate_summary(packet, actor=analyst)
    st.rerun()  # the draft wrote an audit event; rerun so the case timeline above shows it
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
