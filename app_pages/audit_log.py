# ============================================================================
# FILE: app_pages/audit_log.py
#
# WHAT IT IS: App page: "Audit log".
# Shows every score, warning, hold and analyst decision in a tamper-evident log, checks
# that no record was changed, and demonstrates (on a copy) that an edit gets caught.
# ============================================================================
"""Audit Log: every score, warning, hold, analyst decision and GenAI draft, in a hash-chained file.

WHY: examiners and model-risk teams need proof that the record of system scores and human
decisions was not changed after the fact. This page shows the log, verifies the chain, and
demonstrates (on a COPY, never the real log) that editing one record is detected.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from pausepoint import audit, config, ui

ui.header("Audit log", "Tamper-evident record of every decision.", icon=":material/receipt_long:")
confirm_cut, hold_cut = ui.cutoffs()

with ui.card("how"):
    st.subheader("How hash chaining works", icon=":material/link:")
    st.markdown(
        "- Each record stores `record_hash` = SHA-256 of its own contents **plus the previous record's hash**.\n"
        "- Editing or deleting any past record changes its hash, so the link to every later record breaks and "
        "verification points to the first bad record."
    )
    st.caption("This is tamper-evident, not tamper-proof: someone could rewrite the whole file. Production would "
               "anchor the hashes in WORM (write-once) storage or an external timestamping service.")

log = audit.read_log()
if not log:
    st.info("Send a payment on the Send a payment page to create events.", title="The audit log is empty",
            icon=":material/inbox:")
    ui.footer()
    st.stop()

# ------------------------------------------------------------------ filters + table
df = pd.DataFrame(log)
df.insert(0, "index", range(len(df)))  # position in the chain (0 = oldest), matches verify_chain()
with ui.card("records"):
    st.subheader("Records", icon=":material/list_alt:")
    f1, f2 = st.columns([2, 1])
    types = f1.multiselect("Event type", sorted(audit.EVENT_TYPES), placeholder="All event types")
    search = f2.text_input("Payment ID contains", placeholder="e.g. P00123")
    view = df
    if types:
        view = view[view.event_type.isin(types)]
    if search.strip():
        view = view[view.payment_id.str.contains(search.strip(), case=False, regex=False)]
    view = view.iloc[::-1]  # newest first

    short = view.assign(prev_hash=view.prev_hash.str[:12], record_hash=view.record_hash.str[:12],
                        event_type=view.event_type.str.replace("_", " "))
    st.caption(f"Showing {len(view):,} of {len(df):,} records (newest first).")
    st.dataframe(short, hide_index=True, width="stretch",
                 alt=f"Audit records, newest first; {len(view):,} shown with shortened hashes", column_config={
        "index": st.column_config.NumberColumn("#", help="Position in the chain; 0 = oldest record", width="small"),
        "event_type": st.column_config.TextColumn("Event", width="medium"),
        "score": st.column_config.NumberColumn("score", format="%.1f"),
        "prev_hash": st.column_config.TextColumn("prev hash", width="small",
                                                 help="First 12 characters; full hash in the expander below"),
        "record_hash": st.column_config.TextColumn("record hash", width="small",
                                                   help="First 12 characters; full hash in the expander below"),
    })
    with st.expander("Full hashes (64 hex characters)", icon=":material/info:"):
        st.dataframe(view[["index", "payment_id", "event_type", "prev_hash", "record_hash"]], hide_index=True,
                     width="stretch", alt="Full 64-character hashes for the records shown",
                     column_config={"prev_hash": st.column_config.TextColumn("prev hash", width="large"),
                                    "record_hash": st.column_config.TextColumn("record hash", width="large")})

# ------------------------------------------------------------------ verify + tamper demo
with ui.card("check"):
    st.subheader("Check the chain", icon=":material/verified:")
    with st.container(horizontal=True):
        verify = st.button("Verify integrity", type="primary", icon=":material/verified_user:")
        tamper = st.button("Tamper demo (uses a copy)", icon=":material/edit_off:")
        st.download_button("Download log (JSONL)", data=config.AUDIT_LOG_PATH.read_bytes(),
                           file_name="pausepoint_audit_log.jsonl", mime="application/json",
                           icon=":material/download:")
        st.download_button("Download log (CSV)", data=df.to_csv(index=False), file_name="pausepoint_audit_log.csv",
                           mime="text/csv", icon=":material/download:", on_click="ignore")

    if verify:
        res = audit.verify_chain()
        if res["ok"]:
            st.success(f"All {res['records']:,} records verified: every hash matches and every link is intact.",
                       title="Chain intact", icon=":material/check_circle:")
            st.toast("Audit chain verified", icon=":material/check_circle:")
        else:
            st.error(f"Chain broken at record #{res['first_bad_index']} of {res['records']:,}: {res['reason']}",
                     title="Chain broken", icon=":material/error:")
            st.toast("Audit chain broken", icon=":material/error:")

    if tamper:
        if len(log) < 2:
            st.warning("The demo needs at least 2 records so there is a chain to break. Create more events first.",
                       title="Not enough records", icon=":material/warning:")
        else:
            target = len(log) // 2  # edit a record in the middle so there are records before AND after it
            forged = [dict(r) for r in log]
            old = forged[target]["score"]
            forged[target]["score"] = 0.0 if old else 99.0  # e.g. someone lowers a risk score after the fact
            with tempfile.TemporaryDirectory() as tmp:
                copy_path = Path(tmp) / "audit_log_copy.jsonl"
                copy_path.write_text("".join(json.dumps(r) + "\n" for r in forged), encoding="utf-8")
                res = audit.verify_chain(copy_path)
            st.markdown(f"In a temporary **copy** we changed record #{target}'s score from `{old}` to "
                        f"`{forged[target]['score']}` without recomputing its hash. The real log is untouched.")
            if res["ok"]:
                st.error("Verification passed on the edited copy.", title="Unexpected result",
                         icon=":material/error:")
            else:
                st.error(f"Chain broken at record #{res['first_bad_index']}: {res['reason']}",
                         title="Tampering detected", icon=":material/gpp_bad:")
                st.toast("Tampering detected in the copy", icon=":material/gpp_bad:")
                st.caption("A forger would have to recompute this hash and every hash after it, which is why "
                           "production anchors the latest hash somewhere they cannot write.")

ui.footer()
