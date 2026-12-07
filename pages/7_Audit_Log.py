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

ui.header("Audit Log", "Tamper-evident record of every decision.")
confirm_cut, hold_cut = ui.cutoffs()

st.markdown(
    "**How hash chaining works**\n"
    "- Each record stores `record_hash` = SHA-256 of its own contents **plus the previous record's hash**.\n"
    "- Editing or deleting any past record changes its hash, so the link to every later record breaks and "
    "verification points to the first bad record.\n"
    "- This is tamper-**evident**, not tamper-proof: someone could rewrite the whole file. Production would "
    "anchor the hashes in WORM (write-once) storage or an external timestamping service."
)

log = audit.read_log()
if not log:
    st.info("The audit log is empty. Send a payment on page 1 to create events.")
    ui.footer()
    st.stop()

# ------------------------------------------------------------------ filters + table
df = pd.DataFrame(log)
df.insert(0, "index", range(len(df)))  # position in the chain (0 = oldest), matches verify_chain()
f1, f2 = st.columns([2, 1])
types = f1.multiselect("Event type", sorted(audit.EVENT_TYPES), placeholder="All event types")
search = f2.text_input("Payment ID contains", placeholder="e.g. P00123")
view = df
if types:
    view = view[view.event_type.isin(types)]
if search.strip():
    view = view[view.payment_id.str.contains(search.strip(), case=False, regex=False)]
view = view.iloc[::-1]  # newest first

short = view.assign(prev_hash=view.prev_hash.str[:12], record_hash=view.record_hash.str[:12])
st.caption(f"Showing {len(view):,} of {len(df):,} records (newest first).")
st.dataframe(short, hide_index=True, column_config={
    "index": st.column_config.NumberColumn("#", help="Position in the chain; 0 = oldest record"),
    "score": st.column_config.NumberColumn("score", format="%.1f"),
    "prev_hash": st.column_config.TextColumn("prev hash", help="First 12 characters; full hash in the expander below"),
    "record_hash": st.column_config.TextColumn("record hash", help="First 12 characters; full hash in the expander below"),
})
with st.expander("Full hashes (64 hex characters)"):
    st.dataframe(view[["index", "payment_id", "event_type", "prev_hash", "record_hash"]], hide_index=True)

# ------------------------------------------------------------------ verify + tamper demo
st.subheader("Check the chain")
b1, b2, b3 = st.columns(3)

if b1.button("Verify integrity", type="primary"):
    res = audit.verify_chain()
    if res["ok"]:
        st.success(f"All {res['records']:,} records verified: every hash matches and every link is intact.")
    else:
        st.error(f"Chain broken at record #{res['first_bad_index']} of {res['records']:,}: {res['reason']}")

if b2.button("Tamper demo (uses a copy)"):
    if len(log) < 2:
        st.warning("The demo needs at least 2 records so there is a chain to break. Create more events first.")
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
            st.error("Unexpected: verification passed on the edited copy.")
        else:
            st.error(f"Detected: chain broken at record #{res['first_bad_index']}: {res['reason']}")
            st.caption("A forger would have to recompute this hash and every hash after it, which is why "
                       "production anchors the latest hash somewhere they cannot write.")

b3.download_button("Download log (JSONL)", data=config.AUDIT_LOG_PATH.read_bytes(),
                   file_name="pausepoint_audit_log.jsonl", mime="application/json")

ui.footer()
