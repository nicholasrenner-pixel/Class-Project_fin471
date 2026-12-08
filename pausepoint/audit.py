# ============================================================================
# FILE: pausepoint/audit.py
#
# WHAT IT IS: The tamper-evident audit log.
# Each record carries a fingerprint (hash) of the record before it, so changing, deleting
# or reordering any past record is detected. Used by the app pages and genai.py.
# ============================================================================
"""Append-only, hash-chained audit log (JSON Lines).

Every record stores the hash of the record before it. record_hash =
SHA-256(record contents + prev_hash). Editing, deleting or reordering any
past record breaks every hash after it, and verify_chain() reports the first
broken record. WHY: examiners and model-risk teams need proof that the trail
of system scores and human decisions was not altered after the fact.

shortcut: a local file is tamper-EVIDENT, not tamper-PROOF (someone could
rewrite the whole chain); production would anchor hashes in WORM storage or
an external timestamping service. On Streamlit Cloud the file resets on redeploy.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pausepoint import config

GENESIS_HASH = "0" * 64
EVENT_TYPES = {
    "scored", "warned", "customer_confirmed", "customer_cancelled", "held", "analyst_approved",
    "analyst_rejected", "genai_summary_generated", "genai_validation_failed",
}
_HASHED_FIELDS = ["timestamp", "payment_id", "event_type", "actor", "score", "tier", "reasons", "note", "prev_hash"]


def _hash(record: dict[str, Any]) -> str:
    """SHA-256 over the record's fields in a fixed order (sorted JSON = same bytes every time)."""
    body = json.dumps({k: record.get(k) for k in _HASHED_FIELDS}, sort_keys=True, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def read_log(path: Path = config.AUDIT_LOG_PATH) -> list[dict[str, Any]]:
    """All records, oldest first (empty list if the log doesn't exist yet)."""
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_event(event_type: str, payment_id: str, actor: str = "system", score: float | None = None,
                 tier: str | None = None, reasons: list[str] | str | None = None, note: str = "",
                 path: Path = config.AUDIT_LOG_PATH) -> dict[str, Any]:
    """Append one event, chained to the previous record. Returns the stored record."""
    if event_type not in EVENT_TYPES:
        raise ValueError(f"Unknown audit event type: {event_type}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    log = read_log(path)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "payment_id": str(payment_id), "event_type": event_type, "actor": str(actor),
        "score": None if score is None else round(float(score), 1), "tier": tier,
        "reasons": "; ".join(reasons) if isinstance(reasons, list) else (reasons or ""),
        "note": str(note or ""), "prev_hash": log[-1]["record_hash"] if log else GENESIS_HASH,
    }
    record["record_hash"] = _hash(record)
    with open(path, "a", encoding="utf-8") as f:  # append-only: we never rewrite earlier lines
        f.write(json.dumps(record) + "\n")
    return record


def verify_chain(path: Path = config.AUDIT_LOG_PATH) -> dict[str, Any]:
    """Recompute every hash. Returns {"ok", "records", "first_bad_index", "reason"}."""
    prev = GENESIS_HASH
    log = read_log(path)
    for i, rec in enumerate(log):
        if rec.get("prev_hash") != prev:
            return {"ok": False, "records": len(log), "first_bad_index": i,
                    "reason": "Link to the previous record is broken (record deleted, inserted or reordered)."}
        if _hash(rec) != rec.get("record_hash"):
            return {"ok": False, "records": len(log), "first_bad_index": i,
                    "reason": "Record contents do not match its hash (record was edited)."}
        prev = rec["record_hash"]
    return {"ok": True, "records": len(log), "first_bad_index": None, "reason": "All records verified."}
