# ============================================================================
# FILE: pausepoint/genai.py
#
# WHAT IT IS: The AI assistant that DRAFTS a case summary for the analyst.
# It only sees the evidence packet, its draft is checked before it is shown, and a human
# always makes the final decision. Works without an API key by using a template.
# ============================================================================
"""GenAI analyst assistant: drafts a case summary. It never makes the decision.

Controlled workflow (from the course):
  retrieve evidence -> draft -> VALIDATE -> human approval -> immutable audit record

* Input is ONLY the evidence packet from explain.evidence_packet().
* The draft must be JSON with a citation (field name) for every claim.
* The validator rejects drafts that cite fields not in the packet or quote
  numbers that are not in the packet (a cheap hallucination check). On any
  failure (no key, timeout, bad JSON, failed validation) we show a
  deterministic template summary instead, so the demo always works offline.
* Every attempt's pass/fail goes to the audit log.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from pausepoint import audit, config

SYSTEM_PROMPT = """You are an assistant to a fraud analyst at Prairie Digital Bank reviewing an instant payment \
that was paused before sending. Draft a short case summary for the analyst.

Rules:
- Use ONLY the facts in the evidence packet. Do not invent facts, customer history, laws, or regulations.
- For every claim in key_evidence, set "field" to the exact evidence-packet field name it comes from.
- Only use numbers that appear in the evidence packet, written the same way.
- Do not say fraud is confirmed and do not make a binding decision. You may suggest next steps.
- List what is still unknown in unresolved_questions.
- Remind the analyst that any SAR (Suspicious Activity Report) filing is a separate human compliance judgment.
Keep the summary under 120 words."""

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "key_evidence": {"type": "array", "items": {
            "type": "object",
            "properties": {"claim": {"type": "string"}, "field": {"type": "string"}},
            "required": ["claim", "field"], "additionalProperties": False}},
        "risk_pattern_hypothesis": {"type": "string"},
        "unresolved_questions": {"type": "array", "items": {"type": "string"}},
        "suggested_next_steps": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "key_evidence", "risk_pattern_hypothesis", "unresolved_questions",
                 "suggested_next_steps"],
    "additionalProperties": False,
}

BADGE_AI = "AI draft (validated)"
BADGE_FAILED = "AI draft failed validation, showing template"
BADGE_ERROR = "AI unavailable, showing template"
BADGE_NO_KEY = "Template (no API key)"

# Time windows that feature definitions use ("within 24 hours", "last 7 days"); allowed in text.
_ALLOWED_CONSTANTS = {1.0, 2.0, 7.0, 24.0, 30.0, 90.0}
_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def api_key() -> str | None:
    """ANTHROPIC_API_KEY from the environment, else Streamlit secrets. Never hardcoded."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        return st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:  # noqa: BLE001 - no streamlit / no secrets file: just no key
        return None


def model_name() -> str:
    """Model from ANTHROPIC_MODEL (default in config)."""
    return os.environ.get("ANTHROPIC_MODEL", config.DEFAULT_ANTHROPIC_MODEL)


# ------------------------------------------------------------------ validator

def _packet_numbers(packet: dict[str, Any]) -> set[float]:
    """Every number that appears in the packet, as a value or inside a text value."""
    nums: set[float] = set()
    for v in packet.values():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            nums.add(float(v))
        elif isinstance(v, str):
            nums.update(float(m.replace(",", "")) for m in _NUM_RE.findall(v))
    return nums


def _number_ok(x: float, allowed: set[float]) -> bool:
    """x appears in the packet: exactly, rounded, or as a percentage of a 0-1 ratio."""
    if x in _ALLOWED_CONSTANTS:
        return True
    for a in allowed:
        for cand in (a, a * 100):
            if abs(cand - x) <= max(0.01, 0.005 * abs(cand)) or round(cand) == x or round(cand, 1) == x:
                return True
    return False


def validate(draft: Any, packet: dict[str, Any]) -> list[str]:
    """Problems with a draft (empty list = passed)."""
    if not isinstance(draft, dict):
        return ["Response is not a JSON object."]
    problems = [f"Missing field '{k}'." for k in SCHEMA["required"] if k not in draft]
    if problems:
        return problems
    for ev in draft["key_evidence"]:
        if not isinstance(ev, dict) or ev.get("field") not in packet:
            problems.append(f"Cites a field that is not in the evidence packet: {ev.get('field') if isinstance(ev, dict) else ev}")
    allowed = _packet_numbers(packet)
    text = " ".join([draft["summary"], draft["risk_pattern_hypothesis"],
                     *[str(ev.get("claim", "")) for ev in draft["key_evidence"] if isinstance(ev, dict)]])
    for m in _NUM_RE.findall(text):
        if not _number_ok(float(m.replace(",", "")), allowed):
            problems.append(f"Number '{m}' does not appear in the evidence packet.")
    if re.search(r"fraud (is|was|has been) confirmed|confirmed fraud(ster)?\b", text, re.IGNORECASE):
        problems.append("Draft claims fraud is confirmed.")
    return problems


# ------------------------------------------------------------------ template fallback

def template_summary(packet: dict[str, Any]) -> dict[str, Any]:
    """Deterministic summary built from the same packet (works offline, always passes validation)."""
    reasons = [r for r in str(packet.get("reason_codes", "")).split("; ") if r]
    evidence = [{"claim": f"Payment of ${packet['amount']:,.2f}; PausePoint score {packet['pausepoint_score']} "
                          f"routes it to {packet['tier']}.", "field": "pausepoint_score"}]
    evidence += [{"claim": r, "field": "reason_codes"} for r in reasons[:4]]
    if packet.get("payee_name_match_score", 1) < 0.8:
        evidence.append({"claim": f"Name match score is {packet['payee_name_match_score']}.",
                         "field": "payee_name_match_score"})
    return {
        "summary": (f"Payment {packet['payment_id']} from customer {packet['customer_id']} for "
                    f"${packet['amount']:,.2f} scored {packet['pausepoint_score']} ({packet['tier']}). "
                    f"Main drivers: {'; '.join(reasons[:3]) or 'none recorded'}. This is an alert for review, "
                    "not a finding of wrongdoing."),
        "key_evidence": evidence,
        "risk_pattern_hypothesis": "See reason codes; pattern to be confirmed by the analyst.",
        "unresolved_questions": [
            "Has the customer been contacted through a known phone number to confirm intent?",
            "Does the customer know the recipient personally?",
            "Is there any recent complaint or report linked to this recipient?",
        ],
        "suggested_next_steps": [
            "Call the customer on the number on file (not one supplied in the session).",
            "Review the recipient's recent activity in the Network Explorer.",
            "Record the decision and rationale; any SAR filing is a separate compliance judgment.",
        ],
    }


# ------------------------------------------------------------------ main entry

def _call_claude(packet: dict[str, Any], client: Any | None) -> str:
    """One Messages API call returning the JSON text. Raises on any API problem."""
    model = model_name()
    if client is None:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key(), timeout=config.GENAI_TIMEOUT_SECONDS, max_retries=0)
    kwargs: dict[str, Any] = dict(
        model=model, max_tokens=4000, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": "Evidence packet (JSON):\n" + json.dumps(packet, indent=1)}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    if model in ("claude-sonnet-5-5", "claude-opus-5-5"):
        # if a safety classifier declines, the API retries on a suitable fallback model in the same call
        resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    else:
        resp = client.messages.create(**kwargs)
    if resp.stop_reason == "refusal":
        raise RuntimeError("model declined the request")
    return next(b.text for b in resp.content if b.type == "text")


def generate_summary(packet: dict[str, Any], client: Any | None = None, actor: str = "system",
                     log_path: Path = config.AUDIT_LOG_PATH) -> dict[str, Any]:
    """Draft a case summary. Returns {summary, badge, source, problems}; logs pass/fail to the audit log."""
    pid = packet.get("payment_id", "LIVE")
    if client is None and not api_key():
        return {"summary": template_summary(packet), "badge": BADGE_NO_KEY, "source": "template", "problems": []}
    try:
        draft = json.loads(_call_claude(packet, client))
    except json.JSONDecodeError:
        draft = None
    except Exception as exc:  # noqa: BLE001 - timeout, network, auth, refusal: fall back, never crash
        audit.append_event("genai_validation_failed", pid, actor, note=f"API error: {type(exc).__name__}", path=log_path)
        return {"summary": template_summary(packet), "badge": BADGE_ERROR, "source": "template",
                "problems": [f"{type(exc).__name__}: {exc}"]}
    problems = validate(draft, packet)
    if problems:
        audit.append_event("genai_validation_failed", pid, actor, note=" | ".join(problems)[:500], path=log_path)
        return {"summary": template_summary(packet), "badge": BADGE_FAILED, "source": "template", "problems": problems}
    audit.append_event("genai_summary_generated", pid, actor, note=f"model={model_name()}; validated", path=log_path)
    return {"summary": draft, "badge": BADGE_AI, "source": "ai", "problems": []}
