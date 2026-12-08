# ============================================================================
# FILE: tests/test_audit_genai.py
#
# WHAT IT IS: Automated test (run with `pytest`).
# Checks that the audit log catches tampering and that the AI summary checker and its
# no-API-key fallback behave. Makes no real AI calls.
# ============================================================================
"""Audit log tamper-evidence + GenAI validator / fallback behaviour (no real API calls)."""
import json
from types import SimpleNamespace

import pytest

from pausepoint import audit, genai

PACKET = {"payment_id": "PMT000123", "customer_id": "C0003", "payee_id": "P00042", "amount": 1800.0,
          "pausepoint_score": 90.9, "tier": "HOLD", "payee_name_match_score": 0.21, "pct_of_balance": 0.91,
          "reason_codes": "Amount is more than 3x this customer's usual; First payment to this recipient",
          "customer_median_payment": 74.5}


def test_verify_chain_detects_edit_and_delete(tmp_path):
    log = tmp_path / "audit.jsonl"
    for i in range(5):
        audit.append_event("scored", f"P{i}", score=10 * i, tier="SEND", path=log)
    assert audit.verify_chain(log)["ok"]

    lines = log.read_text().splitlines()
    rec = json.loads(lines[2]); rec["score"] = 0.0          # someone "fixes" a score
    lines[2] = json.dumps(rec)
    log.write_text("\n".join(lines) + "\n")
    v = audit.verify_chain(log)
    assert not v["ok"] and v["first_bad_index"] == 2

    lines = [l for i, l in enumerate(log.read_text().splitlines()) if i != 2]  # or deletes it
    log.write_text("\n".join(lines) + "\n")
    v = audit.verify_chain(log)
    assert not v["ok"] and v["first_bad_index"] == 2


def test_unknown_event_type_rejected(tmp_path):
    with pytest.raises(ValueError):
        audit.append_event("deleted_evidence", "P1", path=tmp_path / "a.jsonl")


def test_template_passes_its_own_validator():
    assert genai.validate(genai.template_summary(PACKET), PACKET) == []


@pytest.mark.parametrize("draft,expected", [
    ("not json", "not a JSON object"),
    ({"summary": "x"}, "Missing field"),
])
def test_validator_rejects_malformed(draft, expected):
    assert any(expected in p for p in genai.validate(draft, PACKET))


def _draft(**over):
    d = {"summary": "Payment of $1,800.00 sends 91% of the balance; name match 0.21.",
         "key_evidence": [{"claim": "Name match is 0.21", "field": "payee_name_match_score"}],
         "risk_pattern_hypothesis": "Possible impersonation scam.", "unresolved_questions": ["Who called?"],
         "suggested_next_steps": ["Call customer"]}
    d.update(over)
    return d


def test_validator_accepts_grounded_draft():
    assert genai.validate(_draft(), PACKET) == []


def test_validator_rejects_invented_field_and_number():
    bad = _draft(summary="Customer lost $5,000 last year.",
                 key_evidence=[{"claim": "Prior SAR on file", "field": "sar_history"}])
    problems = genai.validate(bad, PACKET)
    assert any("sar_history" in p for p in problems) and any("5,000" in p for p in problems)


def test_validator_rejects_confirmed_fraud_language():
    assert genai.validate(_draft(risk_pattern_hypothesis="Fraud is confirmed."), PACKET)


class FakeClient:
    """Mimics the SDK response shape: .content[*].type/.text and .stop_reason."""

    def __init__(self, text):
        resp = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)])
        self.messages = self.beta = SimpleNamespace(messages=None)
        create = lambda **kw: resp  # noqa: E731
        self.messages = SimpleNamespace(create=create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


def test_good_ai_draft_is_used_and_logged(tmp_path):
    log = tmp_path / "a.jsonl"
    r = genai.generate_summary(PACKET, client=FakeClient(json.dumps(_draft())), log_path=log)
    assert r["badge"] == genai.BADGE_AI and r["source"] == "ai"
    assert audit.read_log(log)[-1]["event_type"] == "genai_summary_generated"


def test_hallucinated_ai_draft_falls_back_to_template_and_is_logged(tmp_path):
    log = tmp_path / "a.jsonl"
    r = genai.generate_summary(PACKET, client=FakeClient(json.dumps(_draft(summary="Sent $9,999 before."))), log_path=log)
    assert r["badge"] == genai.BADGE_FAILED and r["source"] == "template"
    assert audit.read_log(log)[-1]["event_type"] == "genai_validation_failed"


def test_no_api_key_uses_template(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(genai, "api_key", lambda: None)
    r = genai.generate_summary(PACKET)
    assert r["badge"] == genai.BADGE_NO_KEY
