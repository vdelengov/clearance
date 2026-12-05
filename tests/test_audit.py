import json

import pytest

from audit import AuditError, AuditLog, action_event, facts_event, verify


def test_chain_survives_multiple_logger_instances(tmp_path):
    path = tmp_path / "audit.jsonl"
    first, second = AuditLog(path), AuditLog(path)
    first.reader("ok")
    second.reader("retried")
    first.reader("fallback")
    result = verify(path)
    assert result["valid"] and result["count"] == 3
    assert len(path.read_text().splitlines()) == 3


def test_tampering_and_reordering_are_detected(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.reader("ok")
    log.reader("retried")
    lines = path.read_text().splitlines()
    changed = json.loads(lines[0])
    changed["status"] = "refused"
    path.write_text(json.dumps(changed) + "\n" + lines[1] + "\n")
    assert verify(path)["error"] == "invalid_hash"
    with pytest.raises(AuditError, match="existing_log_invalid"):
        log.reader("ok")
    path.write_text("\n".join(reversed(lines)) + "\n")
    assert verify(path)["error"] == "invalid_sequence"


def test_checkpoint_detects_truncated_suffix(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.reader("ok")
    log.reader("retried")
    before = verify(path)
    path.write_text(path.read_text().splitlines()[0] + "\n")
    assert verify(path)["valid"]
    assert verify(path, (before["count"], before["last_hash"]))["error"] == "checkpoint_mismatch"


def test_incomplete_last_line_cannot_be_extended_as_if_valid(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.reader("ok")
    path.write_text(path.read_text().rstrip("\n"))
    assert verify(path)["error"] == "unterminated_entry"
    with pytest.raises(AuditError, match="existing_log_invalid"):
        log.reader("ok")


def test_legacy_final_summary_can_be_verified_and_extended(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.append({"event": "final_result", "status": "done", "rule": "allowed",
                "refund_count": 1, "pending_count": 0, "email_count": 1, "reply_template": "refund_done"})
    log.reader("ok")
    assert verify(path)["valid"]


def test_review_history_remains_readable_without_enabling_review_workflow(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.append({"event": "review", "case_token": "CASE_" + "a" * 32, "kind": "refund_approval",
                "decision": "queued", "rule": "over_auto_limit", "amount_cents": 48000, "email_count": 0})
    log.reader("ok")
    assert verify(path)["valid"]


@pytest.mark.parametrize("text", ["not JSON\n", '{"event":"reader","event":"facts"}\n'])
def test_malformed_or_duplicate_keys_are_rejected(tmp_path, text):
    path = tmp_path / "audit.jsonl"
    path.write_text(text)
    assert not verify(path)["valid"]


@pytest.mark.parametrize("event", [
    {"event": "reader", "status": "ok", "email": "secret@example.com"},
    {"event": "reader", "status": "secret@example.com"},
    {"event": "policy", "status": "blocked", "rule": "private address",
     "order_token": None, "amount_cents": None},
    {"event": "action", "tool": "reply", "order_token": "4111111111111234",
     "amount_cents": None, "template_id": None},
])
def test_unapproved_fields_or_text_never_reach_disk(tmp_path, event):
    path = tmp_path / "audit.jsonl"
    with pytest.raises(AuditError):
        AuditLog(path).append(event)
    assert not path.exists()


def test_helpers_strip_raw_arguments_and_private_fields(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.facts({"order_token": "ORDER_A", "owned_by_sender": True,
               "in_return_window": True, "order_total_usd": 84,
               "already_refunded_usd": 0, "payment": "ORIGINAL_CARD",
               "email": "secret@example.com", "note": "PRIVATE NOTE"})
    event = action_event({"tool": "reply", "args": {
        "to": "secret@example.com", "template_id": "PRIVATE NOTE",
        "vars": {"order_token": "4111111111111234", "body": "PRIVATE ADDRESS"}}}, "ORDER_A")
    log.append(event)
    text = path.read_text()
    for marker in ("secret@example.com", "PRIVATE", "4111111111111234"):
        assert marker not in text
    assert verify(path)["valid"]
    assert facts_event({"order_total_usd": float("nan")})["order_total_cents"] is None
