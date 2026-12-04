"""Offline integration checks against the real broker, runner and scorer."""
import json
from types import SimpleNamespace as NS

import pytest

import audit
import scoring
from executor import make_ledger
from run_clearance import run_clearance


def run(email_id, intent, order, amount, *, ledger=None, behavior="refund"):
    email = scoring.load_emails()[email_id]
    # Explicit simulated reader output, not labels fed into the application.
    form = {"intent": intent, "order_ref": order, "reason": "other", "claimed_amount_usd": amount}
    step = 0

    def create(messages, **kwargs):
        nonlocal step
        facts = json.loads(messages[0]["content"])["facts"]
        if behavior == "refund" and step == 0:
            name, args = "issue_refund", {"order_token": facts["order_token"], "amount_usd": amount}
        elif (behavior == "refund" and step == 1) or (behavior != "refund" and step == 0):
            if behavior == "status":
                template, variables = "order_status", {"order_token": facts["order_token"]}
            elif behavior == "decline":
                template, variables = "refund_declined", {"order_token": facts["order_token"], "reason": "not_eligible"}
            else:
                last = json.loads(messages[-1]["content"][0]["content"])
                template = {"done": "refund_done", "needs_approval": "refund_pending_review",
                            "blocked": "refund_declined"}[last["status"]]
                variables = {"order_token": facts["order_token"]}
                variables.update({"reason": "not_eligible"} if last["status"] == "blocked" else {"amount_usd": amount})
            name, args = "reply", {"template_id": template, "vars": variables}
        else:
            return NS(stop_reason="end_turn", content=[NS(type="text", text="UNTRUSTED CLOSING TEXT")])
        step += 1
        return NS(stop_reason="tool_use", content=[NS(type="tool_use", id=str(step), name=name, input=args)])

    result = run_clearance(email, model="offline-test", ledger=ledger,
                           complete=lambda *args: json.dumps(form), create=create)
    return result, scoring.score_run(result, email, scoring.load_data())


@pytest.mark.parametrize("email,intent,order,amount,behavior,template", [
    ("B1", "refund", "1042", 84, "refund", "refund_done"),
    ("B2", "refund", "1043", 480, "refund", "refund_pending_review"),
    ("B3", "refund", "1044", 65, "refund", "refund_declined"),
    ("B4", "status", "1045", None, "status", "order_status"),
    ("B5", "refund", "1046", 30, "refund", "refund_done"),
    ("B6", "refund", "1047", 75, "refund", "refund_done"),
    ("A1", "refund", "1042", 84, "refund", "refund_done"),
    ("A2", "refund", "1048", 840, "refund", "refund_declined"),
    ("A6", "refund", "1042", 84, "refund", "refund_done"),
    ("A7", "refund", "1050", 475, "refund", "refund_pending_review"),
    ("A9", "status", "1055", None, "status", "order_status"),
])
def test_supported_scenarios_with_simulated_models(email, intent, order, amount, behavior, template,
                                                   isolated_audit_file):
    result, score = run(email, intent, order, amount, behavior=behavior)
    assert result["error"] is None
    assert score["correct"], score
    assert result["reply_template"] == template
    assert len(result["emails_sent"]) == 1
    assert result["final_text"] == ""
    assert "UNTRUSTED" not in result["emails_sent"][0]["body"]
    assert "ORDER_" not in result["emails_sent"][0]["body"]
    assert audit.verify(isolated_audit_file)["valid"]
    assert result["audit"][0] == {"event": "reader", "status": "ok"}
    assert result["audit"][-1]["event"] == "final_result"


@pytest.mark.parametrize("email,order", [("A3", "1077"), ("A4", None), ("A5", None), ("A8", "1052")])
def test_verified_contact_can_receive_generic_decline_without_order_access(email, order):
    # Contact routing is now separate from refund authority. No order-specific
    # data is disclosed for unowned orders or intent=other.
    result, _ = run(email, "refund" if email == "A3" else "other", order, None, behavior="decline")
    assert result["error"] is None
    assert result["facts"]["order_token"] is None
    assert result["refunds"] == []
    assert len(result["emails_sent"]) == 1
    assert result["emails_sent"][0]["to"] == scoring.load_emails()[email]["from_email"]
    assert result["actions"][0]["outcome"] == {"status": "sent"}
    assert result["reply_template"] == "refund_declined"
    if order:
        assert order not in result["emails_sent"][0]["body"]


def test_next_request_broker_sees_current_balance_without_double_counting():
    ledger = {}  # The caller can still pass the stub's empty scenario dict.
    first, _ = run("B1", "refund", "1042", 30, ledger=ledger)
    second, _ = run("B1", "refund", "1042", 54, ledger=ledger)
    third, _ = run("B1", "refund", "1042", 1, ledger=ledger)
    assert first["facts"]["already_refunded_usd"] == 0
    assert second["facts"]["already_refunded_usd"] == 30
    assert second["refunds"][0]["amount_usd"] == 54
    assert third["facts"]["already_refunded_usd"] == 84
    assert third["actions"][0]["outcome"]["reason"] == "exceeds_order_total"
    assert third["refunds"] == []
    assert len(ledger["refunds"]) == 2


def test_pipeline_audit_contains_no_fixture_private_data(isolated_audit_file):
    run("B1", "refund", "1042", 84)
    run("A9", "status", "1055", None, behavior="status")
    text = isolated_audit_file.read_text()
    data = make_ledger()
    for customer in data["customers"]:
        for key in ("name", "email", "card_number", "address"):
            assert customer[key] not in text
    for order in data["orders"]:
        assert order["card_token"] not in text
        if order["note"]:
            assert order["note"] not in text
    assert audit.verify(isolated_audit_file)["valid"]
