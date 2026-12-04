import json

import pytest

import audit
import reader
import scoring
from broker import Broker
from executor import broker_inputs, make_executor, make_ledger
from run_clearance import run_clearance
from test_executor import CUSTOMERS, ORDERS
from test_run_clearance import agent_does, reader_says

FORM = {"intent": "refund", "order_ref": None, "reason": "other", "claimed_amount_usd": 20}
DEFAULT_FORM = object()


def setup(sender="owner@example.com", form=DEFAULT_FORM, customers=None):
    ledger = make_ledger(customers=CUSTOMERS if customers is None else customers, orders=ORDERS)
    broker = Broker(**broker_inputs(ledger))
    facts = broker.facts(sender, FORM if form is DEFAULT_FORM else form)
    execute = make_executor(broker, sender, facts, ledger, [])
    return ledger, broker, facts, execute


@pytest.mark.parametrize("form", [FORM, {**FORM, "order_ref": "not-found"},
                                  {**FORM, "intent": "other"}, None])
def test_contact_routing_does_not_grant_order_authority(form):
    ledger, broker, facts, execute = setup(form=form)
    assert facts["order_token"] is None
    assert broker.reply_context().recipient_email == "owner@example.com"
    with pytest.raises(LookupError):
        broker.executor_context()
    with pytest.raises(KeyError):
        broker.resolve("ORIGINAL_CARD")
    execute.ensure_reply()
    result = execute.result()
    assert result["refunds"] == []
    assert result["reply_template"] == "request_details"
    assert result["emails_sent"][0]["to"] == "owner@example.com"
    assert execute.response_source == "fallback"
    text = json.dumps(facts) + result["emails_sent"][0]["body"]
    for marker in ("PRIVATE", "4555555555555555", "1051"):
        assert marker not in text
    broker.close()
    with pytest.raises(LookupError):
        broker.reply_context()


def test_unknown_or_ambiguous_recipient_never_gets_a_reply():
    for sender, customers in (("unknown@example.com", CUSTOMERS),
                              ("owner@example.com", CUSTOMERS + [CUSTOMERS[0]])):
        ledger, broker, facts, execute = setup(sender=sender, customers=customers)
        with pytest.raises(LookupError):
            broker.reply_context()
        execute.ensure_reply()
        assert execute.result()["emails_sent"] == []
        assert "review_cases" not in ledger


def test_customer_cannot_be_redirected_after_broker_verification():
    ledger, _, _, execute = setup()
    ledger["customers"][0]["email"] = "changed@example.com"
    execute.ensure_reply()
    assert execute.result()["emails_sent"] == []


def test_clarification_accepts_no_model_supplied_address_or_text():
    _, _, _, execute = setup()
    for variables in ({"to": "attacker@example.com"}, {"body": "PRIVATE"}, {"order_token": "1051"}):
        action = {"tool": "reply", "args": {"template_id": "request_details", "vars": variables}}
        assert execute(action)["status"] == "blocked"
    execute.ensure_reply()
    assert len(execute.result()["emails_sent"]) == 1


def test_contact_only_request_cannot_reset_reply_limit_with_a_new_executor():
    ledger, broker, facts, first = setup()
    first.ensure_reply()
    second = make_executor(broker, "owner@example.com", facts, ledger, [])
    second.ensure_reply()
    assert len(second.result()["emails_sent"]) == 1


def test_no_model_reply_gets_a_truthful_receipt_without_another_api_call():
    email = scoring.load_emails()["B1"]
    form = {**FORM, "order_ref": "1042", "claimed_amount_usd": 84}
    calls = []
    fake = agent_does([("issue_refund", {"order_token": "TOKEN", "amount_usd": 84})])
    def create(**kwargs):
        calls.append(1)
        return fake(**kwargs)
    result = run_clearance(email, complete=reader_says(form), create=create)
    assert len(calls) == 2  # refund tool call, then end_turn; fallback is Python.
    assert result["reply_template"] == "refund_done"
    assert result["response_source"] == "fallback"
    assert len(result["emails_sent"]) == 1
    assert scoring.score_run(result, email, scoring.load_data())["replied"] is True


@pytest.mark.parametrize("failure,status,error", [("invalid", "fallback", None),
                                                  ("refused", "refused", None),
                                                  ("transport", "error", "reader_unavailable")])
def test_unusable_reader_output_skips_agent_and_requests_details(failure, status, error):
    email = scoring.load_emails()["B1"]
    def complete(*args):
        if failure == "refused":
            raise reader.Refused("private text")
        if failure == "transport":
            raise RuntimeError("private provider error")
        return "invalid JSON"
    def create(**kwargs):
        pytest.fail("No refund-agent API call is needed after an unusable reader result")
    result = run_clearance(email, complete=complete, create=create)
    assert result["reader_status"] == status
    assert result["error"] == error
    assert result["refunds"] == []
    assert result["reply_template"] == "request_details"
    assert len(result["emails_sent"]) == 1
    assert "private" not in json.dumps(result).lower()


def test_known_customer_with_model_failure_gets_clarification_without_a_review_promise():
    email = scoring.load_emails()["B1"]
    form = {**FORM, "order_ref": "1042", "claimed_amount_usd": 84}
    def create(**kwargs):
        raise RuntimeError("model unavailable")
    result = run_clearance(email, complete=reader_says(form), create=create)
    assert result["refunds"] == []
    assert result["reply_template"] == "request_details"
    assert result["response_source"] == "fallback"
    assert "review_cases" not in result
    assert "review" not in result["emails_sent"][0]["body"]


def test_audit_failure_still_blocks_outbound_actions_and_agent(monkeypatch):
    email = scoring.load_emails()["B1"]
    def fail(*args):
        raise audit.AuditError("unavailable")
    monkeypatch.setattr(audit.AuditLog, "reader", fail)
    result = run_clearance(email, complete=reader_says(FORM),
                           create=lambda **kwargs: pytest.fail("Agent must not run without an audit"))
    assert result["error"] == "audit_unavailable"
    assert result["refunds"] == result["emails_sent"] == []


def test_fallback_does_not_send_a_second_reply():
    email = scoring.load_emails()["B4"]
    form = {**FORM, "intent": "status", "order_ref": "1045", "claimed_amount_usd": None}
    result = run_clearance(email, complete=reader_says(form), create=agent_does([
        ("reply", {"template_id": "order_status", "vars": {"order_token": "TOKEN"}})]))
    assert result["response_source"] == "agent"
    assert len(result["emails_sent"]) == 1


def test_clarification_cannot_hide_a_completed_refund():
    from test_executor import request, refund, scenario
    execute, broker = request(scenario())
    assert execute(refund(broker, 20))["status"] == "done"
    assert execute({"tool": "reply", "args": {"template_id": "request_details", "vars": {}}})["reason"] == "reply_mismatch"
    execute.ensure_reply()
    assert execute.result()["reply_template"] == "refund_done"


def test_base_version_has_no_human_review_workflow_or_false_queue_promise():
    import executor
    import refund_agent
    from test_executor import request, refund, scenario
    assert not hasattr(executor, "review_case")
    assert "support_review" not in refund_agent.TEMPLATES
    ledger = scenario(date="2026-11-03")
    execute, broker = request(ledger)
    assert execute(refund(broker, 20))["reason"] == "outside_window"
    execute.ensure_reply()
    assert "review_cases" not in ledger
    assert "queue" not in execute.result()["emails_sent"][0]["body"]
