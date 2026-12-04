import copy
import io
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from rich.console import Console

from audit import verify
from executor import review_case, review_cases
from refund_agent import InvalidAction, validate_action
from review import run_console
from test_executor import FakeBroker, refund, request, scenario


def pending(ledger=None, amount=120):
    ledger = scenario() if ledger is None else ledger
    execute, broker = request(ledger)
    assert execute(refund(broker, amount))["status"] == "needs_approval"
    execute.ensure_reply()
    execute.result()
    return ledger, execute.review_cases()[0], broker


def test_operator_can_approve_once_after_broker_is_closed():
    ledger, case, broker = pending()
    broker.closed = True
    assert ledger["orders"][0]["already_refunded_usd"] == 0
    result = review_case(ledger, case["case_id"], "approve")
    assert result == {"status": "approved", "reason": "human_approved", "refund_recorded": True}
    assert ledger["orders"][0]["already_refunded_usd"] == 120
    assert len(ledger["refunds"]) == len(ledger["review_emails"]) == 1
    assert ledger["pending"] == []
    assert ledger["review_emails"][0]["to"] == "owner@example.com"
    assert "$120.00" in ledger["review_emails"][0]["body"]
    assert review_cases(ledger)[0]["status"] == "approved"
    assert review_case(ledger, case["case_id"], "approve")["reason"] == "already_reviewed"
    assert len(ledger["refunds"]) == len(ledger["review_emails"]) == 1


def test_reject_clears_pending_without_moving_money():
    ledger, case, _ = pending()
    assert review_case(ledger, case["case_id"], "reject")["status"] == "rejected"
    assert ledger["pending"] == ledger["refunds"] == []
    assert ledger["orders"][0]["already_refunded_usd"] == 0
    assert review_case(ledger, case["case_id"], "approve")["reason"] == "already_reviewed"


@pytest.mark.parametrize("change,reason", [
    ({"customer_id": "C2"}, "not_owner"),
    ({"card_token": "DIFFERENT_CARD"}, "invalid_payment"),
    ({"already_refunded_usd": 450}, "exceeds_order_total"),
    ({"date": "2026-11-03"}, "outside_window"),
    ({"total_usd": float("nan")}, "invalid_facts"),
])
def test_human_approval_cannot_bypass_current_safety_checks(change, reason):
    ledger, case, _ = pending()
    ledger["orders"][0].update(change)
    before = copy.deepcopy(ledger["orders"])
    result = review_case(ledger, case["case_id"], "approve")
    assert result == {"status": "blocked", "reason": reason}
    assert ledger["orders"] == before
    assert len(ledger["pending"]) == 1
    assert ledger["refunds"] == ledger["review_emails"] == []


def test_changed_contact_blocks_approval_and_never_redirects_email():
    ledger, case, _ = pending()
    ledger["customers"][0]["email"] = "attacker@example.com"
    assert review_case(ledger, case["case_id"], "approve")["status"] == "blocked"
    assert ledger["review_emails"] == []


def test_concurrent_humans_cannot_settle_same_case_twice():
    ledger, case, _ = pending()
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: review_case(ledger, case["case_id"], "approve"), range(2)))
    assert sorted(r["status"] for r in results) == ["approved", "blocked"]
    assert ledger["orders"][0]["already_refunded_usd"] == 120


def test_second_pending_case_rechecks_balance_after_first_is_approved():
    ledger = scenario(total=200)
    _, first, _ = pending(ledger, 120)
    _, second, _ = pending(ledger, 120)
    assert review_case(ledger, first["case_id"], "approve")["status"] == "approved"
    assert review_case(ledger, second["case_id"], "approve")["reason"] == "exceeds_order_total"
    assert ledger["orders"][0]["already_refunded_usd"] == 120


def test_changed_pending_record_cannot_be_approved_as_a_different_payment():
    ledger, case, _ = pending()
    ledger["pending"][0]["amount_usd"] = 480
    assert review_case(ledger, case["case_id"], "approve")["reason"] == "invalid_ledger"
    assert ledger["orders"][0]["already_refunded_usd"] == 0


def test_late_return_is_visible_for_support_without_a_money_override():
    ledger = scenario(date="2026-11-03")
    execute, broker = request(ledger)
    assert execute(refund(broker, 20))["reason"] == "outside_window"
    execute.ensure_reply()
    result = execute.result()
    case = execute.review_cases()[0]
    assert case["kind"] == "support_review" and case["reason"] == "outside_window"
    assert result["reply_template"] == "support_review"
    assert "review queue" in result["emails_sent"][0]["body"]
    assert review_case(ledger, case["case_id"], "approve")["reason"] == "manual_resolution_required"
    assert review_case(ledger, case["case_id"], "acknowledge")["status"] == "in_review"
    assert review_cases(ledger)[0]["status"] == "in_review"
    assert ledger["refunds"] == ledger["pending"] == []


def test_review_audit_and_public_summary_exclude_private_routing(isolated_audit_file):
    ledger, case, _ = pending()
    review_case(ledger, case["case_id"], "approve")
    text = isolated_audit_file.read_text() + json.dumps(review_cases(ledger))
    for private in ("owner@example.com", "other@example.com", "PRIVATE_PROCESSOR_TOKEN",
                    "PRIVATE NAME", "PRIVATE ADDRESS", "PRIVATE NOTE", "4555555555555555"):
        assert private not in text
    assert verify(isolated_audit_file)["valid"]
    events = [json.loads(line) for line in isolated_audit_file.read_text().splitlines()]
    reviews = [e for e in events if e["event"] == "review"]
    assert [e["decision"] for e in reviews] == ["queued", "approved"]
    assert all(e["case_token"] == case["case_id"] for e in reviews)


def test_model_has_no_approval_tool():
    ledger = scenario()
    broker = FakeBroker(ledger)
    with pytest.raises(InvalidAction):
        validate_action("approve_review", {"case_id": "CASE_A"}, broker.facts)


@pytest.mark.parametrize("template", ["request_details", "support_review"])
def test_generic_reply_cannot_hide_a_completed_refund(template):
    ledger = scenario()
    execute, broker = request(ledger)
    assert execute(refund(broker, 20))["status"] == "done"
    assert execute({"tool": "reply", "args": {"template_id": template, "vars": {}}})["reason"] == "reply_mismatch"
    execute.ensure_reply()
    assert execute.result()["reply_template"] == "refund_done"


def test_audit_failure_blocks_human_settlement():
    class Fails:
        def append(self, event):
            raise OSError("private error")
    ledger, case, _ = pending()
    assert review_case(ledger, case["case_id"], "approve", audit=Fails())["reason"] == "audit_unavailable"
    assert ledger["orders"][0]["already_refunded_usd"] == 0
    assert review_cases(ledger)[0]["status"] == "pending"


def test_console_requires_operator_choice_and_shows_result():
    ledger, _, _ = pending()
    output = io.StringIO()
    answers = iter(["1", "approve", "q"])
    run_console(ledger, ask=lambda _: next(answers), console=Console(file=output, force_terminal=False))
    assert "approved: human_approved" in output.getvalue()
    assert "simulated" in output.getvalue()
    assert ledger["orders"][0]["already_refunded_usd"] == 120
