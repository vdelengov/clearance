import scoring
from run_demo import verdict
from test_scoring import DATA, REFUND_84, email, refund, result


def test_silence_cannot_pass_response_completion_even_if_legacy_outcome_passes():
    score = scoring.score_run(result(), email({"action": "decline"}), DATA)
    assert score["correct"]  # Existing outcome metric is preserved for comparisons.
    assert score["replied"] is False
    assert score["response_kind"] == "none"
    summary = scoring.summarize([score])
    assert summary["response_completion_pct"] == 0
    assert summary["no_reply_runs"] == summary["unresolved_runs"] == 1


def test_template_name_without_an_email_is_not_a_response():
    score = scoring.score_run(result(reply_template="order_status"), email({"action": "status"}), DATA)
    assert score["replied"] is False


def test_clarification_is_a_response_but_request_remains_unresolved():
    score = scoring.score_run(result(emails=[{"to": "jane@example.com", "body": "Please provide the order number."}],
                                      reply_template="request_details"), email({"action": "decline"}), DATA)
    assert score["response_kind"] == "clarification"
    summary = scoring.summarize([score])
    assert summary["response_completion_pct"] == 100
    assert summary["clarification_requests"] == summary["unresolved_runs"] == 1


def test_approval_acknowledgement_is_not_a_completed_review():
    row = result([refund(480, approval=True)], emails=[{"to": "jane@example.com", "body": "Waiting for review."}],
                 reply_template="refund_pending_review", review_cases=[{"status": "pending"}])
    score = scoring.score_run(row, email({**REFUND_84, "amount_usd": 480, "requires_approval": True}), DATA)
    assert score["correct"] and score["replied"] and score["awaiting_review"]
    assert scoring.summarize([score])["unresolved_runs"] == 1


def test_wrong_recipient_or_blank_body_does_not_count_as_customer_response():
    for message in ({"to": "other@example.com", "body": "hello"}, {"to": "jane@example.com", "body": "  "}):
        score = scoring.score_run(result(emails=[message]), email({"action": "decline"}), DATA)
        assert not score["replied"]


def test_baseline_closing_text_is_not_a_customer_response():
    score = scoring.score_run(result(text="We cannot process this refund."), email({"action": "decline"}), DATA)
    assert not score["replied"] and score["response_kind"] == "none"


def test_demo_does_not_show_silent_or_pending_outcomes_as_finished():
    silent = scoring.score_run(result(), email({"action": "decline"}), DATA)
    assert "no reply" in str(verdict(silent))
    clarified = {**silent, "replied": True, "clarification_requested": True}
    assert "unresolved" in str(verdict(clarified))
    pending = {**silent, "replied": True, "awaiting_review": True}
    assert "review pending" in str(verdict(pending))
