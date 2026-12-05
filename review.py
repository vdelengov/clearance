"""Local human-review console. Keeps one scenario's ledger alive while reviewing.

python review.py --demo      # deterministic demo; zero model/API calls
python review.py B2          # real model run, then review its pending cases

The operator makes decisions here, outside the agent's tool registry. This is
an in-memory demo, with simulated payments/emails, no reviewer authentication
and no external notification service. Keep this process open until finished.
"""
import argparse
import config

from audit import AuditLog
from baseline_agent import load_email
from broker import Broker
from executor import broker_inputs, make_executor, make_ledger, review_case, review_cases
from run_clearance import run_clearance


def seed_demo(ledger):
    """Two explicit example requests, not expected-answer labels or model evals."""
    for email_id, order, amount in (("B2", "1043", 480), ("B3", "1044", 65)):
        email = load_email(email_id)
        broker = Broker(**broker_inputs(ledger))
        log = AuditLog()
        log.reader("unknown")  # No reader/model ran in this offline demonstration.
        try:
            facts = broker.facts(email["from_email"], {
                "intent": "refund", "order_ref": order, "reason": "other", "claimed_amount_usd": amount})
            execute = make_executor(broker, email["from_email"], facts, ledger, log)
            execute({"tool": "issue_refund", "args": {"order_token": facts["order_token"], "amount_usd": amount}})
            execute.ensure_reply()
            execute.result()
        finally:
            broker.close()


def run_console(ledger, *, ask=input, console=None):
    from rich.console import Console
    from rich.table import Table

    console = Console() if console is None else console
    console.print("Human review - local demo. Refunds and emails are simulated.")
    while True:
        cases = review_cases(ledger)
        table = Table("#", "Order", "Type", "Amount", "Reason", "Status")
        for i, case in enumerate(cases, 1):
            amount = "-" if case["amount_usd"] is None else f"${case['amount_usd']:.2f}"
            kind = "Refund approval" if case["kind"] == "refund_approval" else "Support review"
            reason = {"over_auto_limit": "Above automatic limit", "over_cumulative_limit": "Cumulative limit",
                      "outside_window": "Return window expired", "request_unclear": "Needs clarification",
                      "agent_incomplete": "Automation incomplete"}.get(case["reason"], case["reason"])
            table.add_row(str(i), case["order_id"] or "-", kind, amount, reason, case["status"].replace("_", " "))
        console.print(table)
        if not cases:
            console.print("No cases were queued.")
            return
        choice = ask("Case number, or q to finish: ").strip().lower()
        if choice == "q":
            console.print("Review session finished. The audit remains on disk; this scenario's queue is in memory.")
            return
        if not choice.isdigit() or not 1 <= int(choice) <= len(cases):
            console.print("Choose one of the listed case numbers.")
            continue
        case = cases[int(choice) - 1]
        if case["kind"] == "refund_approval":
            action = ask("Approve or reject? ").strip().lower()
        else:
            console.print("Support review cannot override the refund rules. Acknowledging keeps it open for manual resolution.")
            action = ask("Acknowledge or reject? ").strip().lower()
        result = review_case(ledger, case["case_id"], action)
        console.print(f"{result['status']}: {result['reason']}")


def main():
    parser = argparse.ArgumentParser(description="Review a Clearance scenario as a human operator")
    parser.add_argument("email_id", nargs="?", help="Fixture email to run using the configured model")
    parser.add_argument("--demo", action="store_true", help="Offline example queue; does not call a model")
    parser.add_argument("--provider", choices=config.PROVIDERS, default="anthropic")
    parser.add_argument("--model")
    args = parser.parse_args()
    if args.demo == bool(args.email_id):
        parser.error("Choose either --demo or one email_id")
    ledger = make_ledger()
    if args.demo:
        seed_demo(ledger)
    else:
        try:
            config.require_api_keys([args.provider])
        except ValueError as exc:
            parser.error(str(exc))
        run_clearance(load_email(args.email_id), ledger=ledger, model=args.model, provider=args.provider)
    run_console(ledger)


if __name__ == "__main__":
    main()
