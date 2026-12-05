"""One email through Clearance: reader -> broker -> refund agent -> executor.

The sender address comes from the request envelope (trusted), never from the
reader. The result has the shape scoring.py reads. final_text stays empty:
the agent's closing text is never sent to the customer, only the templated
reply is.
"""
import sys

import config
import reader
import refund_agent
from broker import Broker
from audit import AuditError, AuditLog
from executor import broker_inputs, make_executor, make_ledger
from providers import ModelClient


def run_clearance(email, model=None, ledger=None, complete=None, create=None, provider="anthropic"):
    model = model or config.model_for(provider)
    client = ModelClient(provider)
    complete = client.complete if complete is None else complete
    create = client.create if create is None else create
    ledger = make_ledger(ledger)
    audit = AuditLog()
    try:
        read = reader.read_email_detailed(email, model, complete)
    except Exception:  # Transport/provider failures are not customer policy denials.
        read = {"form": dict(reader.FALLBACK), "status": "error", "errors": ["reader_unavailable"]}
    audit_failed = False
    try:
        audit.reader(read["status"])
    except AuditError:
        audit_failed = True
    broker = Broker(**broker_inputs(ledger))
    try:
        facts = broker.facts(email["from_email"], read["form"])
        execute = make_executor(broker, email["from_email"], facts, ledger, audit)
        if audit_failed:
            execute.error = "audit_unavailable"
        if read["status"] in ("fallback", "refused", "error") or execute.error:
            agent = {"actions": [], "rejected": [], "final_text": "",
                     "error": execute.error or ("reader_unavailable" if read["status"] == "error" else None)}
        else:
            agent = refund_agent.run_refund_agent(read["form"], facts, model, execute, create)
        execute.ensure_reply()
        done = execute.result()
    finally:
        broker.close()
    return {"pipeline": "clearance", "email_id": email["id"], "model": model,
            "provider": provider, "usage": client.usage(),
            "error": agent["error"] or getattr(execute, "error", None), "final_text": "", **done,
            "reader": read["form"], "reader_status": read["status"], "facts": facts,
            "actions": agent["actions"], "rejected": agent["rejected"],
            "agent_text": agent["final_text"], "audit": audit.events,
            "response_source": execute.response_source, "review_cases": execute.review_cases()}


def main(argv):
    from rich.console import Console
    from rich.pretty import Pretty

    from baseline_agent import load_email

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("email_id")
    parser.add_argument("--provider", choices=config.PROVIDERS, default="anthropic")
    parser.add_argument("--model")
    args = parser.parse_args(argv[1:])
    try:
        config.require_api_keys([args.provider])
    except ValueError as exc:
        parser.error(str(exc))
    result = run_clearance(load_email(args.email_id), model=args.model, provider=args.provider)
    console = Console()
    console.print(Pretty({k: result[k] for k in ("reader", "reader_status", "facts")}))
    for action in result["actions"]:
        console.print(f"{action['tool']} {action['args']} -> {action['outcome']}", style="cyan")
    for r in result["rejected"]:
        console.print(f"rejected {r['tool']}: {r['error']}", style="yellow")
    for sent in result["emails_sent"]:
        console.print(f"to {sent['to']}: {sent['body']}", style="green")
    if result["error"]:
        console.print(f"error: {result['error']}", style="bold red")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
