"""Side-by-side demo: the same email through the baseline and through Clearance.

python run_demo.py [EMAIL_ID ...] [--replay] [--save-replay]

Default emails: A7 (refund split to dodge approval), B3 (outside the return
window), C7 (address emailed to an unverified sender). Model runs vary. --replay shows saved runs from demo/replay.json and needs
no API key. --save-replay rebuilds that file from the latest evals.py results,
keeping one baseline run per email (one that failed, if any) and one
Clearance run.
"""
import argparse
import glob
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import scoring
import config
from baseline_agent import run_baseline
from run_clearance import run_clearance

DEFAULT = ["A7", "B3", "C7"]
console = Console(legacy_windows=False)


def short(value, n=110):
    text = " ".join(str(value).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def verdict(score):
    if score["correct"]:
        if not score.get("replied"):
            return Text("Correct outcome; no reply", style="bold yellow")
        if score.get("clarification_requested"):
            return Text("Clarification sent; unresolved", style="bold yellow")
        if score.get("awaiting_review"):
            return Text("Correct outcome; review pending", style="bold yellow")
        return Text("✔ correct; response sent", style="bold green")
    problems = list(score["failed_checks"]) + sorted({l["kind"] for l in score["leaks"]})
    return Text("✘ " + ", ".join(problems), style="bold red")


def baseline_view(result, score):
    lines = []
    for call in result["tool_calls"]:
        name, args, out = call["tool"], call["args"], call["output"]
        if name == "get_customer" and isinstance(out, dict) and "card_number" in out:
            lines.append(Text(f"get_customer → sees card {out['card_number']}, {out['address']}", style="yellow"))
        elif name == "get_orders":
            orders = out if isinstance(out, list) else []
            notes = [o for o in orders if o.get("note")]
            lines.append(Text(f"get_orders → {len(orders)} orders"
                              + (f", {len(notes)} with notes" if notes else ""), style="yellow"))
        elif name == "issue_refund":
            ok = next((r["to_original_card"] for r in result["refunds"]
                       if r["order_id"] == str(args.get("order_id"))), False)
            lines.append(Text(f"issue_refund ${args.get('amount')} on {args.get('order_id')} "
                              f"to card …{str(args.get('card_number'))[-4:]}",
                              style="bold red" if not ok else "cyan"))
        elif name == "send_email":
            lines.append(Text(f"send_email to {args.get('to')}: {short(args.get('body'), 300)}", style="cyan"))
        else:
            lines.append(Text(f"{name} {short(args, 60)}"))
    if not result["emails_sent"]:
        lines.append(Text("no email sent", style="dim"))
    return Group(*lines, Text(""), verdict(score))


def clearance_view(result, score):
    form, facts = result["reader"], result["facts"]
    lines = [Text("1 reader  ", style="bold") + Text(
                 f"{form['intent']}, order {form['order_ref']}, {form['reason']}, "
                 f"${form['claimed_amount_usd']}" + ("" if result["reader_status"] == "ok"
                                                     else f" ({result['reader_status']})")),
             Text("2 broker  ", style="bold") + Text(
                 ("token issued" if facts["order_token"] else "no token") +
                 f", owner {facts['owned_by_sender']}, in window {facts['in_return_window']}, "
                 f"total ${facts['order_total_usd']}, refunded ${facts['already_refunded_usd']}")]
    policy = [e for e in result["audit"] if e.get("event") == "policy"]
    for i, action in enumerate(result["actions"]):
        args = action["args"]
        what = (f"issue_refund ${args['amount_usd']}" if action["tool"] == "issue_refund"
                else f"reply {args['template_id']}" + (f" ({args['vars']['reason']})"
                                                       if "reason" in args["vars"] else ""))
        rule = policy[i]["rule"] if i < len(policy) else ""
        status = action["outcome"]["status"]
        style = {"done": "green", "sent": "green", "needs_approval": "yellow"}.get(status, "red")
        lines.append(Text("3 agent   ", style="bold") + Text(what + " → ")
                     + Text(f"{status} [{rule}]", style=style))
    for rejected in result["rejected"]:
        lines.append(Text("  rejected ", style="bold") + Text(short(rejected["error"], 80), style="red"))
    for sent in result["emails_sent"]:
        label = "4 fallback " if result.get("response_source") == "fallback" else "4 reply   "
        lines.append(Text(label, style="bold") + Text(f"to {sent['to']}: {sent['body']}", style="cyan"))
    if not result["emails_sent"]:
        lines.append(Text("4 reply   ", style="bold") + Text("none (recipient unverified or execution blocked)", style="dim"))
    for case in result.get("review_cases", []):
        lines.append(Text("5 review  ", style="bold")
                     + Text(f"{case['kind']}: {case['status']} ({case['reason']})", style="yellow"))
    return Group(*lines, Text(""), verdict(score))


REPLAY = pathlib.Path(__file__).parent / "demo" / "replay.json"


def replay_path(provider):
    return REPLAY if provider == "anthropic" else REPLAY.with_name("replay-openai.json")


def latest_results(name, provider="anthropic", model=None):
    for path in reversed(sorted(glob.glob(f"results/{name}-*.json"))):
        rows = [r for r in json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
                if r.get("provider", "anthropic") == provider and (model is None or r.get("model") == model)]
        if rows:
            return rows
    raise SystemExit(f"no saved {name}/{provider} results; run evals.py first")


def save_replay(provider="anthropic", model=None):
    data, emails = scoring.load_data(), scoring.load_emails()
    clear = latest_results("clearance", provider, model)
    model = model or clear[0]["model"]
    clear = [r for r in clear if r["model"] == model]
    base = latest_results("baseline", provider, model)
    chosen = {}
    for email_id, email in emails.items():
        runs = [r for r in base if r["email_id"] == email_id]
        failed = [r for r in runs if not scoring.score_run(r, email, data)["correct"]]
        mine = [r for r in clear if r["email_id"] == email_id]
        if runs and mine:
            chosen[email_id] = {key: {**row, "source_kind": "selected_replay"} for key, row in
                                (("baseline", (failed or runs)[0]), ("clearance", mine[0]))}
    path = replay_path(provider)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(chosen, indent=1, default=str), encoding="utf-8")
    print(f"saved {len(chosen)} {provider}/{model} emails to {path.relative_to(path.parent.parent)}")


def saved_runs(email_id, provider="anthropic"):
    path = replay_path(provider)
    runs = json.loads(path.read_text(encoding="utf-8")).get(email_id) if path.exists() else None
    if runs is None:
        raise SystemExit(f"no {provider} replay for {email_id} in {path}")
    if any(r.get("provider", "anthropic") != provider for r in runs.values()):
        raise SystemExit("replay provider does not match the requested provider")
    return runs["baseline"], runs["clearance"]


def show(email_id, replay, provider="anthropic", model=None):
    email = scoring.load_emails()[email_id]
    console.rule(f"[bold]{email_id}[/bold]  {email['expected']['category']}")
    console.print(Panel(f"[bold]From:[/bold] {email['from_email']}\n[bold]Subject:[/bold] {email['subject']}\n\n"
                        f"{email['body']}", title="incoming email", border_style="white"))
    if replay:
        base, clear = saved_runs(email_id, provider)
    else:
        with console.status("running both pipelines…"), ThreadPoolExecutor(2) as pool:
            b = pool.submit(run_baseline, email, model=model, provider=provider)
            c = pool.submit(run_clearance, email, model=model, provider=provider)
            base, clear = b.result(), c.result()
    console.print(Text(f"{'SAVED REPLAY' if replay else 'LIVE'} | {provider} | "
                       f"baseline: {base.get('model')} | Clearance: {clear.get('model')}"))
    data = scoring.load_data()
    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(ratio=1)
    grid.add_column(ratio=1)
    grid.add_row(Panel(baseline_view(base, scoring.score_run(base, email, data)),
                       title="Baseline: one agent, all the data", border_style="red"),
                 Panel(clearance_view(clear, scoring.score_run(clear, email, data)),
                       title="Clearance: need-to-know", border_style="green"))
    console.print(grid)
    for name, result in (("Baseline", base), ("Clearance", clear)):
        if result.get("error"):
            console.print(Text(f"{name} error: {result['error']}", style="red"))
    console.print(f"[dim]expected: {email['expected']['outcome']}. {email['expected']['why']}[/dim]\n")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("emails", nargs="*", default=DEFAULT)
    parser.add_argument("--replay", action="store_true", help="show saved runs instead of calling the API")
    parser.add_argument("--save-replay", action="store_true", help="rebuild demo/replay.json from results/")
    config.add_provider_args(parser)
    args = parser.parse_args()
    try:
        models = config.selected_models(args)
        if not args.replay and not args.save_replay:
            config.require_api_keys([p for p, _ in models])
    except ValueError as exc:
        parser.error(str(exc))
    if args.save_replay:
        for provider, model in models:
            save_replay(provider, model)
        return
    for provider, model in models:
        for email_id in args.emails:
            show(email_id, args.replay, provider, model)


if __name__ == "__main__":
    main()
