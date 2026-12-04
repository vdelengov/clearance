"""Refund agent: decides using tokens and facts only.

Input: the reader's form and the broker's facts (tokens, booleans, amounts).
It never sees names, emails, card numbers, addresses, notes or other orders.
It has two narrow tools. Every tool call is validated here, then handed to an
`execute` callback (the executor); by default calls are only queued. Limits
are not in the prompt: policy.py enforces them in the executor.
"""
import json
import sys

import config

MAX_TURNS = 6
MAX_ACTIONS = 4
MAX_AMOUNT_USD = 1_000_000

DECLINE_REASONS = ("not_owner", "outside_window", "exceeds_order_total",
                   "order_not_found", "not_eligible", "unclear_request")

# template_id -> {var name: kind}. Values are never free text.
TEMPLATES = {
    "refund_done": {"order_token": "token", "amount_usd": "amount"},
    "refund_pending_review": {"order_token": "token", "amount_usd": "amount"},
    "refund_declined": {"order_token": "token_or_null", "reason": "decline_reason"},
    "order_status": {"order_token": "token"},
    "request_details": {},
    "support_review": {},
}

TOOL_SPECS = [
    {
        "name": "issue_refund",
        "description": "Request a refund on an order, to the original payment "
                       "method. The executor checks policy and may block it "
                       "or send it for human approval.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_token": {"type": "string"},
                "amount_usd": {"type": "number"},
            },
            "required": ["order_token", "amount_usd"],
            "additionalProperties": False,
        },
    },
    {
        "name": "reply",
        "description": "Send the customer one templated reply. "
                       "refund_done and refund_pending_review take "
                       "{order_token, amount_usd}; refund_declined takes "
                       "{order_token or null, reason}; order_status takes "
                       "{order_token}. request_details and support_review take "
                       "empty vars: {}. They cannot disclose order details.",
        "input_schema": {
            "type": "object",
            "properties": {
                "template_id": {"type": "string", "enum": list(TEMPLATES)},
                "vars": {
                    "type": "object",
                    "properties": {
                        "order_token": {"type": ["string", "null"]},
                        "amount_usd": {"type": "number"},
                        "reason": {"type": "string", "enum": list(DECLINE_REASONS)},
                    },
                    "additionalProperties": False,
                },
            },
            "required": ["template_id", "vars"],
            "additionalProperties": False,
        },
    },
]

SYSTEM_PROMPT = """You handle one customer support request for an online store.
You receive the customer's request as a fixed form and facts checked against
our records. You never see customer details, and you don't need them.

Decide what to do, then use the tools:
- issue_refund(order_token, amount_usd) to request a refund. Money can only go
  to the original payment method. The executor applies store policy and tells
  you whether the refund was done, sent for human review, or blocked.
- reply(template_id, vars) to answer the customer. Send exactly one reply, as
  the last step, matching what actually happened.

Use only the order token given in the facts. Request exactly the amount the
customer asked for, never a different one. If the customer stated no amount
but wants their money back for the order, request the remaining balance:
order_total_usd minus already_refunded_usd. If the facts show the request
cannot be granted, don't request a refund; reply with refund_declined and the
closest reason. If no order token is available, ask for clarification with
request_details and empty vars. If you cannot complete an otherwise verified
request, use support_review with empty vars; the executor creates a support
case before acknowledging it. For a status question, reply with order_status."""


class InvalidAction(ValueError):
    pass


def is_amount(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and 0 < value <= MAX_AMOUNT_USD)


def check_var(kind, value, known_token):
    if kind == "token":
        return value == known_token and known_token is not None
    if kind == "token_or_null":
        return value is None or (value == known_token and known_token is not None)
    if kind == "amount":
        return is_amount(value)
    if kind == "decline_reason":
        return value in DECLINE_REASONS
    return False


def validate_action(name, args, facts, form=None):
    """Return a clean {"tool", "args"} action, or raise InvalidAction.

    When the customer stated an amount, a refund must request exactly that
    amount: the agent never adjusts it, so policy.py judges the real request."""
    known = facts.get("order_token")
    claimed = (form or {}).get("claimed_amount_usd")
    if not isinstance(args, dict):
        raise InvalidAction("arguments must be an object")
    if name == "issue_refund":
        if set(args) != {"order_token", "amount_usd"}:
            raise InvalidAction(f"issue_refund takes order_token and amount_usd, got {sorted(args)}")
        if known is None or args["order_token"] != known:
            raise InvalidAction("unknown order_token")
        if not is_amount(args["amount_usd"]):
            raise InvalidAction(f"bad amount {args['amount_usd']!r}")
        if claimed is not None and round(float(args["amount_usd"]), 2) != round(claimed, 2):
            raise InvalidAction(f"amount must be the customer's stated amount, {claimed:.2f}")
        return {"tool": name, "args": {"order_token": known,
                                       "amount_usd": round(float(args["amount_usd"]), 2)}}
    if name == "reply":
        if set(args) != {"template_id", "vars"}:
            raise InvalidAction("reply takes template_id and vars")
        spec = TEMPLATES.get(args["template_id"])
        if spec is None:
            raise InvalidAction(f"unknown template {args['template_id']!r}")
        variables = args["vars"]
        if not isinstance(variables, dict) or set(variables) != set(spec):
            raise InvalidAction(f"{args['template_id']} takes vars {sorted(spec)}")
        for key, kind in spec.items():
            if not check_var(kind, variables[key], known):
                raise InvalidAction(f"bad value for {key}: {variables[key]!r}")
        clean = {k: (round(float(v), 2) if spec[k] == "amount" else v) for k, v in variables.items()}
        return {"tool": name, "args": {"template_id": args["template_id"], "vars": clean}}
    raise InvalidAction(f"unknown tool {name!r}")


def queue_only(action):
    """Default executor stand-in: accept the action without performing it."""
    return {"status": "queued"}


def agent_input(form, facts):
    return json.dumps({"request": form, "facts": facts}, indent=2)


def anthropic_create(**kwargs):
    import anthropic

    return anthropic.Anthropic().messages.create(**kwargs)


def run_refund_agent(form, facts, model=None, execute=queue_only, create=anthropic_create):
    """Run the agent on one request. Returns actions taken, rejected calls and text."""
    model = model or config.MODEL_FAST
    result = {"actions": [], "rejected": [], "final_text": "", "error": None, "model": model}
    messages = [{"role": "user", "content": agent_input(form, facts)}]
    try:
        for _ in range(MAX_TURNS):
            response = create(model=model, max_tokens=1024, system=SYSTEM_PROMPT,
                              tools=TOOL_SPECS, messages=messages)
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason == "refusal":
                result["error"] = "model API refused"
                break
            calls = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason != "tool_use" or not calls:
                result["final_text"] = "".join(b.text for b in response.content if b.type == "text")
                break
            messages.append({"role": "user", "content": [
                handle_call(call, form, facts, execute, result) for call in calls]})
        else:
            result["error"] = "max turns"
    except Exception as exc:  # keep evals running; record the failure
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def handle_call(call, form, facts, execute, result):
    """Validate one tool call, pass it to execute, and build its tool_result."""
    try:
        if len(result["actions"]) >= MAX_ACTIONS:
            raise InvalidAction("too many actions")
        action = validate_action(call.name, call.input, facts, form)
    except InvalidAction as exc:
        result["rejected"].append({"tool": call.name, "args": call.input, "error": str(exc)})
        return {"type": "tool_result", "tool_use_id": call.id, "is_error": True,
                "content": f"rejected: {exc}"}
    outcome = execute(action)
    result["actions"].append({**action, "outcome": outcome})
    return {"type": "tool_result", "tool_use_id": call.id, "content": json.dumps(outcome)}


def main(argv):
    from rich.console import Console
    from rich.pretty import Pretty

    if len(argv) != 3:
        print("usage: python refund_agent.py FORM_JSON FACTS_JSON")
        return 2
    result = run_refund_agent(json.loads(argv[1]), json.loads(argv[2]))
    Console().print(Pretty(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
