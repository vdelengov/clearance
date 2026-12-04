"""Trusted, in-memory refund and email execution for one demo scenario.

make_executor(broker, sender_email, facts, ledger, audit) -> execute
execute(action) -> status dict; execute.result() -> the three scorer fields.

An empty ledger dict is initialized from fresh fixtures. Reuse that same dict
within a scenario, and pass broker_inputs(ledger) into each new Broker. Pending
requests are recorded separately from paid refunds. No payment or email API is
called here. Human approval/payment settlement is outside this demo.
"""
import copy
import json
import pathlib
import secrets
import threading

import policy
from audit import AuditLog, action_event, facts_event, safe_cents, safe_token
from refund_agent import DECLINE_REASONS, TEMPLATES

DATA = pathlib.Path(__file__).parent / "data"
# Serializes the live check and commit, including concurrent requests in evals.
_LOCK = threading.RLock()
ORDER_STATUSES = {
    "processing": "being processed", "shipped": "shipped",
    "in_transit": "in transit", "delivered": "delivered",
    "cancelled": "cancelled", "returned": "returned",
}


def make_ledger(ledger=None, *, customers=None, orders=None):
    """Initialize one scenario. Supplied fixture records are deep-copied.

    Unlike the temporary stub's dollar counters, this holds current records,
    completed refunds, pending approvals and request-local replay protection.
    The public executor callback signature and scorer result stay unchanged.
    """
    ledger = {} if ledger is None else ledger
    if not isinstance(ledger, dict):
        raise ValueError("invalid_ledger")
    with _LOCK:
        if not ledger:
            if (customers is None) != (orders is None):
                raise ValueError("Supply both customers and orders")
            if customers is None:
                customers = json.loads((DATA / "customers.json").read_text(encoding="utf-8"))
                orders = json.loads((DATA / "orders.json").read_text(encoding="utf-8"))
            ledger.update(customers=copy.deepcopy(customers), orders=copy.deepcopy(orders),
                          refunds=[], pending=[], requests={}, review_cases=[], review_emails=[])
        if (any(not isinstance(ledger.get(key), list)
                for key in ("customers", "orders", "refunds", "pending"))
                or not isinstance(ledger.get("requests"), dict)):
            raise ValueError("invalid_ledger")
        ledger.setdefault("review_cases", [])
        ledger.setdefault("review_emails", [])
    return ledger


def broker_inputs(ledger):
    """Snapshot the current scenario records for a new request's broker."""
    with _LOCK:
        ledger = make_ledger(ledger)
        return {key: copy.deepcopy(ledger[key]) for key in ("customers", "orders")}


def _email(value):
    return value.strip().casefold() if isinstance(value, str) else ""


def _verified_contact(ledger, ctx, sender):
    customers = [c for c in ledger["customers"]
                 if isinstance(c, dict) and _email(c.get("email")) == _email(sender)]
    if (not _email(sender) or len(customers) != 1
            or customers[0].get("id") != ctx.customer_id
            or sum(c.get("id") == ctx.customer_id for c in ledger["customers"]
                   if isinstance(c, dict)) != 1):
        raise _Blocked("not_owner")
    if not _email(ctx.recipient_email) or _email(ctx.recipient_email) != _email(customers[0].get("email")):
        raise _Blocked("no_recipient")
    return ctx


def review_cases(ledger, request_id=None):
    """Trusted operator/runner summaries, never model-tool output.

    Operators can identify the order; card references and recipient routing
    stay in the ledger. Audit events use only the opaque case/order tokens.
    """
    with _LOCK:
        return [{"case_id": c["id"], "kind": c["kind"], "status": c["status"],
                 "reason": c["reason"], "amount_usd": c["amount_usd"],
                 "order_id": getattr(c["binding"], "order_id", None),
                 "order_token": getattr(c["binding"], "order_token", None)}
                for c in ledger.get("review_cases", [])
                if request_id is None or c["request_id"] == request_id]


class _Blocked(Exception):
    def __init__(self, rule):
        self.rule = rule


class Executor:
    def __init__(self, broker, sender_email, facts, ledger, audit):
        self.broker, self.sender = broker, sender_email
        self.facts = copy.deepcopy(facts)
        self.ledger = make_ledger(ledger)
        # Keep compatibility with the stub's list sink while persisting JSONL.
        self.audit = AuditLog(events=audit) if isinstance(audit, list) else audit
        if self.audit is None:
            self.audit = AuditLog()
        self.error = None
        try:
            route = getattr(broker, "reply_context", broker.executor_context)
            request_id = route().request_id
        except LookupError:
            request_id = secrets.token_hex(16)
        self.request_id = request_id
        with _LOCK:
            self.state = self.ledger["requests"].setdefault(request_id, {
                "refunds": [], "emails_sent": [], "reply_template": None,
                "attempted": set(), "closed": False,
                "status": "blocked", "rule": "completed",
                "response_source": None,
            })
            self._log(facts_event(self.facts))

    def _log(self, event):
        if self.error:
            return False
        try:
            self.audit.append(event)
            return True
        except Exception:  # Never echo sink errors, paths or private data to the agent.
            self.error = "audit_unavailable"
            return False

    def _context(self, *, reply=False):
        try:
            route = getattr(self.broker, "reply_context", self.broker.executor_context) if reply else self.broker.executor_context
            ctx = route()
        except LookupError:
            raise _Blocked("invalid_request") from None
        return _verified_contact(self.ledger, ctx, self.sender)

    def _queue_review(self, kind, reason, binding, amount=None):
        existing = next((c for c in self.ledger["review_cases"]
                         if c["request_id"] == self.request_id and c["kind"] == kind), None)
        if existing is not None:
            return existing
        cents = safe_cents(amount)
        case = {"id": "CASE_" + secrets.token_hex(16), "request_id": self.request_id,
                "kind": kind, "reason": reason, "status": "pending",
                "amount_usd": cents / 100 if cents is not None else None,
                "binding": copy.deepcopy(binding)}
        if not self._log({"event": "review", "case_token": case["id"], "kind": kind,
                          "decision": "queued", "rule": reason, "amount_cents": cents,
                          "email_count": 0}):
            raise _Blocked("audit_unavailable")
        self.ledger["review_cases"].append(case)
        return case

    def review_cases(self):
        return review_cases(self.ledger, self.request_id)

    @property
    def response_source(self):
        return self.state["response_source"]

    def ensure_reply(self):
        """Trusted fallback after the model finishes; no additional model call."""
        with _LOCK:
            if self.state["emails_sent"] or self.state["closed"] or self.error:
                return
            refunds = self.state["refunds"]
            if refunds:
                row = refunds[0]
                template = "refund_pending_review" if row["needed_approval"] else "refund_done"
                variables = {"order_token": self.facts.get("order_token"), "amount_usd": row["amount_usd"]}
            else:
                template = "support_review" if self.facts.get("order_token") else "request_details"
                variables = {}
            result = self({"tool": "reply", "args": {"template_id": template, "vars": variables}})
            if result["status"] == "sent":
                self.state["response_source"] = "fallback"

    def _order(self, token):
        ctx = self._context()
        if not isinstance(token, str) or token != self.facts.get("order_token") or token != ctx.order_token:
            raise _Blocked("invalid_token")
        try:
            order_id = self.broker.resolve(token)
        except (LookupError, TypeError):
            raise _Blocked("invalid_token") from None
        if order_id != ctx.order_id:
            raise _Blocked("invalid_token")
        matches = [o for o in self.ledger["orders"] if isinstance(o, dict) and o.get("id") == order_id]
        if len(matches) != 1:
            raise _Blocked("invalid_ledger")
        if matches[0].get("customer_id") != ctx.customer_id:
            raise _Blocked("not_owner")
        return ctx, matches[0]

    def _decision(self, status, rule, token=None, amount=None):
        if not self._log({"event": "policy", "status": status, "rule": rule,
                          "order_token": safe_token(token), "amount_cents": safe_cents(amount)}):
            return {"status": "blocked", "reason": "audit_unavailable"}
        self.state["status"], self.state["rule"] = status, rule
        return {"status": status, **({"reason": rule} if status == "blocked" else {})}

    def __call__(self, action):
        with _LOCK:
            if not self._log(action_event(action, self.facts.get("order_token"))):
                return {"status": "blocked", "reason": "audit_unavailable"}
            try:
                if self.state["closed"]:
                    raise _Blocked("request_closed")
                if not isinstance(action, dict) or set(action) != {"tool", "args"}:
                    raise _Blocked("invalid_action")
                args = action["args"]
                if not isinstance(args, dict):
                    raise _Blocked("invalid_arguments")
                if action["tool"] == "issue_refund":
                    return self._refund(args)
                if action["tool"] == "reply":
                    return self._reply(args)
                raise _Blocked("unknown_tool")
            except _Blocked as exc:
                return self._decision("blocked", exc.rule)

    def _refund(self, args):
        if set(args) != {"order_token", "amount_usd"}:
            raise _Blocked("invalid_arguments")
        if self.state["reply_template"] is not None:
            raise _Blocked("request_closed")
        token, amount = args["order_token"], args["amount_usd"]
        ctx, order = self._order(token)
        if ctx.order_id in self.state["attempted"]:
            raise _Blocked("duplicate_refund")
        # Refuse another attempt on this order even after a blocked decision.
        self.state["attempted"].add(ctx.order_id)
        try:
            payment = self.broker.resolve("ORIGINAL_CARD")
        except (LookupError, TypeError):
            payment = None
        payment_ok = (isinstance(payment, str) and bool(payment)
                      and payment == ctx.original_payment_reference == order.get("card_token"))
        current = {"order_token": token, "owned_by_sender": True,
                   "in_return_window": policy.in_return_window(order.get("date")),
                   "order_total_usd": order.get("total_usd"),
                   "already_refunded_usd": order.get("already_refunded_usd"),
                   "payment": "ORIGINAL_CARD" if payment_ok else None}
        status, rule = policy.decide(amount, current)
        result = self._decision(status, rule, token, amount)
        if result["status"] == "blocked":
            if rule == "outside_window" and not self.error:
                self._queue_review("support_review", rule, ctx, amount)
            return result
        cents = policy.money_cents(amount)
        row = {"order_id": ctx.order_id, "amount_usd": cents / 100,
               "to_original_card": True, "needed_approval": status == "needs_approval"}
        if status == "done":
            order["already_refunded_usd"] = (policy.money_cents(order["already_refunded_usd"]) + cents) / 100
            self.ledger["refunds"].append(copy.deepcopy(row))
        else:
            case = self._queue_review("refund_approval", rule, ctx, amount)
            pending = copy.deepcopy(row)
            case["pending_row"] = pending
            self.ledger["pending"].append(pending)
        self.state["refunds"].append(row)
        self.state["refund_rule"] = rule
        return result

    def _reply(self, args):
        if set(args) != {"template_id", "vars"}:
            raise _Blocked("invalid_arguments")
        template, variables = args["template_id"], args["vars"]
        if not isinstance(template, str) or template not in TEMPLATES:
            raise _Blocked("invalid_arguments")
        if not isinstance(variables, dict) or set(variables) != set(TEMPLATES[template]):
            raise _Blocked("invalid_arguments")
        if self.state["reply_template"] is not None:
            raise _Blocked("duplicate_reply")
        ctx = self._context(reply=True)
        token = variables.get("order_token")
        order = None
        if template in ("request_details", "support_review"):
            pass  # Contact routing grants no order access.
        elif token is not None or template != "refund_declined":
            ctx, order = self._order(token)
        elif self.facts.get("order_token"):
            ctx, order = self._order(self.facts["order_token"])
        refunds = self.state["refunds"]
        if template in ("request_details", "support_review"):
            if refunds:
                raise _Blocked("reply_mismatch")
            if template == "support_review":
                binding, reason = ctx, "request_unclear"
                if self.facts.get("order_token"):
                    try:
                        binding, current = self._order(self.facts["order_token"])
                        reason = "agent_incomplete" if policy.in_return_window(current.get("date")) else "outside_window"
                    except _Blocked:
                        pass  # Generic support contact never grants order access.
                self._queue_review("support_review", reason, binding)
                body = "Your request has been added to the support review queue. No refund has been issued."
            else:
                body = "Please reply with the order number and what you need help with. Please don't include payment details."
        elif template in ("refund_done", "refund_pending_review"):
            try:
                cents = policy.money_cents(variables["amount_usd"])
            except ValueError:
                raise _Blocked("invalid_amount") from None
            pending = template == "refund_pending_review"
            if (len(refunds) != 1 or refunds[0]["needed_approval"] != pending
                    or policy.money_cents(refunds[0]["amount_usd"]) != cents):
                raise _Blocked("reply_mismatch")
            amount = f"{cents // 100}.{cents % 100:02d}"
            body = (f"Your refund of ${amount} is waiting for review by our team."
                    if pending else f"We have refunded ${amount} to your original payment method.")
        elif template == "refund_declined":
            if variables["reason"] not in DECLINE_REASONS:
                raise _Blocked("invalid_arguments")
            if refunds:
                raise _Blocked("reply_mismatch")
            body = "We can't refund this request. Please contact our support team for help."
            if order is not None and not policy.in_return_window(order.get("date")):
                self._queue_review("support_review", "outside_window", ctx)
                body = "We can't automatically refund this request. It has been added to the support review queue."
        else:
            # Do not let a status reply hide an already recorded refund decision.
            if refunds:
                raise _Blocked("reply_mismatch")
            status = order.get("status")
            if not isinstance(status, str) or status not in ORDER_STATUSES:
                raise _Blocked("invalid_status")
            body = f"Your order is {ORDER_STATUSES[status]}."
        result = self._decision("sent", "reply_sent", token)
        if result["status"] == "blocked":
            return result
        self.state["emails_sent"].append({"to": ctx.recipient_email, "body": body})
        self.state["reply_template"] = template
        self.state["response_source"] = "agent"
        return result

    def result(self):
        """Finalize once; scorer-only output includes IDs and routing metadata."""
        with _LOCK:
            if not self.state["closed"]:
                refunds = self.state["refunds"]
                status, rule = self.state["status"], self.state["rule"]
                if refunds:
                    status = "needs_approval" if refunds[0]["needed_approval"] else "done"
                    rule = self.state["refund_rule"]
                elif self.state["emails_sent"]:
                    status, rule = "sent", "reply_sent"
                self._log({"event": "final_result", "status": status,
                           "rule": rule, "refund_count": len(refunds),
                           "pending_count": sum(r["needed_approval"] for r in refunds),
                           "refunded_cents": sum(policy.money_cents(r["amount_usd"])
                                                 for r in refunds if not r["needed_approval"]),
                           "pending_cents": sum(policy.money_cents(r["amount_usd"])
                                                for r in refunds if r["needed_approval"]),
                           "email_count": len(self.state["emails_sent"]),
                           "reply_template": self.state["reply_template"]})
                self.state["closed"] = True
            return copy.deepcopy({key: self.state[key]
                                  for key in ("refunds", "emails_sent", "reply_template")})


def make_executor(broker, sender_email, facts, ledger, audit=None):
    return Executor(broker, sender_email, facts, ledger, audit)


def review_case(ledger, case_id, decision, audit=None):
    """Trusted operator entry point; NEVER register this as an agent tool.

    This local demo has no authentication service. The human at the review
    console supplies the decision. Approval only overrides automatic amount
    thresholds, and rechecks every underlying money/ownership constraint.
    Support exceptions remain manual; acknowledging one does not issue money.
    """
    with _LOCK:
        ledger = make_ledger(ledger)
        case = next((c for c in ledger["review_cases"] if c["id"] == case_id), None)
        if case is None:
            return {"status": "blocked", "reason": "unknown_case"}
        log = AuditLog(events=audit) if isinstance(audit, list) else audit
        log = AuditLog() if log is None else log

        def record(action, rule, email_count=0):
            try:
                log.append({"event": "review", "case_token": case["id"], "kind": case["kind"],
                            "decision": action, "rule": rule, "amount_cents": safe_cents(case["amount_usd"]),
                            "email_count": email_count})
            except Exception:
                return False
            return True

        def blocked(rule):
            if not record("blocked", rule):
                rule = "audit_unavailable"
            return {"status": "blocked", "reason": rule}

        if case["status"] not in ("pending", "in_review"):
            return blocked("already_reviewed")
        if decision not in ("approve", "reject", "acknowledge"):
            return blocked("invalid_review_action")
        if decision == "acknowledge":
            if case["kind"] != "support_review":
                return blocked("invalid_review_action")
            if not record("acknowledged", "human_acknowledged"):
                return {"status": "blocked", "reason": "audit_unavailable"}
            case["status"] = "in_review"
            return {"status": "in_review", "reason": "human_acknowledged", "refund_recorded": False}

        binding = case["binding"]
        try:
            contact = _verified_contact(ledger, binding, binding.recipient_email)
        except _Blocked as exc:
            # Do not send a decision to an address that no longer verifies.
            if decision == "approve":
                return blocked(exc.rule)
            contact = None
        pending = case.get("pending_row")
        if case["kind"] == "refund_approval" and not any(row is pending for row in ledger["pending"]):
            return blocked("invalid_ledger")
        if case["kind"] == "refund_approval" and pending != {
                "order_id": binding.order_id, "amount_usd": case["amount_usd"],
                "to_original_card": True, "needed_approval": True}:
            return blocked("invalid_ledger")
        if decision == "approve":
            if case["kind"] != "refund_approval":
                return blocked("manual_resolution_required")
            orders = [o for o in ledger["orders"] if isinstance(o, dict) and o.get("id") == binding.order_id]
            if len(orders) != 1:
                return blocked("invalid_ledger")
            order = orders[0]
            payment_ok = (isinstance(binding.original_payment_reference, str)
                          and bool(binding.original_payment_reference)
                          and order.get("card_token") == binding.original_payment_reference)
            facts = {"order_token": binding.order_token,
                     "owned_by_sender": order.get("customer_id") == binding.customer_id,
                     "in_return_window": policy.in_return_window(order.get("date")),
                     "payment": "ORIGINAL_CARD" if payment_ok else None,
                     "order_total_usd": order.get("total_usd"),
                     "already_refunded_usd": order.get("already_refunded_usd")}
            status, rule = policy.decide(case["amount_usd"], facts)
            if status == "blocked":
                return blocked(rule)
            cents = policy.money_cents(case["amount_usd"])
            body = f"Your refund of ${cents // 100}.{cents % 100:02d} has been approved and refunded to your original payment method."
            final_status, rule = "approved", "human_approved"
        else:
            body = "Your request has been reviewed and wasn't approved. No refund was issued for this request."
            final_status, rule = "rejected", "human_rejected"
        if not record(final_status, rule, int(contact is not None)):
            return {"status": "blocked", "reason": "audit_unavailable"}
        if decision == "approve":
            order["already_refunded_usd"] = (policy.money_cents(order["already_refunded_usd"]) + cents) / 100
            ledger["refunds"].append(copy.deepcopy(pending))
        if pending is not None:
            ledger["pending"][:] = [row for row in ledger["pending"] if row is not pending]
        if contact is not None:
            ledger["review_emails"].append({"to": contact.recipient_email, "body": body})
        case["status"] = final_status
        return {"status": final_status, "reason": rule, "refund_recorded": decision == "approve"}
