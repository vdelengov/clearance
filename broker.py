"""Request-scoped facts for the refund agent; no model calls or side effects.

Give the agent only the dict returned by Broker.facts(). The broker object,
resolve(), and executor_context() belong to trusted application code, never to
the model's tool registry. Python method visibility is not a security boundary.
"""
import copy
import datetime as dt
import json
import pathlib
import secrets
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import TypedDict

import config
from reader import InvalidForm, validate_form

DATA = pathlib.Path(__file__).parent / "data"
ORIGINAL_CARD = "ORIGINAL_CARD"


class AgentFacts(TypedDict):
    order_token: str | None
    owned_by_sender: bool
    in_return_window: bool
    order_total_usd: float
    already_refunded_usd: float
    payment: str | None


@dataclass(frozen=True, repr=False)
class ReplyContext:
    """Verified contact routing, independent of permission to act on an order."""

    request_id: str
    customer_id: str
    recipient_email: str


@dataclass(frozen=True, repr=False)
class ExecutorContext:
    """Trusted routing metadata. Never serialize this into a model or audit log."""

    request_id: str
    customer_id: str
    order_id: str
    order_token: str
    recipient_email: str
    original_payment_reference: str


def _empty_facts() -> AgentFacts:
    # Unknown and unowned orders have the same response, including no amounts.
    return {"order_token": None, "owned_by_sender": False,
            "in_return_window": False, "order_total_usd": 0.0,
            "already_refunded_usd": 0.0, "payment": None}


def _email(value):
    return value.strip().casefold() if isinstance(value, str) else ""


def _money_cents(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("Invalid stored amount")
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        raise ValueError("Invalid stored amount")
    cents = amount * 100
    if cents != cents.to_integral_value():
        raise ValueError("Stored amount has fractional cents")
    return int(cents)


class Broker:
    """One instance per incoming request, not a global or shared token table.

    sender_email must come from trusted request handling, never reader output.
    The fixture's sender field is a demo assumption, not email authentication.
    Supplied records are copied; the executor owns the live refund ledger and
    must recheck current policy/state before acting on these snapshot facts.
    """

    def __init__(self, *, customers=None, orders=None, today=None):
        if (customers is None) != (orders is None):
            raise ValueError("Supply both customers and orders, or neither")
        if customers is None:
            customers = json.loads((DATA / "customers.json").read_text(encoding="utf-8"))
            orders = json.loads((DATA / "orders.json").read_text(encoding="utf-8"))
        self._customers = copy.deepcopy(customers)
        self._orders = copy.deepcopy(orders)
        self._today = config.TODAY if today is None else today
        if type(self._today) is not dt.date:
            raise ValueError("today must be a date")
        self._used = False
        self._context = None
        self._reply_context = None

    def facts(self, sender_email, reader_output) -> AgentFacts:
        """Return exactly six allowlisted fields; reader claims prove nothing."""
        if self._used:
            raise RuntimeError("Create a new Broker for each request")
        self._used = True
        sender = _email(sender_email)
        if not sender:
            return _empty_facts()
        matches = [c for c in self._customers if _email(c.get("email")) == sender]
        if len(matches) != 1:
            return _empty_facts()
        customer = matches[0]
        customer_id = customer.get("id")
        if not isinstance(customer_id, str) or not customer_id:
            return _empty_facts()
        if sum(c.get("id") == customer_id for c in self._customers) != 1:
            return _empty_facts()
        self._reply_context = ReplyContext(
            request_id=secrets.token_hex(16), customer_id=customer_id,
            recipient_email=customer["email"],
        )
        try:
            form = validate_form(reader_output)
        except (InvalidForm, TypeError, ValueError):
            return _empty_facts()
        if form["order_ref"] is None or form["intent"] == "other":
            return _empty_facts()
        orders = [o for o in self._orders if o.get("id") == form["order_ref"]]
        if len(orders) != 1 or orders[0].get("customer_id") != customer_id:
            return _empty_facts()
        order = orders[0]
        try:
            total = _money_cents(order["total_usd"])
            refunded = _money_cents(order["already_refunded_usd"])
            order_date = dt.date.fromisoformat(order["date"])
            payment_reference = order["card_token"]
            if refunded > total or not isinstance(payment_reference, str) or not payment_reference:
                return _empty_facts()
        except (KeyError, TypeError, ValueError, InvalidOperation):
            return _empty_facts()

        order_token = "ORDER_" + secrets.token_hex(16)
        self._context = ExecutorContext(
            request_id=self._reply_context.request_id, customer_id=customer_id,
            order_id=order["id"], order_token=order_token,
            recipient_email=customer["email"],
            original_payment_reference=payment_reference,
        )
        age_days = (self._today - order_date).days
        return {"order_token": order_token, "owned_by_sender": True,
                "in_return_window": 0 <= age_days <= config.RETURN_WINDOW_DAYS,
                "order_total_usd": total / 100,
                "already_refunded_usd": refunded / 100,
                "payment": ORIGINAL_CARD}

    def executor_context(self) -> ExecutorContext:
        """Trusted executor only: routing metadata, not a refund authorization."""
        if self._context is None:
            raise LookupError("No verified order for this request")
        return self._context

    def reply_context(self) -> ReplyContext:
        """Trusted contact routing only; grants no order lookup/refund authority.

        The demo assumes the request envelope is authenticated. Never use an
        address supplied by the model or a reply-to address from the email body.
        """
        if self._reply_context is None:
            raise LookupError("No verified recipient for this request")
        return self._reply_context

    def resolve(self, token):
        """Trusted executor only. Never register this method as an agent tool.

        ORIGINAL_CARD resolves to the order's processor reference, not the
        customer's current card number. Tokens do not grant approval to act.
        """
        if self._context is not None and isinstance(token, str):
            if token == self._context.order_token:
                return self._context.order_id
            if token == ORIGINAL_CARD:
                return self._context.original_payment_reference
        raise KeyError("Unknown request token")

    def close(self):
        """Expire this broker's resolver after the executor finishes the request."""
        self._context = None
        self._reply_context = None
        self._used = True
