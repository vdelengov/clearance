"""Allowlisted JSONL audit events with a verifiable SHA-256 chain.

This is a single-process demo log, not immutable storage. An independently
retained (count, last_hash) checkpoint is needed to detect suffix truncation.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import secrets
import threading

import policy

DEFAULT_PATH = pathlib.Path(__file__).with_name("audit.jsonl")
GENESIS = "0" * 64
DOMAIN = b"clearance-audit-v1\n"
TOKEN = re.compile(r"ORDER_(?:[a-f0-9]{32}|[A-Z])\Z")
HEX32 = re.compile(r"[a-f0-9]{32}\Z")
HEX64 = re.compile(r"[a-f0-9]{64}\Z")
# Read historical review events when switching back to the no-review version.
# Accepting this schema does not enable a queue or operator actions.
CASE_TOKEN = re.compile(r"CASE_[a-f0-9]{32}\Z")
STATUSES = {"done", "needs_approval", "blocked", "sent"}
READER_STATUSES = {"ok", "retried", "fallback", "refused", "error", "unknown"}
TEMPLATES = {"refund_done", "refund_pending_review", "refund_declined", "order_status",
             "request_details", "support_review"}
RULES = policy.RULES | {
    "invalid_action", "unknown_tool", "invalid_arguments", "invalid_token",
    "invalid_request", "duplicate_refund", "duplicate_reply", "request_closed",
    "reply_mismatch", "invalid_status", "no_recipient", "invalid_ledger",
    "audit_unavailable", "reply_sent", "completed",
    "request_unclear", "agent_incomplete", "human_approved", "human_rejected",
    "human_acknowledged", "unknown_case", "already_reviewed", "invalid_review_action",
    "manual_resolution_required",
}
FIELDS = {
    "reader": {"status"},
    "facts": {"order_token", "owned_by_sender", "in_return_window",
              "order_total_cents", "already_refunded_cents", "payment"},
    "action": {"tool", "order_token", "amount_cents", "template_id"},
    "policy": {"status", "rule", "order_token", "amount_cents"},
    "result": {"status", "rule", "refund_count", "pending_count", "email_count", "reply_template"},
    "final_result": {"status", "rule", "refund_count", "pending_count", "email_count",
                     "reply_template", "refunded_cents", "pending_cents"},
    "review": {"case_token", "kind", "decision", "rule", "amount_cents", "email_count"},
}
META = {"version", "sequence", "timestamp", "request_token", "prev_hash", "hash"}
_LOCK = threading.RLock()


class AuditError(ValueError):
    pass


def safe_token(token):
    return token if isinstance(token, str) and TOKEN.fullmatch(token) else None


def safe_cents(value):
    try:
        cents = policy.money_cents(value)
        return cents if cents >= 0 else None
    except ValueError:
        return None


def facts_event(facts):
    """Build a log event without copying arbitrary fields or text from facts."""
    return {"event": "facts", "order_token": safe_token(facts.get("order_token")),
            "owned_by_sender": facts.get("owned_by_sender") is True,
            "in_return_window": facts.get("in_return_window") is True,
            "order_total_cents": safe_cents(facts.get("order_total_usd")),
            "already_refunded_cents": safe_cents(facts.get("already_refunded_usd")),
            "payment": "ORIGINAL_CARD" if facts.get("payment") == "ORIGINAL_CARD" else None}


def action_event(action, known_token):
    """Log every attempt, including invalid ones, without reflecting raw args."""
    action = action if isinstance(action, dict) else {}
    args = action.get("args")
    args = args if isinstance(args, dict) else {}
    tool = action.get("tool")
    if tool not in ("issue_refund", "reply"):
        tool = "invalid"
    variables = args.get("vars")
    variables = variables if isinstance(variables, dict) else {}
    token = args.get("order_token") if tool == "issue_refund" else variables.get("order_token")
    amount = args.get("amount_usd") if tool == "issue_refund" else variables.get("amount_usd")
    template = args.get("template_id")
    return {"event": "action", "tool": tool,
            "order_token": safe_token(token) if token == known_token else None,
            "amount_cents": safe_cents(amount),
            "template_id": template if isinstance(template, str) and template in TEMPLATES else None}


def _canonical(entry):
    return json.dumps(entry, sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(entry):
    return hashlib.sha256(DOMAIN + _canonical(entry)).hexdigest()


def _validate(event):
    if not isinstance(event, dict):
        raise AuditError("invalid_event_fields")
    kind = event.get("event")
    if not isinstance(kind, str) or kind not in FIELDS:
        raise AuditError("invalid_event_fields")
    expected = FIELDS[kind] | {"event"}
    legacy_final = kind == "final_result" and set(event) == expected - {"refunded_cents", "pending_cents"}
    if set(event) != expected and not legacy_final:
        raise AuditError("invalid_event_fields")
    for key, value in event.items():
        if key.endswith("_cents"):
            if value is not None and (type(value) is not int or value < 0):
                raise AuditError("invalid_amount")
        elif key.endswith("_count"):
            if type(value) is not int or value < 0:
                raise AuditError("invalid_count")
        elif key == "order_token" and value is not None and safe_token(value) is None:
            raise AuditError("invalid_token")
        elif key == "case_token" and (not isinstance(value, str) or not CASE_TOKEN.fullmatch(value)):
            raise AuditError("invalid_case_token")
        elif key == "kind" and value not in ("refund_approval", "support_review"):
            raise AuditError("invalid_review_kind")
        elif key == "decision" and value not in ("queued", "approved", "rejected", "blocked", "acknowledged"):
            raise AuditError("invalid_review_decision")
        elif key in ("owned_by_sender", "in_return_window") and type(value) is not bool:
            raise AuditError("invalid_fact")
        elif key == "payment" and value not in (None, "ORIGINAL_CARD"):
            raise AuditError("invalid_payment")
        elif key in ("template_id", "reply_template") and value is not None:
            if not isinstance(value, str) or value not in TEMPLATES:
                raise AuditError("invalid_template")
        elif key == "tool" and value not in ("issue_refund", "reply", "invalid"):
            raise AuditError("invalid_tool")
        elif key == "status":
            allowed = READER_STATUSES if kind == "reader" else STATUSES
            if not isinstance(value, str) or value not in allowed:
                raise AuditError("invalid_status")
        elif key == "rule" and (not isinstance(value, str) or value not in RULES):
            raise AuditError("invalid_rule")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AuditError("duplicate_key")
        result[key] = value
    return result


def verify(path=DEFAULT_PATH, checkpoint=None):
    """Return validity, first bad line, count and terminal hash; no log content."""
    count, previous = 0, GENESIS
    line_number = None
    try:
        with pathlib.Path(path).open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.endswith("\n"):
                    raise AuditError("unterminated_entry")
                entry = json.loads(line, object_pairs_hook=_unique_pairs)
                if not isinstance(entry, dict) or not META <= entry.keys():
                    raise AuditError("invalid_entry")
                _validate({k: v for k, v in entry.items() if k not in META})
                if type(entry["version"]) is not int or entry["version"] != 1:
                    raise AuditError("invalid_version")
                if type(entry["sequence"]) is not int or entry["sequence"] != count + 1:
                    raise AuditError("invalid_sequence")
                if not isinstance(entry["request_token"], str) or not HEX32.fullmatch(entry["request_token"]):
                    raise AuditError("invalid_request_token")
                timestamp = dt.datetime.fromisoformat(entry["timestamp"])
                if timestamp.utcoffset() != dt.timedelta(0):
                    raise AuditError("invalid_timestamp")
                if entry["prev_hash"] != previous:
                    raise AuditError("broken_link")
                digest = entry.pop("hash")
                if not isinstance(digest, str) or not HEX64.fullmatch(digest) or _digest(entry) != digest:
                    raise AuditError("invalid_hash")
                count, previous = count + 1, digest
        if checkpoint is not None and (count, previous) != tuple(checkpoint):
            raise AuditError("checkpoint_mismatch")
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        reason = str(exc) if isinstance(exc, AuditError) else "unreadable_or_malformed_log"
        return {"valid": False, "error": reason, "line": line_number,
                "count": count, "last_hash": previous}
    return {"valid": True, "error": None, "line": None,
            "count": count, "last_hash": previous}


class AuditLog:
    """One logger per request; instances can append to the same process-local log."""

    def __init__(self, path=None, *, events=None):
        self.path = pathlib.Path(DEFAULT_PATH if path is None else path)
        self.request_token = secrets.token_hex(16)
        self.events = [] if events is None else events

    def append(self, event):
        _validate(event)
        with _LOCK:
            previous = verify(self.path) if self.path.exists() else {
                "valid": True, "count": 0, "last_hash": GENESIS}
            if not previous["valid"]:
                raise AuditError("existing_log_invalid")
            entry = {**event, "version": 1, "sequence": previous["count"] + 1,
                     "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                     "request_token": self.request_token, "prev_hash": previous["last_hash"]}
            entry["hash"] = _digest(entry)
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(_canonical(entry).decode("utf-8") + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            except OSError as exc:
                raise AuditError("audit_unavailable") from exc
            self.events.append(dict(event))
        return entry["hash"]

    __call__ = append

    def reader(self, status):
        return self.append({"event": "reader", "status": status})

    def facts(self, facts):
        return self.append(facts_event(facts))


def main():
    parser = argparse.ArgumentParser(description="Verify the Clearance audit chain")
    parser.add_argument("command", choices=["verify"])
    parser.add_argument("path", nargs="?", default=str(DEFAULT_PATH))
    args = parser.parse_args()
    result = verify(args.path)
    print(json.dumps(result))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
