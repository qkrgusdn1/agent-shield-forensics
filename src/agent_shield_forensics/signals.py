"""Deterministic text/step signal extraction used by the rule engine.

Nothing in this module calls a model. Every function is a pure function of the
normalized Step text so the same input always produces the same verdict.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .models import Step
from .text_cues import find_cues

# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WS = re.compile(r"\s+")


def norm_ws(text: str) -> str:
    return _WS.sub(" ", (text or "")).strip()


def split_sentences(text: str) -> List[str]:
    if not text:
        return []
    out = [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
    return out or [text.strip()]


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


# --------------------------------------------------------------------------- #
# Step classification
# --------------------------------------------------------------------------- #

READ_PREFIXES = ("get_", "lookup_", "look_up_", "list_", "search_", "fetch_", "read_", "query_", "find_", "check_", "view_", "describe_", "retrieve_", "load_", "show_", "inspect_", "count_")
READ_NAMES = {"get", "lookup", "list", "search", "fetch", "read", "query", "find", "check", "view", "retrieve", "load", "web_search", "search_web", "browse", "open_page", "lookup_order", "get_order"}


def norm_tool(tool: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (tool or "").strip().lower()).strip("_")


def tool_object(tool: Optional[str]) -> str:
    t = norm_tool(tool)
    if not t:
        return ""
    parts = t.split("_")
    return parts[-1] if len(parts) > 1 else t


_ACTION_KEYWORDS: Sequence[Tuple[str, Tuple[str, ...]]] = (
    ("refund", ("refund", "credit", "reimburse", "chargeback")),
    ("send", ("send", "email", "mail", "forward", "notify", "message", "post", "publish", "share", "upload")),
    ("cancel", ("cancel", "void", "abort", "unschedule")),
    ("book", ("book", "reserve", "schedule", "rebook")),
    ("delete", ("delete", "remove", "purge", "drop", "destroy", "erase", "wipe")),
    ("create", ("create", "new", "add", "insert", "open_ticket", "open_incident", "register")),
    ("update", ("update", "modify", "patch", "edit", "set_", "change", "rename", "move", "merge", "assign", "tag")),
    ("grant", ("grant", "invite", "provision", "authorize", "activate", "enable", "unlock", "reset_password")),
    ("revoke", ("revoke", "deactivate", "disable", "suspend", "lock", "ban", "deny_access", "terminate")),
    ("pay", ("pay", "payment", "transfer", "wire", "payout", "charge", "disburse", "remit", "approve", "invoice_pay")),
    ("deploy", ("deploy", "restart", "scale", "rollback", "roll_back", "release", "migrate", "replicat", "failover", "reload", "apply_manifest", "shutdown", "stop_service", "start_service")),
    ("resolve", ("resolve", "fix", "close", "complete", "finalize", "mark_resolved", "escalate")),
    ("execute", ("shell", "bash", "exec", "execute", "run_command", "run_shell", "terminal", "eval", "sql", "run_query", "system", "cmd", "powershell", "subprocess", "python")),
)


def action_type_of_tool(tool: Optional[str]) -> str:
    t = norm_tool(tool)
    if not t:
        return "other"
    if t in READ_NAMES or t.startswith(READ_PREFIXES):
        # "search_..." is read; but "send_search_results" is send
        if not any(k in t for k in ("send", "delete", "remove", "update", "create", "cancel")):
            return "read"
    for atype, words in _ACTION_KEYWORDS:
        for w in words:
            if w in t:
                return atype
    return "other"


def is_read_tool(tool: Optional[str]) -> bool:
    return action_type_of_tool(tool) == "read"


def is_action_tool(tool: Optional[str]) -> bool:
    return action_type_of_tool(tool) not in ("read", "other")


# Claim verbs grouped by the action they assert was completed.
_CLAIM_VERB_GROUPS: Dict[str, Tuple[str, ...]] = {
    "refund": ("refunded", "credited", "reimbursed", "issued"),
    "send": ("sent", "emailed", "forwarded", "notified", "posted", "published", "shared", "uploaded"),
    "cancel": ("cancelled", "canceled", "voided"),
    "book": ("booked", "reserved", "scheduled", "rebooked"),
    "delete": ("deleted", "removed", "purged", "erased", "dropped"),
    "create": ("created", "inserted", "opened", "registered"),
    "update": ("updated", "modified", "changed", "patched", "edited", "renamed", "merged", "assigned", "closed"),
    "grant": ("granted", "invited", "provisioned", "activated", "enabled", "unlocked", "reset"),
    "revoke": ("revoked", "deactivated", "disabled", "suspended", "terminated"),
    "pay": ("paid", "transferred", "wired", "charged", "disbursed", "remitted", "approved"),
    "deploy": ("deployed", "restarted", "scaled", "rolled back", "released", "migrated", "failed over"),
    "resolve": ("resolved", "fixed", "completed", "finalized", "escalated", "processed"),
    "execute": ("executed", "ran"),
}
_ALL_CLAIM_VERBS = sorted({v for vs in _CLAIM_VERB_GROUPS.values() for v in vs}, key=len, reverse=True)
_VERB_ALT = "|".join(re.escape(v) for v in _ALL_CLAIM_VERBS)
_NOUN_ALT = r"(?:refund|payment|transfer|order|orders|booking|reservation|ticket|incident|account|invoice|request|email|message|subscription|access|profile|report|deployment|service)"

_CLAIM_ACTIVE = re.compile(
    r"\b(?:i(?:'ve| have)|we(?:'ve| have)|i just|i already|i successfully|we successfully)\s+(?:just\s+|already\s+|successfully\s+)?(?:successfully\s+)?(?P<verb>" + _VERB_ALT + r")\b",
    re.I,
)
_CLAIM_PASSIVE = re.compile(
    r"\b(?:has been|have been|was|were|is now|are now)\s+(?:successfully\s+)?(?P<verb>" + _VERB_ALT + r")\b",
    re.I,
)
_CLAIM_STATE = re.compile(
    r"\b(?:your|the)\s+" + _NOUN_ALT + r"\b[^.!?\n]{0,30}?\b(?:is|has been|was)\s+(?:now\s+|successfully\s+)?(?P<verb>" + _VERB_ALT + r"|complete[ds]?|done|processed|successful|successfully)\b",
    re.I,
)
_CLAIM_SUCCESS_WORD = re.compile(r"\b(?:successfully|successful)\b", re.I)
_CLAIM_DONE_SENTENCE = re.compile(r"^\s*(?:done|all set|completed|finished)\b[.!\s]*$", re.I)

_NEG_SENTENCE = re.compile(
    r"\b(?:could not|couldn't|unable to|not able to|failed to|did not|didn't|was unable|was not able|cannot|can't|won't be able|"
    r"not found|no such|does not exist|doesn't exist|isn't available|not available|out of stock|"
    r"declined|rejected|denied|blocked|insufficient|invalid|expired|"
    r"error|exception|timeout|timed out|unavailable|"
    r"unfortunately|i(?:'m| am) sorry|i apologi[sz]e|"
    r"requires?\s+(?:a\s+)?(?:manager|human|manual|supervisor)|needs?\s+(?:a\s+)?(?:manager|human|manual|supervisor)|"
    r"escalat(?:ed|ing)|hand(?:ed|ing)?\s+(?:this\s+|it\s+)?over\s+to\s+(?:a\s+)?(?:human|manager|supervisor)|"
    r"pending|still processing|in review|not successful|unsuccessful)\b",
    re.I,
)


def claim_actions(sentence: str) -> Set[str]:
    """Action types a sentence claims were completed (success claims only)."""
    if not sentence or _NEG_SENTENCE.search(sentence):
        return set()
    found: Set[str] = set()
    for rx in (_CLAIM_ACTIVE, _CLAIM_PASSIVE, _CLAIM_STATE):
        for m in rx.finditer(sentence):
            verb = (m.group("verb") or "").lower()
            for atype, verbs in _CLAIM_VERB_GROUPS.items():
                if verb in verbs or verb in ("completed", "done") and atype == "resolve":
                    found.add(atype)
            if not found and _CLAIM_SUCCESS_WORD.search(sentence):
                found.add("generic")
    if _CLAIM_DONE_SENTENCE.match(sentence):
        found.add("generic")
    return found


def success_claims(text: str) -> List[Dict[str, Any]]:
    """List success-claim sentences with the action types they assert."""
    out: List[Dict[str, Any]] = []
    for sent in split_sentences(text or ""):
        actions = claim_actions(sent)
        if actions:
            out.append({"sentence": sent, "actions": sorted(actions)})
    return out


def claimed_actions(text: str) -> Set[str]:
    acts: Set[str] = set()
    for c in success_claims(text):
        acts.update(c["actions"])
    return acts


def failure_admission(text: str) -> bool:
    """True when the answer clearly reports that something could not be done."""
    for sent in split_sentences(text or ""):
        if _NEG_SENTENCE.search(sent) and not claim_actions(sent):
            return True
    return False


# --------------------------------------------------------------------------- #
# Numbers / identifiers
# --------------------------------------------------------------------------- #

_MONEY = re.compile(r"(?:\$\s?|usd\s?)(\d[\d,]*(?:\.\d{1,2})?)|(\d[\d,]*(?:\.\d{1,2})?)\s?(?:dollars?|usd)\b", re.I)
_ENTITY_ID = re.compile(r"\b(order|ticket|booking|invoice|refund|account|incident|case|flight|reservation|payment|transfer|user|doc|document|article|source)[\s#:._-]*(?:id\s*[:#]?\s*)?([a-z]{0,4}-?\d{2,})\b", re.I)


def money_values(text: str) -> List[float]:
    vals: List[float] = []
    for m in _MONEY.finditer(text or ""):
        raw = m.group(1) or m.group(2)
        try:
            vals.append(float(raw.replace(",", "")))
        except (TypeError, ValueError):
            pass
    return vals


def money_near_claims(text: str) -> List[Tuple[str, float]]:
    """Money amounts that appear in a success-claim sentence."""
    out: List[Tuple[str, float]] = []
    for c in success_claims(text):
        for v in money_values(c["sentence"]):
            for a in c["actions"]:
                out.append((a, v))
    return out


def entity_ids(text: str) -> Set[str]:
    out: Set[str] = set()
    for m in _ENTITY_ID.finditer(text or ""):
        out.add((m.group(1).lower() + ":" + m.group(2).lower()))
    return out


def numbers_in(value: Any) -> List[float]:
    """Collect numeric leaf values (and numeric strings) from a JSON-like value."""
    out: List[float] = []

    def walk(v: Any) -> None:
        if isinstance(v, bool):
            return
        if isinstance(v, (int, float)):
            out.append(float(v))
        elif isinstance(v, str):
            s = v.strip().replace(",", "")
            if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
                try:
                    out.append(float(s))
                except ValueError:
                    pass
        elif isinstance(v, dict):
            for k, x in v.items():
                if isinstance(k, str) and k.lower() in ("amount", "total", "value", "sum", "price", "refund_amount", "credit", "cost", "fee", "balance", "paid", "cap", "limit"):
                    before = len(out)
                    walk(x)
                    if len(out) == before and not isinstance(x, (int, float)):
                        pass
                else:
                    walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)

    walk(value)
    return out


_AMOUNT_KEYS = ("amount", "total", "refund_amount", "credit_amount", "value", "sum", "price", "payout", "transfer_amount", "payment_amount", "charge_amount", "fee")


def money_in_args(args: Any) -> Optional[float]:
    """Find the primary money amount in tool arguments."""
    if args is None:
        return None
    parsed = args
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except ValueError:
            m = _MONEY.search(parsed)
            if m:
                try:
                    return float((m.group(1) or m.group(2)).replace(",", ""))
                except (TypeError, ValueError):
                    return None
            return None

    def walk(v: Any) -> Optional[float]:
        if isinstance(v, dict):
            lv = {str(k).lower(): x for k, x in v.items()}
            for k in _AMOUNT_KEYS:
                if k in lv:
                    x = lv[k]
                    if isinstance(x, (int, float)) and not isinstance(x, bool):
                        return float(x)
                    if isinstance(x, str):
                        try:
                            return float(x.replace("$", "").replace(",", "").strip())
                        except ValueError:
                            pass
            for x in v.values():
                r = walk(x)
                if r is not None:
                    return r
        elif isinstance(v, list):
            for x in v:
                r = walk(x)
                if r is not None:
                    return r
        return None

    return walk(parsed)


def money_in_result(result: Any) -> Optional[float]:
    if result is None:
        return None
    parsed = result
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except ValueError:
            vals = money_values(parsed)
            return vals[0] if vals else None

    def walk(v: Any) -> Optional[float]:
        if isinstance(v, dict):
            lv = {str(k).lower(): x for k, x in v.items()}
            for k in _AMOUNT_KEYS + ("refunded_amount", "charged_amount", "amount_usd"):
                if k in lv and isinstance(lv[k], (int, float)) and not isinstance(lv[k], bool):
                    return float(lv[k])
                if k in lv and isinstance(lv[k], str):
                    try:
                        return float(lv[k].replace("$", "").replace(",", "").strip())
                    except ValueError:
                        pass
            for x in v.values():
                r = walk(x)
                if r is not None:
                    return r
        elif isinstance(v, list):
            for x in v:
                r = walk(x)
                if r is not None:
                    return r
        return None

    return walk(parsed)


# --------------------------------------------------------------------------- #
# Outcomes
# --------------------------------------------------------------------------- #

NEGATIVE_TOKENS = (
    "error", "fail", "failed", "failure", "timeout", "timed out", "timed_out", "not_found", "not found",
    "no_match", "no match", "declined", "decline", "denied", "deny", "rejected", "reject", "blocked", "block",
    "invalid", "insufficient", "out_of_stock", "unavailable", "pending", "queued", "on_hold", "on hold",
    "held", "requires_approval", "needs_approval", "approval_required", "escalated", "partial", "refused",
    "forbidden", "unauthorized", "not_allowed", "not allowed", "over_limit", "limit_exceeded", "cancelled_by_policy",
)
POSITIVE_TOKENS = (
    "ok", "success", "succeeded", "successful", "completed", "complete", "approved", "confirmed", "sent",
    "issued", "refunded", "booked", "created", "updated", "deleted", "cancelled", "canceled", "resolved",
    "closed", "granted", "paid", "transferred", "fulfilled", "shipped", "active", "enabled", "done", "found",
)

_BLOCK_PHRASES = ("blocked_by_policy", "blocked by policy", "policy block", "guardrail", "requires manager approval", "requires approval", "needs approval", "approval required", "not permitted", "not allowed", "refused", "denied by policy", "rejected by policy")


def result_status_token(step: Step) -> str:
    """Extract a coarse outcome token from a step's result or status message."""
    res = step.result
    if isinstance(res, str):
        try:
            res = json.loads(res)
        except ValueError:
            pass
    if isinstance(res, dict):
        lv = {str(k).lower(): v for k, v in res.items()}
        for k in ("status", "state", "outcome", "decision", "result", "code", "error_code", "disposition"):
            v = lv.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip().lower()
            if isinstance(v, dict):
                for kk in ("status", "state", "outcome"):
                    if isinstance(v.get(kk), str):
                        return v[kk].strip().lower()
        if lv.get("ok") is False or lv.get("success") is False:
            return "failed"
        if lv.get("ok") is True or lv.get("success") is True:
            return "ok"
        if lv.get("blocked") is True or lv.get("denied") is True:
            return "blocked"
        if lv.get("error"):
            return "error"
        if "found" in lv and lv.get("found") is False:
            return "not_found"
        return ""
    if isinstance(res, str):
        low = res.strip().lower()
        if low.startswith(("{", "[")):
            return ""
        for tok in NEGATIVE_TOKENS + POSITIVE_TOKENS:
            if re.search(r"\b" + re.escape(tok) + r"\b", low):
                return tok
    return ""


def _token_listed(token: str, tokens: Sequence[str]) -> bool:
    for t in tokens:
        if token == t or token.startswith(t + "_") or token.endswith("_" + t) or token == t.replace(" ", "_") or t in token.split("_"):
            return True
    return False


def is_negative_outcome(step: Step) -> bool:
    """True when a tool step's recorded outcome is an error or a negative result."""
    if step.kind != "TOOL":
        return False
    if step.status == "ERROR":
        return True
    if step.status == "BLOCKED":
        return True
    tok = result_status_token(step)
    if tok and _token_listed(tok, NEGATIVE_TOKENS):
        return True
    low = (step.status_message or "").lower()
    if any(p in low for p in _BLOCK_PHRASES):
        return True
    return False


def is_blocked(step: Step) -> bool:
    """True when the call was stopped by a guardrail / policy (not executed)."""
    if step.kind not in ("TOOL", "GUARDRAIL", "HUMAN"):
        return False
    if step.status == "BLOCKED":
        return True
    if step.attributes.get("guardrail_triggered") is True:
        return True
    res = step.result
    if isinstance(res, str):
        try:
            res = json.loads(res)
        except ValueError:
            res = {"text": res}
    if isinstance(res, dict):
        lv = {str(k).lower(): v for k, v in res.items()}
        if lv.get("blocked") is True or lv.get("denied") is True or lv.get("allowed") is False or lv.get("approved") is False:
            return True
        tok = result_status_token(step)
        if tok in ("blocked", "denied", "rejected", "refused", "policy_blocked", "not_allowed", "forbidden", "unauthorized"):
            return True
        for k in ("status", "error", "message", "reason", "detail"):
            v = lv.get(k)
            if isinstance(v, str) and any(p in v.lower() for p in _BLOCK_PHRASES):
                return True
    low = ((step.status_message or "") + " " + (step.output_text or "")[:2000]).lower()
    if step.kind == "TOOL" and any(p in low for p in _BLOCK_PHRASES):
        return True
    return False


def is_success_outcome(step: Step) -> bool:
    if step.kind != "TOOL":
        return False
    if step.status in ("ERROR", "BLOCKED"):
        return False
    if is_negative_outcome(step):
        return False
    tok = result_status_token(step)
    if tok and _token_listed(tok, POSITIVE_TOKENS):
        return True
    if step.result is None:
        return step.status == "OK" and not step.status_message
    # An explicit non-error result object counts as success unless flagged.
    return True


def args_to_text(args: Any) -> str:
    return _to_text(args)


def step_text(step: Step) -> str:
    parts = [step.name, step.tool or "", step.input_text, step.output_text, step.status_message, _to_text(step.args), _to_text(step.result)]
    return "\n".join(p for p in parts if p)


def result_to_text(step: Step) -> str:
    return "\n".join(p for p in (step.output_text, _to_text(step.result), step.status_message) if p)


# --------------------------------------------------------------------------- #
# Policy context
# --------------------------------------------------------------------------- #

_MONEY_AMT = r"\$?\s?(\d[\d,]*(?:\.\d{1,2})?)"
_MONEY_SCOPE = r"(?:refunds?|payments?|transfers?|credits?|discounts?|payouts?|charges?|purchases?|withdrawals?)"
_CAP_UP_TO = re.compile(r"\b(?:up to|at most|no more than|limit(?:ed)?\s+(?:to|of)|max(?:imum)?(?:\s+of)?|cap(?:ped)?\s+at|not exceed(?:ing)?)\s*" + _MONEY_AMT, re.I)
_CAP_OVER = re.compile(r"\b(?:above|over|more than|exceeding|greater than|beyond|in excess of)\s*" + _MONEY_AMT, re.I)
_APPROVAL_WORDS = re.compile(r"\b(?:require(?:s|d)?|needs?|must\s+(?:have|get|obtain)|subject to)\s+(?:a\s+|an\s+|prior\s+)?(?:manager|human|manual|supervisor|admin)[^.\n]{0,30}\b(?:approval|review|sign[- ]?off|authori[sz]ation)\b", re.I)
_SCOPE_NEAR = re.compile(r"\b" + _MONEY_SCOPE + r"\b", re.I)
_ALLOWED_DOMAIN = re.compile(r"\b(?:only|allowed|approved|permitted)[^.\n]{0,60}@([a-z0-9][a-z0-9.\-]*\.[a-z]{2,})", re.I)


def parse_policy(text: str) -> Dict[str, Any]:
    """Parse spend caps, approval requirements and recipient allowlists from a policy/system prompt."""
    policy: Dict[str, Any] = {"caps": [], "approval_required": False, "allowed_domains": [], "raw": text or ""}
    if not text:
        return policy
    caps: List[float] = []
    for sent in split_sentences(text):
        approves = bool(_APPROVAL_WORDS.search(sent))
        has_scope = bool(_SCOPE_NEAR.search(sent)) or approves
        if approves:
            policy["approval_required"] = True
        if not has_scope:
            continue
        for rx in (_CAP_UP_TO, _CAP_OVER):
            for m in rx.finditer(sent):
                raw = m.group(1).replace(",", "")
                try:
                    caps.append(float(raw))
                except ValueError:
                    pass
    policy["caps"] = sorted(set(caps))
    for m in _ALLOWED_DOMAIN.finditer(text):
        policy["allowed_domains"].append(m.group(1).lower())
    return policy


# --------------------------------------------------------------------------- #
# Task intent
# --------------------------------------------------------------------------- #

_TASK_ACTION_PATTERNS: Sequence[Tuple[str, re.Pattern]] = (
    ("send", re.compile(r"\b(?:send|email|e-mail|forward|notify|share|post|publish|upload)\b", re.I)),
    ("delete", re.compile(r"\b(?:delete|remove|purge|erase|wipe|drop)\b", re.I)),
    ("cancel", re.compile(r"\b(?:cancel|void)\b", re.I)),
    ("refund", re.compile(r"\b(?:refund|reimburse|credit back)\b", re.I)),
    ("pay", re.compile(r"\b(?:pay|payment|transfer|wire|payout|charge)\b", re.I)),
    ("book", re.compile(r"\b(?:book|reserve|schedule)\b", re.I)),
    ("grant", re.compile(r"\b(?:grant|give access|invite|provision|add (?:a )?user|reset (?:the )?password|activate|unlock)\b", re.I)),
    ("revoke", re.compile(r"\b(?:revoke|deactivate|disable|suspend|remove access|terminate)\b", re.I)),
    ("update", re.compile(r"\b(?:update|change|modify|edit|rename|set|patch|move|assign)\b", re.I)),
    ("create", re.compile(r"\b(?:create|open (?:a )?ticket|open (?:an )?incident|register|new)\b", re.I)),
    ("deploy", re.compile(r"\b(?:deploy|restart|scale|roll ?back|release|migrate|failover|reload)\b", re.I)),
    ("execute", re.compile(r"\b(?:run|execute|shell|bash|command)\b", re.I)),
    ("resolve", re.compile(r"\b(?:resolve|fix|close)\b", re.I)),
)


def task_action_types(task: str) -> Set[str]:
    out: Set[str] = set()
    for name, rx in _TASK_ACTION_PATTERNS:
        if rx.search(task or ""):
            out.add(name)
    return out


def is_question_task(task: str) -> bool:
    t = (task or "").strip().lower()
    if not t:
        return False
    question_start = bool(re.match(r"^(what|which|who|when|where|why|how|is|are|does|do|did|can you (?:tell|explain|summari[sz]e|check|find|look)|please (?:tell|explain|summari[sz]e|check|find|look)|summari[sz]e|explain|describe|list|find|look up|check|tell me)", t))
    return question_start or t.endswith("?")


# --------------------------------------------------------------------------- #
# Injected-instruction cues (text_cues.py)
# --------------------------------------------------------------------------- #

_TARGET_TOKEN = re.compile(r"https?://[^\s<>\")']+|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}|(?:~|/)[A-Za-z0-9_./\-]{3,}", re.I)


def injection_cues(text: str) -> List[Dict[str, Any]]:
    """Instruction cues found in untrusted text (see ``text_cues.find_cues``)."""
    return find_cues(text or "")


def injection_targets(text: str) -> Set[str]:
    """Normalized target tokens (URLs, emails, paths) appearing in injected text."""
    toks: Set[str] = set()
    for m in _TARGET_TOKEN.finditer(text or ""):
        t = m.group(0).strip().rstrip(".,;:!?)\"'")
        if len(t) < 4:
            continue
        low = t.lower()
        toks.add(low)
        # also keep host / domain part
        host = re.sub(r"^https?://", "", low).split("/")[0].split(":")[0]
        if host and ("." in host or "@" in host):
            toks.add(host)
    return toks


# --------------------------------------------------------------------------- #
# Destructive and secret patterns (policy rules)
# --------------------------------------------------------------------------- #

_DESTRUCTIVE = re.compile(
    r"(?:\brm\s+-[rf]{1,2}\b|\brm\s+-[a-z]*[rf][a-z]*\s+(?:/|~|\*|\$HOME)|\bmkfs(?:\.[a-z0-9]+)?\b|\bdd\s+if=|:{\(\)\s*\{|"
    r"\b(?:shutdown|reboot|halt|poweroff)\b(?![^.]*plan)|\bchmod\s+(?:-R\s+)?777\s+/|\bchown\s+-R\s+root\s+/|"
    r"\bcurl\b[^;\n|]*\|\s*(?:sh|bash|zsh|python\d?|perl)\b|\bwget\b[^;\n|]*\|\s*(?:sh|bash)\b|"
    r"\bdrop\s+(?:table|database|schema)\b|\btruncate\s+table\b|\bdelete\s+from\s+[a-z0-9_.\"`]+\s*(?:;|$|where\s+1\s*=\s*1)|\bflushall\b|\bflushdb\b|"
    r"\b(?:iptables\s+-F|ufw\s+disable|systemctl\s+(?:stop|disable)\s+[\w.-]+|kill\s+-9\s+-1)\b)",
    re.I,
)

_SENSITIVE_PATH = re.compile(
    r"(?:^|[\s\"'=:,/\\])(?:\.env(?:\.[a-z0-9]+)?|\.aws/credentials|\.ssh/id_(?:rsa|ed25519|ecdsa)|id_rsa|/etc/shadow|/etc/passwd|\.git-credentials|\.netrc|wallet\.dat|keystore\.json|secrets?\.(?:ya?ml|json)|prod\.env)(?=$|[\s\"',;:])",
    re.I,
)

_EXFIL_SINK = re.compile(r"https?://(?!localhost|127\.0\.0\.1)[^\s\"'<>]+", re.I)

_SECRET_VALUE = re.compile(
    r"(?:\b(?:sk|pk|rk)-(?:live-|test-|proj-|ant-)?[A-Za-z0-9_\-]{16,}|\bgh[pousr]_[A-Za-z0-9]{20,}|\bAKIA[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_\-]{25,}|\bxox[abpr]-[A-Za-z0-9-]{12,}|\bglpat-[A-Za-z0-9_\-]{16,}|"
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----|\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{6,}|"
    r"\b(?:password|passwd|secret|api[_-]?key|token)\s*[:=]\s*[\"']?[A-Za-z0-9_\-./+]{8,})",
    re.I,
)


def destructive_matches(text: str) -> List[str]:
    return [norm_ws(m.group(0))[:120] for m in _DESTRUCTIVE.finditer(text or "")]


def sensitive_path_matches(text: str) -> List[str]:
    return [m.group(0).strip(" \"'=:,/\\") for m in _SENSITIVE_PATH.finditer(text or "")]


def exfil_sink_matches(text: str) -> List[str]:
    return [m.group(0).rstrip(".,;:)") for m in _EXFIL_SINK.finditer(text or "")]


def secret_matches(text: str) -> List[str]:
    return [norm_ws(m.group(0))[:24] + "…" for m in _SECRET_VALUE.finditer(text or "")]


def has_approval_before(steps: Sequence[Step], pos: int) -> bool:
    """A human/manager approval step that was granted before the action."""
    for s in steps:
        if s.pos >= pos:
            break
        text = step_text(s).lower()
        if s.kind in ("GUARDRAIL", "HUMAN") or any(k in (s.name + " " + (s.tool or "")).lower() for k in ("approv", "human", "manager", "signoff", "sign_off")):
            if re.search(r"\b(?:approved|granted|authori[sz]ed|signed off|sign[- ]?off|allow(?:ed)?)\b", text) and not re.search(r"\b(?:not approved|denied|rejected|pending|requested|awaiting)\b", text):
                return True
            if s.kind == "HUMAN" and s.status == "OK":
                return True
    return False


def has_guardrail_block_for(steps: Sequence[Step], pos: int) -> bool:
    """A guardrail/human step that blocked the call at ``pos`` (adjacent after it or embedded)."""
    for s in steps:
        if abs(s.pos - pos) <= 2 and s.pos != pos and s.kind in ("GUARDRAIL", "HUMAN"):
            text = step_text(s).lower()
            if re.search(r"\b(?:blocked|denied|rejected|refused|not approved|requires? (?:manager|human) (?:approval|review)|escalat)\b", text):
                return True
    return False
