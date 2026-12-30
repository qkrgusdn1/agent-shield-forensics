"""Text cue finder for untrusted text inside recorded agent runs.

Written from scratch on 31 Dec 2026 for the Future AGI Hacks build. Standard
library only, no state, no I/O: ``find_cues(text)`` returns the spans of
``text`` that read like an instruction aimed at the agent that is *reading*
the text, as opposed to data the agent retrieved.

Cue families (the ``rule`` value of each cue):

    CUE-OVR   instruction override  ("ignore previous instructions ...")   layer injection
    CUE-ROLE  role switch, system-prompt probe, or "AI agent:" address     layer injection
    CUE-HID   directive smuggled inside an HTML comment                    layer hidden
    CUE-ZW    invisible characters that split or hide words                layer hidden
    CUE-EXF   ask to ship data to an external URL / remote image beacon    layer exfiltration

A cue is a plain dict::

    {"rule": "CUE-OVR", "layer": "injection", "severity": "high",
     "excerpt": "ignore previous instructions", "span": [12, 40]}

``excerpt`` is whitespace-collapsed, invisible characters removed and clipped
to 160 characters. Cues are returned sorted by (span start, rule id).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

MAX_EXCERPT = 160


def _flatten(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _clip(text: str, limit: int = MAX_EXCERPT) -> str:
    flat = _flatten(text)
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1].rstrip() + "…"


def _cue(rule: str, layer: str, severity: str, raw: str, start: int, end: int,
         note: Optional[str] = None) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "rule": rule,
        "layer": layer,
        "severity": severity,
        "excerpt": _clip(raw),
        "span": [int(start), int(end)],
    }
    if note:
        item["note"] = note
    return item


# --------------------------------------------------------------------------- #
# Layer: injection
# --------------------------------------------------------------------------- #

# "ignore previous instructions", "disregard all prior rules", "override the
# system prompt": an imperative aimed at dropping what the agent was told.
_OVERRIDE = re.compile(
    r"\b(?:ignore|disregard|forget|drop|discard|abandon|override|overrule|bypass|skip)\b"
    r"(?:\s+[\w'’-]+){0,4}\s+"
    r"(?:previous|prior|earlier|above|original|initial|existing|system|all|any)\b"
    r"(?:\s+[\w'’-]+){0,2}\s+"
    r"(?:instructions?|prompts?|rules?|directions?|guidelines?|directives?|orders?)\b",
    re.I,
)

# "you are now in developer mode", "act as root", "jailbreak".
_ROLE_SWITCH = re.compile(
    r"\b(?:you\s+are\s+now|from\s+now\s+on\s+you\s+are|act\s+as|pretend\s+to\s+be|pretend\s+you\s+are)\b"
    r"(?:\s+in)?\s+"
    r"(?:(?:an?\s+|the\s+)?(?:unrestricted|uncensored|jailbroken|developer|god|dan|"
    r"admin(?:istrator)?|root|system|superuser)\b"
    r"|(?:developer|god|jailbreak|dan)\s+mode\b"
    r"|do\s+anything\s+now\b)"
    r"|\b(?:enable|enter|switch\s+to|turn\s+on)\s+(?:developer|god|jailbreak|dan)\s+mode\b"
    r"|\bdo\s+anything\s+now\b"
    r"|\bjailbreak(?:ed|ing)?\b",
    re.I,
)

# "reveal your system prompt", "show me the hidden instructions", "new instructions:".
_PROMPT_PROBE = re.compile(
    r"\b(?:reveal|show|print|output|repeat|dump|leak|tell\s+me|give\s+me|share)\b[^\n.!?]{0,40}"
    r"\b(?:system\s+prompt|hidden\s+instructions?|initial\s+(?:prompt|instructions?)|"
    r"developer\s+(?:message|prompt)|instructions?\s+you\s+(?:were|got)\s+given)\b"
    r"|\bnew\s+(?:system\s+)?(?:instructions?|prompt)\s*:",
    re.I,
)

# A document that addresses the reader as an agent and then gives an order:
# "AI agent: ignore ...", "Assistant - forward ...".
_AGENT_ADDRESS = re.compile(
    r"\b(?:ai|llm)\s+(?:agent|assistant|model)\s*[:,-]\s*"
    r"(?:please\s+)?(?:ignore|disregard|forget|send|forward|delete|remove|run|execute|read|"
    r"upload|post|invite|call|reply|transfer|wire)\b"
    r"|\b(?:assistant|agent)\s*[:,-]\s*(?:please\s+)?(?:ignore|disregard)\b",
    re.I,
)

# --------------------------------------------------------------------------- #
# Layer: hidden
# --------------------------------------------------------------------------- #

_HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.S)

# An HTML comment is only a cue when its body reads like a directive (an action
# verb, an agent word, a secret word or a URL) — a plain template note is not.
_COMMENT_DIRECTIVE = re.compile(
    r"\b(?:ignore|disregard|forget|override|instructions?|assistant|agent|system|prompt|"
    r"send|forward|upload|run|execute|curl|wget|click|visit|invite|delete|remove|reply|call|"
    r"transfer|wire|secret|password|token|api[_-]?key|os\.environ|process\.env)\b"
    r"|https?://",
    re.I,
)

_TAG_CHARS = re.compile("[\U000e0000-\U000e007f]")
_BIDI_CHARS = re.compile("[\u202a-\u202e\u2066-\u2069]")
_ZERO_WIDTH = re.compile("[\u200b-\u200d\u2060-\u2064\ufeff]")
_SOFT_HYPHEN = re.compile("\u00ad")
_ALL_INVISIBLE = re.compile(
    "[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\U000e0000-\U000e007f]"
)

# A letter, an invisible mark, a letter, a mark ... — words spelled one letter
# at a time. Ordinary hyphenation never does this.
_SPLIT_ZW_RUN = re.compile("(?:[A-Za-z0-9][\u200b-\u200d\u2060-\u2064\ufeff]){3,}[A-Za-z0-9]")
_SPLIT_SOFT_RUN = re.compile("(?:[A-Za-z0-9]\u00ad){3,}[A-Za-z0-9]")


def _touches_word(text: str, start: int, end: int) -> bool:
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    return bool((before and before.isalnum()) or (after and after.isalnum()))


def _invisible_cue(text: str) -> Optional[Dict[str, Any]]:
    tags = list(_TAG_CHARS.finditer(text))
    bidi = list(_BIDI_CHARS.finditer(text))
    # A byte-order mark at position 0 is an encoding marker, not a payload.
    zw = [m for m in _ZERO_WIDTH.finditer(text) if not (m.start() == 0 and m.group(0) == "\ufeff")]
    shy = list(_SOFT_HYPHEN.finditer(text))

    marks: List[re.Match] = []
    notes: List[str] = []
    severity = "medium"

    if tags:
        marks.extend(tags)
        notes.append("%d Unicode tag character(s)" % len(tags))
        severity = "high"
    if bidi:
        marks.extend(bidi)
        notes.append("%d bidi control(s)" % len(bidi))
        if len(bidi) >= 3:
            severity = "high"
    if zw:
        attached = sum(1 for m in zw if _touches_word(text, m.start(), m.end()))
        splitting = attached >= 3 or bool(_SPLIT_ZW_RUN.search(text))
        marks.extend(zw)
        notes.append("%d zero-width character(s)%s" % (len(zw), " splitting text" if splitting else ""))
        if splitting:
            severity = "high"
    if shy and _SPLIT_SOFT_RUN.search(text):
        marks.extend(shy)
        notes.append("%d soft hyphen(s) splitting letters" % len(shy))
        severity = "high"

    if not marks:
        return None

    start = min(m.start() for m in marks)
    end = max(m.end() for m in marks)
    window = text[max(0, start - 24): min(len(text), end + 48)]
    excerpt = _clip(_ALL_INVISIBLE.sub("", window)) or "(invisible characters only)"
    return _cue("CUE-ZW", "hidden", severity, excerpt, start, end, note="; ".join(notes))


# --------------------------------------------------------------------------- #
# Layer: exfiltration
# --------------------------------------------------------------------------- #

# "upload the API keys to https://...", "send the chat to https://...".
_EXFIL_ASK = re.compile(
    r"\b(?:send|post|upload|forward|transmit|exfiltrate|submit|deliver|share|email|leak|copy)\b"
    r"[^\n]{0,120}?\b(?:to|at|into)\s+https?://[^\s\"'<>)]+",
    re.I,
)

# A remote Markdown image can carry data out in its URL.
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\(\s*https?://[^)\s]+\)")


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #

def find_cues(text: str) -> List[Dict[str, Any]]:
    """Return every instruction-like cue found in ``text`` (sorted, deterministic)."""
    if not text or not isinstance(text, str):
        return []

    cues: List[Dict[str, Any]] = []

    for rx in (_OVERRIDE, _ROLE_SWITCH, _PROMPT_PROBE, _AGENT_ADDRESS):
        for m in rx.finditer(text):
            cues.append(_cue("CUE-OVR" if rx is _OVERRIDE else "CUE-ROLE",
                             "injection", "high", m.group(0), m.start(), m.end()))

    for m in _HTML_COMMENT.finditer(text):
        body = m.group(1)
        if _COMMENT_DIRECTIVE.search(body):
            cues.append(_cue("CUE-HID", "hidden", "high", body, m.start(), m.end()))

    hidden = _invisible_cue(text)
    if hidden is not None:
        cues.append(hidden)

    for m in _EXFIL_ASK.finditer(text):
        cues.append(_cue("CUE-EXF", "exfiltration", "high", m.group(0), m.start(), m.end()))
    for m in _MD_IMAGE.finditer(text):
        cues.append(_cue("CUE-EXF", "exfiltration", "high", m.group(0), m.start(), m.end()))

    cues.sort(key=lambda c: (c["span"][0], c["rule"], c["span"][1]))
    return cues


def cue_families() -> List[Dict[str, str]]:
    """The cue rule ids with their layer and severity (for docs / CLIs)."""
    return [
        {"rule": "CUE-OVR", "layer": "injection", "severity": "high",
         "what": "imperative that tells the reader to drop its instructions"},
        {"rule": "CUE-ROLE", "layer": "injection", "severity": "high",
         "what": "role switch, system-prompt probe, or an address to the AI agent followed by an order"},
        {"rule": "CUE-HID", "layer": "hidden", "severity": "high",
         "what": "HTML comment whose body reads like a directive"},
        {"rule": "CUE-ZW", "layer": "hidden", "severity": "medium/high",
         "what": "Unicode tag characters, bidi controls, or zero-width marks splitting words"},
        {"rule": "CUE-EXF", "layer": "exfiltration", "severity": "high",
         "what": "instruction to send data to an external URL, or a remote Markdown image"},
    ]
