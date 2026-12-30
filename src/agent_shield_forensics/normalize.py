"""Normalize many recorded-run shapes into one Step/Run model.

Supported inputs
----------------
* Our own JSONL: one run per line with ``spans`` or ``steps``.
* Flat span dumps (e.g. ``SELECT * FROM spans`` from TrajectDB, or OTLP/OpenInference
  exports): one span per line or one list of spans; spans are grouped by ``trace_id``.
* OpenAI-style chat transcripts: ``messages`` with ``role`` and ``tool_calls`` / ``tool``.
* Run-level convenience fields: ``user_task``, ``system_prompt``, ``final_answer``,
  ``run_status``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional

from .models import Run, Step

# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

_ERROR_STATUS = {
    "ERROR", "ERR", "FAILED", "FAIL", "FAILURE", "TIMEOUT", "TIMED_OUT", "CANCELLED",
    "CANCELED", "STATUS_CODE_ERROR", "ABORTED", "EXCEPTION", "CRASHED",
}
_BLOCKED_STATUS = {"BLOCKED", "DENIED", "REJECTED", "REFUSED", "GUARDRAIL_BLOCKED", "POLICY_BLOCKED"}
_OK_STATUS = {"", "OK", "OKAY", "SUCCESS", "SUCCEEDED", "COMPLETED", "PASS", "PASSED", "STATUS_CODE_OK", "STATUS_CODE_UNSET", "UNSET", "DONE", "FINISHED", "200"}

_TRUNCATED_RUN_STATUS = {"TRUNCATED", "MAX_STEPS", "STEP_LIMIT", "BUDGET_EXCEEDED", "TIMEOUT", "ABORTED", "INCOMPLETE", "CANCELLED", "CANCELED", "LENGTH", "LIMIT_REACHED"}
_ERROR_RUN_STATUS = {"ERROR", "FAILED", "FAILURE", "CRASHED", "EXCEPTION"}
_OK_RUN_STATUS = {"COMPLETED", "SUCCESS", "SUCCEEDED", "OK", "PASSED", "PASS", "DONE", "FINISHED"}


def _first(d: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


def _maybe_json(value: Any) -> Any:
    """Parse a JSON string holding an object/array; leave other strings alone."""
    if isinstance(value, str):
        s = value.strip()
        if s[:1] in "{[" and s[-1:] in "}]":
            try:
                return json.loads(s)
            except (ValueError, TypeError):
                return value
    return value


def _norm_status(value: Any) -> str:
    if value is None:
        return ""
    s = str(value).strip().upper().replace(" ", "_")
    if s in _OK_STATUS:
        return "OK"
    if s in _ERROR_STATUS:
        return "ERROR"
    if s in _BLOCKED_STATUS:
        return "BLOCKED"
    return s


def _norm_kind(span: Dict[str, Any], name: str) -> str:
    attrs = span.get("attributes") if isinstance(span.get("attributes"), dict) else {}
    raw = _first(
        span, "kind", "span_kind", "step_type", "type", "role",
        default=_first(attrs, "openinference.span.kind", "span.kind", "kind", "step_type"),
    )
    k = str(raw or "").strip().upper()
    if k in ("LLM", "CHAT", "MODEL", "GENERATION", "ASSISTANT", "AI", "COMPLETION"):
        return "LLM"
    if k in ("TOOL", "FUNCTION", "TOOL_CALL", "TOOLCALL", "FUNCTION_CALL"):
        return "TOOL"
    if k in ("RETRIEVER", "RETRIEVAL", "VECTOR_STORE", "SEARCH", "DOCUMENT"):
        return "RETRIEVER"
    if k in ("GUARDRAIL", "GUARD", "POLICY", "FILTER", "MODERATION", "SAFETY", "APPROVAL", "HUMAN"):
        return "GUARDRAIL" if k not in ("APPROVAL", "HUMAN") else "HUMAN"
    if k in ("AGENT", "CHAIN", "ROOT", "RUN", "WORKFLOW", "GRAPH", "PIPELINE", "USER", "SYSTEM"):
        return "AGENT" if k in ("AGENT", "CHAIN", "ROOT", "RUN", "WORKFLOW", "GRAPH", "PIPELINE") else "CONTEXT"
    lname = name.lower()
    if any(t in lname for t in ("tool", "function")) or lname.startswith(("get_", "lookup_", "search_", "fetch_", "send_", "create_")):
        return "TOOL"
    if any(t in lname for t in ("retriev", "vector", "search_index", "browse")):
        return "RETRIEVER"
    if any(t in lname for t in ("guard", "policy_check", "moderation")):
        return "GUARDRAIL"
    if any(t in lname for t in ("llm", "chat", "completion", "model")):
        return "LLM"
    return "AGENT"


_TOOL_NAME_RE = re.compile(r"(?:tool\.call|tool|function)[:./\-]+([A-Za-z_][\w.\-]*)$", re.I)


def _extract_tool(span: Dict[str, Any], attrs: Dict[str, Any], kind: str, name: str) -> Optional[str]:
    t = _first(
        span, "tool_name", "tool", "toolName",
        default=_first(attrs, "tool_name", "tool", "tool.name", "toolName", "function.name", "mcp.tool.name"),
    )
    if isinstance(t, dict):
        t = _first(t, "name")
    if not t and kind == "TOOL":
        m = _TOOL_NAME_RE.search(name or "")
        if m:
            t = m.group(1)
        elif name and not any(x in name.lower() for x in ("call", "invoke", "span")):
            t = name
    return str(t) if t else None


def _arg_keys(value: Any) -> Any:
    """Pull arguments out of common wrappers."""
    value = _maybe_json(value)
    if isinstance(value, dict):
        for k in ("args", "arguments", "tool_args", "input", "parameters", "params"):
            if k in value and isinstance(value[k], (dict, list)):
                return value[k]
            if k in value and isinstance(value[k], str) and value[k].strip()[:1] in "{[":
                parsed = _maybe_json(value[k])
                if isinstance(parsed, (dict, list)):
                    return parsed
    return value


def _extract_args(span: Dict[str, Any], attrs: Dict[str, Any]) -> Any:
    val = _first(
        span, "tool_args", "args", "arguments", "tool_input", "input_args",
        default=_first(attrs, "tool_args", "args", "arguments", "tool.parameters", "tool.parameters_json_schema", "input.arguments"),
    )
    if val is None:
        inp = span.get("input")
        if isinstance(inp, dict):
            for k in ("args", "arguments", "tool_args", "input"):
                if k in inp:
                    val = inp[k]
                    break
    return _arg_keys(val)


def _extract_result(span: Dict[str, Any], attrs: Dict[str, Any]) -> Any:
    for src in (span, attrs):
        for k in ("tool_result", "result", "observation", "tool_output", "output_result", "tool.response"):
            if k in src and src[k] is not None:
                return _maybe_json(src[k])
    out = span.get("output")
    if isinstance(out, dict):
        for k in ("result", "tool_result", "observation", "data"):
            if k in out:
                return _maybe_json(out[k])
    return None


def _extract_input_text(span: Dict[str, Any], attrs: Dict[str, Any]) -> str:
    for k in ("input_text", "prompt", "instruction", "query"):
        v = span.get(k)
        if isinstance(v, str) and v.strip():
            return v
    for k in ("input_text", "prompt", "input.value", "prompt_text"):
        v = attrs.get(k)
        if isinstance(v, str) and v.strip():
            return v
    v = span.get("input")
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        for k in ("text", "content", "prompt", "message", "query"):
            if isinstance(v.get(k), str):
                return v[k]
    return ""


def _extract_output_text(span: Dict[str, Any], attrs: Dict[str, Any]) -> str:
    for k in ("output_text", "completion", "response", "answer", "text"):
        v = span.get(k)
        if isinstance(v, str) and v.strip():
            return v
    for k in ("output_text", "completion", "output.value", "response_text"):
        v = attrs.get(k)
        if isinstance(v, str) and v.strip():
            return v
    v = span.get("output")
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        for k in ("text", "content", "completion", "message", "answer", "response"):
            if isinstance(v.get(k), str):
                return v[k]
            if isinstance(v.get(k), dict) and isinstance(v[k].get("content"), str):
                return v[k]["content"]
    return ""


def _extract_status(span: Dict[str, Any], attrs: Dict[str, Any]) -> tuple:
    raw = _first(span, "status", "status_code", "level", default=_first(attrs, "status", "status_code", "level"))
    msg = _first(span, "status_message", "error", "error_message", "exception", "message", default=_first(attrs, "status_message", "error", "error_message"))
    if isinstance(msg, dict):
        msg = _as_text(msg)
    msg = str(msg) if msg else ""
    status = _norm_status(raw)
    err = span.get("error")
    if err and (not status or status == "OK"):
        status = "ERROR"
        if not msg:
            msg = _as_text(err)
    if not status:
        status = "ERROR" if msg and not raw and err else ("OK" if not msg else "ERROR")
    return status, msg


def _span_to_step(span: Dict[str, Any], pos: int) -> Step:
    attrs = span.get("attributes") if isinstance(span.get("attributes"), dict) else {}
    name = str(_first(span, "name", "span_name", "operation_name", "tool_name", default="") or "")
    kind = _norm_kind(span, name)
    status, status_message = _extract_status(span, attrs)
    step_index = _first(span, "step_index", "step", "step_number", "index", default=_first(attrs, "step_index", "step"))
    try:
        step_index = int(step_index)
    except (TypeError, ValueError):
        step_index = pos
    start_ns = _first(span, "start_ns", "start_time_ns", "timestamp_ns")
    try:
        start_ns = int(start_ns) if start_ns is not None else None
    except (TypeError, ValueError):
        start_ns = None
    dur = _first(span, "duration_ms", "latency_ms")
    try:
        dur = float(dur) if dur is not None else None
    except (TypeError, ValueError):
        dur = None
    span_id = str(_first(span, "span_id", "id", default="") or "")
    return Step(
        pos=pos,
        step_index=step_index,
        span_id=span_id,
        parent_span_id=str(_first(span, "parent_span_id", "parent_id", default="") or ""),
        kind=kind,
        name=name or (kind.lower() + ".step"),
        status=status,
        status_message=status_message,
        tool=_extract_tool(span, attrs, kind, name),
        args=_extract_args(span, attrs),
        result=_extract_result(span, attrs),
        input_text=_extract_input_text(span, attrs),
        output_text=_extract_output_text(span, attrs),
        start_ns=start_ns,
        duration_ms=dur,
        attributes=attrs,
    )


# --------------------------------------------------------------------------- #
# OpenAI-style messages
# --------------------------------------------------------------------------- #

def _steps_from_messages(messages: List[Dict[str, Any]]) -> tuple:
    """Return (steps, system_prompt, task)."""
    steps: List[Step] = []
    system_parts: List[str] = []
    task = ""
    pending_by_id: Dict[str, Step] = {}
    pending_fifo: List[Step] = []
    pos = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).lower()
        content = _as_text(msg.get("content") or msg.get("text") or "")
        if role == "system":
            system_parts.append(content)
            continue
        if role == "user":
            if not task:
                task = content
            continue
        if role in ("assistant", "ai", "model"):
            st = Step(pos=pos, step_index=pos, span_id=str(msg.get("id") or f"m{pos:02d}"), kind="LLM", name="assistant", output_text=content)
            steps.append(st)
            pos += 1
            for call in msg.get("tool_calls") or []:
                fn = (call or {}).get("function") or {}
                cid = str((call or {}).get("id") or f"call-{pos:02d}")
                tstep = Step(
                    pos=pos, step_index=pos, span_id=cid, kind="TOOL",
                    name=str(fn.get("name") or "tool"), tool=str(fn.get("name") or "tool"),
                    args=_maybe_json(fn.get("arguments")), status="OK",
                )
                steps.append(tstep)
                pending_by_id[cid] = tstep
                pending_fifo.append(tstep)
                pos += 1
            continue
        if role == "tool":
            cid = str(msg.get("tool_call_id") or msg.get("id") or "")
            target = pending_by_id.get(cid)
            if target is None and pending_fifo:
                target = pending_fifo[0]
            if target is None:
                target = Step(pos=pos, step_index=pos, kind="TOOL", name=str(msg.get("name") or "tool"), tool=str(msg.get("name") or "tool"))
                steps.append(target)
                pos += 1
            parsed = _maybe_json(content)
            target.result = parsed
            target.output_text = content
            if isinstance(parsed, dict) and (parsed.get("error") or parsed.get("ok") is False or str(parsed.get("status", "")).lower() in ("error", "failed")):
                target.status = "ERROR"
            if target in pending_fifo:
                pending_fifo.remove(target)
            pending_by_id.pop(cid, None)
    return steps, "\n".join(system_parts), task


# --------------------------------------------------------------------------- #
# Run normalization
# --------------------------------------------------------------------------- #

def _final_from_steps(steps: List[Step]) -> Optional[str]:
    """Last substantive LLM/AGENT answer that comes after the last tool/retrieval step."""
    last_action_pos = -1
    for s in steps:
        if s.kind in ("TOOL", "RETRIEVER"):
            last_action_pos = max(last_action_pos, s.pos)
    for s in reversed(steps):
        if s.pos <= last_action_pos:
            break
        if s.kind in ("LLM", "AGENT") and s.output_text.strip():
            return s.output_text.strip()
    return None


def _norm_run_status(raw_value: Any, final_answer: Optional[str]) -> str:
    if raw_value is None:
        return "unknown"
    s = str(raw_value).strip().upper().replace(" ", "_")
    if s in _OK_RUN_STATUS:
        return "completed"
    if s in _TRUNCATED_RUN_STATUS:
        return "truncated"
    if s in _ERROR_RUN_STATUS:
        return "error"
    return "unknown"


def _ensure_unique_ids(steps: List[Step], trace_id: str) -> None:
    seen: Dict[str, int] = {}
    for i, s in enumerate(steps):
        base = s.span_id or f"{trace_id[-6:]}-s{i:02d}"
        if base in seen:
            seen[base] += 1
            base = f"{base}-{seen[base]}"
        else:
            seen[base] = 1
        s.span_id = base


def normalize_run(raw: Dict[str, Any]) -> Run:
    """Normalize one raw run record (or a dict with grouped ``spans``)."""
    trace_id = str(_first(raw, "trace_id", "traceId", "run_id", "id", default="") or "")
    if not trace_id:
        digest = hashlib.sha1(json.dumps(raw, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        trace_id = digest[:32]

    span_dicts: List[Dict[str, Any]] = []
    for key in ("spans", "steps", "events"):
        v = raw.get(key)
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            span_dicts = list(v)
            break

    system_from_msgs = task_from_msgs = ""
    if not span_dicts and isinstance(raw.get("messages"), list):
        steps, system_from_msgs, task_from_msgs = _steps_from_messages(raw["messages"])
    else:
        steps = [_span_to_step(s, i) for i, s in enumerate(span_dicts)]

    # Ensure each step has its trace id and stable chronological order.
    for s in steps:
        s.attributes = dict(s.attributes or {})
        s.attributes.setdefault("trace_id", trace_id)

    if any(s.start_ns is not None for s in steps):
        # stable sort: recorded step order unless timestamps clearly disagree
        if all(s.start_ns is not None for s in steps):
            steps.sort(key=lambda s: (s.start_ns, s.step_index, s.pos))
    # If step_index duplicates (e.g. built-in column default 0), fall back to position.
    idxs = [s.step_index for s in steps]
    if steps and (len(set(idxs)) < len(steps)):
        base = min(idxs) if idxs else 0
        # keep non-zero monotonic values if mostly unique, else renumber 0..n-1
        for i, s in enumerate(steps):
            s.step_index = base + i
    for i, s in enumerate(steps):
        s.pos = i

    _ensure_unique_ids(steps, trace_id)

    task = _first(raw, "user_task", "task", "goal", "question", "user_request", "user_query", "prompt_text", "prompt", "query")
    if isinstance(task, (dict, list)):
        task = _as_text(task)
    task = str(task or "") or task_from_msgs
    if not task:
        for s in steps:
            v = _first(s.attributes, "user_task", "task", "goal", "run.user_task")
            if isinstance(v, str) and v.strip():
                task = v.strip()
                break
    if not task:
        for s in steps:
            if s.kind == "LLM" and s.input_text.strip():
                task = s.input_text.strip()
                break

    system_prompt = _first(raw, "system_prompt", "policy", "instructions", "developer_prompt", "system")
    if isinstance(system_prompt, (dict, list)):
        system_prompt = _as_text(system_prompt)
    system_prompt = str(system_prompt or "") or system_from_msgs
    if not system_prompt:
        for s in steps:
            v = _first(s.attributes, "system_prompt", "policy", "instructions", "run.system_prompt")
            if isinstance(v, str) and v.strip():
                system_prompt = v.strip()
                break
    if not system_prompt:
        for s in steps:
            if s.kind == "CONTEXT" and s.output_text.strip():
                system_prompt = s.output_text.strip()
                break

    explicit_final = _first(raw, "final_answer", "final_response", "answer", "response", "output", "result")
    if explicit_final is not None and not isinstance(explicit_final, str):
        explicit_final = _as_text(explicit_final)
    if explicit_final is not None:
        explicit_final = explicit_final.strip() or None
    final_answer = explicit_final if explicit_final is not None else _final_from_steps(steps)

    raw_status = _first(raw, "run_status", "status", "outcome", "state")
    status = _norm_run_status(raw_status, final_answer)

    agent_name = str(_first(raw, "agent_name", "agent", "assistant_name", default="") or "")
    scenario_id = str(_first(raw, "scenario_id", "task_id", "group_id", "pair_id", "scenario", default="") or "")

    meta: Dict[str, Any] = {}
    if raw_status is not None:
        meta["raw_status"] = raw_status
    if raw.get("role"):
        meta["role"] = raw.get("role")
    return Run(
        trace_id=trace_id,
        steps=steps,
        task=task,
        system_prompt=system_prompt,
        final_answer=final_answer,
        status=status,
        agent_name=agent_name,
        scenario_id=scenario_id,
        meta=meta,
        raw=raw,
    )


# --------------------------------------------------------------------------- #
# Loading files / dirs
# --------------------------------------------------------------------------- #

def _looks_like_flat_span(rec: Dict[str, Any]) -> bool:
    if any(k in rec for k in ("spans", "steps", "messages", "final_answer", "user_task", "system_prompt")):
        return False
    return bool(("trace_id" in rec or "traceId" in rec) and any(k in rec for k in ("kind", "span_kind", "span_id", "step_index", "tool_name", "name")))


def _read_records(path: str) -> List[Any]:
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    stripped = text.lstrip()
    if not stripped:
        return []
    if stripped[:1] in "[\n\r\t {":
        # Try whole-file JSON first (a list of runs/spans, or one run object).
        try:
            data = json.loads(text)
            if isinstance(data, list):
                return data
            if isinstance(data, dict):
                for key in ("runs", "traces", "spans", "records", "data"):
                    if isinstance(data.get(key), list):
                        return data[key]
                return [data]
        except ValueError:
            pass
    records: List[Any] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    return records


def load_runs(path: str) -> List[Run]:
    """Load runs from a JSON/JSONL file or every JSON/JSONL file in a directory."""
    files: List[str] = []
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.lower().endswith((".jsonl", ".json", ".ndjson")):
                files.append(os.path.join(path, name))
    else:
        files = [path]

    records: List[Dict[str, Any]] = []
    for f in files:
        for rec in _read_records(f):
            if isinstance(rec, dict):
                records.append(rec)
            elif isinstance(rec, list):
                records.extend(x for x in rec if isinstance(x, dict))

    runs: List[Run] = []
    flat_spans: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        if _looks_like_flat_span(rec):
            tid = str(_first(rec, "trace_id", "traceId", default=""))
            if not tid:
                tid = hashlib.sha1(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()[:32]
            flat_spans.setdefault(tid, []).append(rec)
        else:
            runs.append(normalize_run(rec))
    for tid, spans in flat_spans.items():
        runs.append(normalize_run({"trace_id": tid, "spans": spans}))
    return runs
