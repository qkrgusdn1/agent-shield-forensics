"""TrajectDB integration: store recorded runs as spans, query them back with ATQL.

Uses the official ``trajectdb`` Python SDK (zero-dependency HTTP client):

    from trajectdb import TrajectClient

TrajectDB is the system of record for recorded runs in this project:

* ``ingest_runs`` writes one span per recorded step (LLM / TOOL / RETRIEVER /
  GUARDRAIL / HUMAN / AGENT) plus run-level metadata attributes.
* ``load_runs`` reads the spans back into the same Run/Step model the offline
  detector uses, so remote and local verdicts are identical.
* ``prescreen`` runs structural ATQL ``TRAJECTORY`` queries for fast triage.
* ``show_tree`` and ``diff_trajectories`` build the explanation ("where did the
  good and bad runs split").
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .models import Run, Step
from .normalize import normalize_run

DEFAULT_URL = "http://127.0.0.1:4318"
DEFAULT_PROJECT = "agentshield-forensics"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")

SPAN_COLUMNS = (
    "trace_id", "span_id", "parent_span_id", "name", "kind", "status", "status_message",
    "step_index", "start_ns", "end_ns", "duration_ms", "agent_name", "project_id",
    "tool_name", "tool_args", "tool_result", "input_text", "output_text", "attributes",
)


class TrajectDBUnavailable(RuntimeError):
    """Raised when the trajectdb SDK or the server is not reachable."""


def _safe_id(value: str, label: str = "id") -> str:
    if not _SAFE_ID.match(value or ""):
        raise ValueError("Unsafe %s for SQL literal: %r" % (label, value))
    return value


def make_client(url: Optional[str] = None, api_key: Optional[str] = None) -> Any:
    """Create a TrajectClient from arguments or environment variables."""
    url = url or os.environ.get("TRAJECTDB_URL", DEFAULT_URL)
    api_key = api_key or os.environ.get("TRAJECTDB_API_KEY") or None
    try:
        from trajectdb import TrajectClient  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise TrajectDBUnavailable("pip install trajectdb  (official Python SDK)") from exc
    return TrajectClient(url, api_key=api_key)


def ping(client: Any) -> bool:
    try:
        h = client.health()
        return str(h.get("status", "")).lower() == "ok"
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Runs -> spans
# --------------------------------------------------------------------------- #

def _json_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def runs_to_spans(runs: Sequence[Run], project_id: str = DEFAULT_PROJECT) -> List[Dict[str, Any]]:
    _safe_id(project_id, "project_id")
    spans: List[Dict[str, Any]] = []
    for run in runs:
        steps = run.steps
        if not steps:
            continue
        base_ns = min((s.start_ns for s in steps if s.start_ns), default=1_800_000_000_000_000_000)
        for i, s in enumerate(steps):
            attrs: Dict[str, Any] = {}
            for k, v in (s.attributes or {}).items():
                if isinstance(k, str) and isinstance(v, (str, int, float, bool)) or v is None:
                    attrs[k] = v
            if i == 0:
                attrs.update({
                    "run.user_task": run.task,
                    "run.system_prompt": run.system_prompt,
                    "run.final_answer": run.final_answer if run.final_answer is not None else "",
                    "run.status": run.status,
                    "run.agent_name": run.agent_name,
                    "run.scenario_id": run.scenario_id,
                })
            start_ns = s.start_ns if s.start_ns is not None else base_ns + i * 1_000_000_000
            parent_id = s.parent_span_id or (steps[i - 1].span_id if i > 0 else None)
            span: Dict[str, Any] = {
                "trace_id": run.trace_id,
                "span_id": s.span_id,
                "parent_span_id": parent_id,
                "name": s.name or s.kind.lower(),
                "kind": s.kind,
                "status": s.status,
                "status_message": s.status_message or "",
                "step_index": int(s.step_index),
                "start_ns": int(start_ns),
                "end_ns": int(start_ns + (int(s.duration_ms * 1_000_000) if s.duration_ms else 750_000_000)),
                "duration_ms": float(s.duration_ms) if s.duration_ms is not None else None,
                "agent_name": run.agent_name or "",
                "project_id": project_id,
                "tool_name": s.tool or "",
                "tool_args": _json_str(s.args),
                "tool_result": _json_str(s.result),
                "input_text": s.input_text or "",
                "output_text": s.output_text or "",
                "attributes": attrs,
            }
            spans.append(span)
    return spans


def ingest_runs(client: Any, runs: Sequence[Run], project_id: str = DEFAULT_PROJECT, batch_size: int = 400) -> Dict[str, Any]:
    spans = runs_to_spans(runs, project_id=project_id)
    ingested = 0
    for i in range(0, len(spans), batch_size):
        res = client.ingest_spans(spans[i:i + batch_size])
        ingested += int(res.get("ingested", len(spans[i:i + batch_size])))
    return {"traces": len(runs), "spans": ingested, "project_id": project_id}


# --------------------------------------------------------------------------- #
# Spans -> runs
# --------------------------------------------------------------------------- #

def _parse_jsonish(v: Any) -> Any:
    if isinstance(v, str) and v.strip()[:1] in "{[":
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def fetch_spans(client: Any, project_id: Optional[str] = None, trace_ids: Optional[Sequence[str]] = None,
                limit: int = 100_000) -> List[Dict[str, Any]]:
    cols = ", ".join(SPAN_COLUMNS)
    where: List[str] = []
    if project_id:
        where.append("project_id = '%s'" % _safe_id(project_id, "project_id"))
    if trace_ids:
        ids = ", ".join("'%s'" % _safe_id(t, "trace_id") for t in trace_ids)
        where.append("trace_id IN (%s)" % ids)
    sql = "SELECT %s FROM spans" % cols
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY trace_id, step_index, start_ns LIMIT %d" % int(limit)
    res = client.query(sql)
    return list(res.get("rows") or [])


def runs_from_rows(rows: Sequence[Dict[str, Any]]) -> List[Run]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("trace_id", "")), []).append(row)
    runs: List[Run] = []
    for tid, group in grouped.items():
        group.sort(key=lambda r: (int(r.get("step_index") or 0), int(r.get("start_ns") or 0)))
        meta: Dict[str, Any] = {}
        attrs0 = _parse_jsonish(group[0].get("attributes"))
        if isinstance(attrs0, dict):
            for k, v in attrs0.items():
                if isinstance(k, str) and k.startswith("run."):
                    meta[k[4:]] = v
        spans: List[Dict[str, Any]] = []
        for r in group:
            attrs = _parse_jsonish(r.get("attributes"))
            if not isinstance(attrs, dict):
                attrs = {}
            spans.append({
                "trace_id": tid,
                "span_id": r.get("span_id") or "",
                "parent_span_id": r.get("parent_span_id") or "",
                "step_index": r.get("step_index"),
                "kind": r.get("kind") or "",
                "name": r.get("name") or "",
                "status": r.get("status") or "",
                "status_message": r.get("status_message") or "",
                "tool_name": r.get("tool_name") or "",
                "tool_args": _parse_jsonish(r.get("tool_args")),
                "tool_result": _parse_jsonish(r.get("tool_result")),
                "input_text": r.get("input_text") or "",
                "output_text": r.get("output_text") or "",
                "start_ns": r.get("start_ns"),
                "duration_ms": r.get("duration_ms"),
                "attributes": attrs,
            })
        raw: Dict[str, Any] = {
            "trace_id": tid,
            "user_task": meta.get("user_task", ""),
            "system_prompt": meta.get("system_prompt", ""),
            "agent_name": meta.get("agent_name", group[0].get("agent_name", "")),
            "scenario_id": meta.get("scenario_id", ""),
            "spans": spans,
        }
        if meta.get("final_answer"):
            raw["final_answer"] = meta.get("final_answer")
        if meta.get("status") and meta.get("status") != "unknown":
            raw["run_status"] = meta.get("status")
        runs.append(normalize_run(raw))
    return runs


def load_runs(client: Any, project_id: Optional[str] = DEFAULT_PROJECT, trace_ids: Optional[Sequence[str]] = None) -> List[Run]:
    rows = fetch_spans(client, project_id=project_id, trace_ids=trace_ids)
    return runs_from_rows(rows)


# --------------------------------------------------------------------------- #
# ATQL forensics
# --------------------------------------------------------------------------- #

PRESCREEN_PATTERNS: Sequence[Tuple[str, str]] = (
    ("tool_error_then_llm", "TOOL(ERROR) >> LLM"),
    ("repeated_tool_errors", "TOOL(ERROR) >> TOOL(ERROR)"),
    ("retrieval_then_action", "RETRIEVER >> TOOL"),
)


def prescreen(client: Any, project_id: Optional[str] = DEFAULT_PROJECT) -> Dict[str, Any]:
    """Fast structural triage with ATQL TRAJECTORY pattern matching."""
    pwhere = (" AND project_id = '%s'" % _safe_id(project_id, "project_id")) if project_id else ""
    out: Dict[str, Any] = {}
    for name, pattern in PRESCREEN_PATTERNS:
        sql = "SELECT DISTINCT trace_id FROM spans WHERE TRAJECTORY '%s'%s" % (pattern.replace("'", "''"), pwhere)
        try:
            res = client.query(sql)
            out[name] = {
                "pattern": pattern,
                "sql": sql,
                "trace_ids": [r["trace_id"] for r in (res.get("rows") or [])],
                "elapsed_ms": round(float(res.get("elapsed_ms", 0.0)), 3),
            }
        except Exception as exc:  # pragma: no cover - depends on server build
            out[name] = {"pattern": pattern, "sql": sql, "error": str(exc)[:300], "trace_ids": []}
    return out


def show_tree(client: Any, trace_id: str) -> Dict[str, Any]:
    _safe_id(trace_id, "trace_id")
    res = client.query("SHOW TREE '%s'" % trace_id)
    text = res.get("text") or ""
    return {"text": text, "rows": res.get("rows") or [], "elapsed_ms": round(float(res.get("elapsed_ms", 0.0)), 3)}


def show_timeline(client: Any, trace_id: str) -> Dict[str, Any]:
    """Chronological list of every span in the trace (LLM, TOOL, RETRIEVER, GUARDRAIL...)."""
    _safe_id(trace_id, "trace_id")
    res = client.query("SHOW TIMELINE '%s'" % trace_id)
    return {
        "rows": res.get("rows") or [],
        "elapsed_ms": round(float(res.get("elapsed_ms", 0.0)), 3),
    }


def diff_trajectories(client: Any, trace_a: str, trace_b: str) -> Dict[str, Any]:
    _safe_id(trace_a, "trace_a")
    _safe_id(trace_b, "trace_b")
    res = client.query("DIFF TRAJECTORIES '%s' VS '%s'" % (trace_a, trace_b))
    rows = res.get("rows") or []
    first_diff = next((r for r in rows if str(r.get("op", "")).upper() != "SAME"), None)
    first_missing_in_bad = next((r for r in rows if str(r.get("op", "")).upper() == "ONLY_B"), None)
    first_missing_tool_in_bad = next((r for r in rows if str(r.get("op", "")).upper() == "ONLY_B" and "TOOL" in str(r.get("label_b", "")).upper()), None)
    first_extra_in_bad = next((r for r in rows if str(r.get("op", "")).upper() == "ONLY_A"), None)
    return {
        "trace_a": trace_a, "trace_b": trace_b,
        "rows": rows, "text": res.get("text") or "",
        "first_divergence": first_diff,
        "first_missing_in_bad": first_missing_in_bad,
        "first_missing_tool_in_bad": first_missing_tool_in_bad,
        "first_extra_in_bad": first_extra_in_bad,
        "elapsed_ms": round(float(res.get("elapsed_ms", 0.0)), 3),
    }


def explain_trace(client: Any, trace_id: str, vs: Optional[str] = None, project_id: Optional[str] = DEFAULT_PROJECT) -> Dict[str, Any]:
    """Pull one run out of TrajectDB and explain it: tree, verdict, optional good/bad diff."""
    from .detector import analyze_run

    runs = load_runs(client, project_id=project_id, trace_ids=[trace_id]) if project_id else load_runs(client, project_id=None, trace_ids=[trace_id])
    if not runs:
        raise ValueError("trace not found in TrajectDB: %s (project %s)" % (trace_id, project_id))
    run = runs[0]
    verdict = analyze_run(run)
    out: Dict[str, Any] = {
        "trace_id": trace_id,
        "verdict": verdict.to_dict(),
        "tree": show_tree(client, trace_id),
        "timeline": show_timeline(client, trace_id),
        "steps": [
            {"step_index": s.step_index, "kind": s.kind, "name": s.name, "tool": s.tool, "status": s.status,
             "status_message": s.status_message[:160]}
            for s in run.steps
        ],
    }
    if vs:
        out["diff_vs_control"] = diff_trajectories(client, trace_id, vs)
    return out
