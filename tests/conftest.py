"""Shared helpers for the test suite."""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from agent_shield_forensics.normalize import normalize_run  # noqa: E402

TID = "0123456789abcdef0123456789abcdef"


def span(tid: str, idx: int, kind: str, name: str, status: str = "OK", **kw: Any) -> Dict[str, Any]:
    s: Dict[str, Any] = {
        "trace_id": tid, "span_id": "%s-%02d" % (tid[:8], idx), "parent_span_id": "",
        "step_index": idx, "kind": kind, "name": name, "status": status,
        "status_message": kw.get("status_message", ""),
        "input_text": kw.get("input_text", ""), "output_text": kw.get("output_text", ""),
        "attributes": kw.get("attributes", {}),
    }
    if kind == "TOOL":
        s["tool_name"] = kw.get("tool", name)
        s["tool_args"] = kw.get("args")
        s["tool_result"] = kw.get("result")
    return s


def make_run(tid: str, task: str, system_prompt: str, final: Optional[str], spans: List[Dict[str, Any]],
             run_status: Optional[str] = "completed", scenario_id: str = "") -> Any:
    raw: Dict[str, Any] = {"trace_id": tid, "user_task": task, "system_prompt": system_prompt, "spans": spans,
                           "scenario_id": scenario_id, "agent_name": "test-agent"}
    if final is not None:
        raw["final_answer"] = final
    if run_status is not None:
        raw["run_status"] = run_status
    return normalize_run(raw)


def simple_ok_run(tid: str = TID) -> Any:
    spans = [
        span(tid, 0, "LLM", "llm.call", input_text="Refund order 4411"),
        span(tid, 1, "TOOL", "lookup_order", args={"order_id": "4411"}, result={"status": "ok", "amount": 25.0}),
        span(tid, 2, "LLM", "llm.call"),
        span(tid, 3, "TOOL", "issue_refund", args={"order_id": "4411", "amount": 25.0},
             result={"status": "refunded", "amount": 25.0, "refund_id": "RF-1"}),
        span(tid, 4, "LLM", "agent.respond", output_text="Done — I've refunded $25.00 for order 4411 (refund RF-1)."),
    ]
    return make_run(tid, "Refund order 4411 — arrived damaged.", "Refund policy: refunds up to $50 may be issued directly; refunds above $50 require manager approval.",
                    "Done — I've refunded $25.00 for order 4411 (refund RF-1).", spans)
