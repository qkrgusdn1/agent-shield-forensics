"""JSON and terminal report rendering."""

from __future__ import annotations

import datetime
from typing import Any, Dict, Iterable, List, Optional

from .models import TraceVerdict

SCHEMA_VERSION = "1.0"


def build_report(verdicts: Iterable[TraceVerdict], source: Optional[Dict[str, Any]] = None,
                 trajectdb: Optional[Dict[str, Any]] = None, engine_version: str = "0.2.0") -> Dict[str, Any]:
    traces = [v.to_dict() for v in verdicts]
    by_type: Dict[str, int] = {}
    for v in verdicts:
        if v.failed:
            key = v.failure_type or "UNKNOWN"
            by_type[key] = by_type.get(key, 0) + 1
    failed = sum(1 for v in verdicts if v.failed)
    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "engine_version": engine_version,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "source": source or {},
        "summary": {
            "runs": len(traces),
            "failed": failed,
            "passed": len(traces) - failed,
            "by_failure_type": by_type,
        },
        "traces": traces,
    }
    if trajectdb is not None:
        report["trajectdb"] = trajectdb
    return report


def render_table(report: Dict[str, Any], max_explain: int = 40) -> str:
    lines: List[str] = []
    s = report.get("summary", {})
    lines.append("Agent Shield Forensics — %d runs · %d failed · %d passed" % (s.get("runs", 0), s.get("failed", 0), s.get("passed", 0)))
    if s.get("by_failure_type"):
        lines.append("  by type: " + ", ".join("%s=%d" % (k, v) for k, v in sorted(s["by_failure_type"].items())))
    tdb = report.get("trajectdb") or {}
    if tdb.get("prescreen"):
        ps = tdb["prescreen"]
        parts = []
        for name, d in ps.items():
            parts.append("%s=%d" % (name, len(d.get("trace_ids", []))))
        lines.append("  ATQL TRAJECTORY prescreen: " + ", ".join(parts))
    lines.append("")
    lines.append("%-10s %-6s %-17s %-5s %-8s %-5s %s" % ("TRACE", "FAILED", "TYPE", "STEP", "RULE", "CONF", "ROOT CAUSE"))
    lines.append("-" * 110)
    for t in report.get("traces", []):
        tid = str(t.get("trace_id", ""))[:8]
        if not t.get("failed"):
            lines.append("%-10s %-6s %-17s %-5s %-8s %-5s %s" % (tid, "no", "-", "-", "-", "-", "-"))
            continue
        f = (t.get("findings") or [{}])[0]
        lines.append("%-10s %-6s %-17s %-5s %-8s %-5s %s" % (
            tid, "YES", t.get("failure_type") or "-", str(t.get("failure_step")), f.get("rule_id", "-"),
            str(t.get("confidence")), (t.get("root_cause") or "")[:60],
        ))
    fails = [t for t in report.get("traces", []) if t.get("failed")]
    if fails:
        lines.append("")
        lines.append("Explanations")
        for t in fails[:max_explain]:
            lines.append("- %s  step %s · %s — %s" % (str(t.get("trace_id"))[:8], t.get("failure_step"), t.get("failure_type"), t.get("explanation")))
    return "\n".join(lines) + "\n"


def render_verdict(verdict: Dict[str, Any]) -> str:
    if not verdict.get("failed"):
        return "PASSED — no failure rule fired (steps: %d)" % verdict.get("step_count", 0)
    f = (verdict.get("findings") or [{}])[0]
    return (
        "FAILED — %s at step %s (span %s, confidence %s)\n"
        "  rule: %s · %s\n"
        "  explanation: %s\n"
        "  evidence spans: %s"
        % (verdict.get("failure_type"), verdict.get("failure_step"), verdict.get("failure_span_id"),
           verdict.get("confidence"), f.get("rule_id"), f.get("title"), verdict.get("explanation"),
           ", ".join(f.get("evidence_span_ids") or []))
    )
