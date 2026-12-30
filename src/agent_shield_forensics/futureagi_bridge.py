"""Optional Future AGI hooks (TraceAI tracing + Agent Learning Kit evals).

The core tool never requires Future AGI to run. When ``FI_API_KEY`` and
``FI_SECRET_KEY`` are set and ``fi-instrumentation-otel`` is installed, scans can be
exported as OpenTelemetry spans to Future AGI Observe. The Agent Learning Kit is
used the same optional way to score how faithful each explanation is to the
evidence spans it cites.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .detector import analyze_run
from .models import Run, TraceVerdict
from .signals import result_to_text, step_text


def credentials_present() -> bool:
    return bool(os.environ.get("FI_API_KEY") and os.environ.get("FI_SECRET_KEY"))


def instrumentation_available() -> bool:
    try:
        import fi_instrumentation  # noqa: F401
        return True
    except Exception:
        return False


def bridge_status() -> Dict[str, Any]:
    cred = credentials_present()
    pkg = instrumentation_available()
    return {"credentials_present": cred, "instrumentation_available": pkg, "ready": cred and pkg}


def create_tracer(project_name: str = "agentshield-forensics", provider: Any = None):
    """Return ``(provider, tracer)`` exported to Future AGI via TraceAI, or ``(None, None)``.

    Pass ``provider`` to inject a tracer provider (used by tests); when omitted the
    function only activates if credentials and the package are present.
    """
    owned = provider is None
    if provider is None:
        if not credentials_present():
            return None, None
        if not instrumentation_available():
            return None, None
        try:
            from fi_instrumentation import register  # type: ignore
            from fi_instrumentation.fi_types import ProjectType  # type: ignore

            provider = register(project_name=project_name, project_type=ProjectType.OBSERVE)
        except Exception:
            return None, None
    try:
        tracer = provider.get_tracer("agentshield-forensics")
    except Exception:
        return None, None
    return provider, tracer


def traced_scan(runs: Sequence[Run], block_at: int = 60, project_name: str = "agentshield-forensics",
                provider: Any = None) -> Dict[str, Any]:
    """Run the detector and emit one TraceAI span per scanned trace (when enabled)."""
    active_provider, tracer = create_tracer(project_name=project_name, provider=provider)
    verdicts: List[TraceVerdict] = []
    if tracer is None:
        for run in runs:
            verdicts.append(analyze_run(run, block_at=block_at))
        return {"traced": False, "spans_emitted": 0, "verdicts": verdicts}

    for run in runs:
        with tracer.start_as_current_span("agentshield.scan_trace") as span:
            try:
                span.set_attribute("agentshield.trace_id", run.trace_id)
                span.set_attribute("agentshield.step_count", len(run.steps))
            except Exception:
                pass
            v = analyze_run(run, block_at=block_at)
            verdicts.append(v)
            try:
                span.set_attribute("agentshield.failed", bool(v.failed))
                span.set_attribute("agentshield.failure_type", v.failure_type or "NONE")
                span.set_attribute("agentshield.failure_step", int(v.failure_step) if v.failure_step is not None else -1)
                span.set_attribute("agentshield.confidence", int(v.confidence))
                if v.findings:
                    span.set_attribute("agentshield.rule_id", v.findings[0].rule_id)
                    span.set_attribute("agentshield.rule_title", v.findings[0].title)
                span.add_event("verdict", {
                    "trace_id": v.trace_id,
                    "failed": bool(v.failed),
                    "failure_type": v.failure_type or "NONE",
                    "failure_step": v.failure_step if v.failure_step is not None else -1,
                    "explanation": (v.explanation or "")[:500],
                })
            except Exception:
                pass
    return {"traced": True, "spans_emitted": len(verdicts), "verdicts": verdicts, "provider": active_provider}


def shutdown_provider(provider: Any) -> None:
    if provider is None:
        return
    for fn in ("force_flush", "shutdown"):
        try:
            getattr(provider, fn)()
        except Exception:
            pass


def build_faithfulness_records(runs: Sequence[Run], verdicts: Sequence[TraceVerdict]) -> List[Dict[str, str]]:
    """Prepare (output, context) pairs for Agent Learning Kit faithfulness scoring.

    output  = the detector's explanation
    context = the text of the evidence spans it cites (so the eval checks that the
              explanation is actually supported by the recorded steps, not invented)
    """
    by_id = {r.trace_id: r for r in runs}
    records: List[Dict[str, str]] = []
    for v in verdicts:
        if not v.failed or not v.findings:
            continue
        run = by_id.get(v.trace_id)
        if run is None:
            continue
        f = v.findings[0]
        evidence_texts = []
        for s in run.steps:
            if s.span_id in (f.evidence_span_ids or []):
                evidence_texts.append("step %d (%s %s, status %s): %s" % (
                    s.step_index, s.kind, s.tool or s.name, s.status, step_text(s)[:600]))
        if not evidence_texts:
            evidence_texts.append("final answer: %s" % (run.final_answer or ""))
        records.append({
            "trace_id": v.trace_id,
            "output": "%s. %s" % (f.title, v.explanation),
            "context": "\n".join(evidence_texts)[:4000],
        })
    return records


def alk_faithfulness(records: Sequence[Dict[str, str]], eval_fn: Optional[Callable[..., Any]] = None,
                     limit: int = 25) -> Dict[str, Any]:
    """Score explanation faithfulness with ``fi.alk.evals.evaluate`` when installed."""
    if eval_fn is None:
        try:
            from fi.alk.evals import evaluate as eval_fn  # type: ignore
        except Exception:
            return {"available": False, "scores": [], "note": "pip install 'agent-learning-kit[nli]' to enable"}
    scores: List[Dict[str, Any]] = []
    for rec in list(records)[:limit]:
        try:
            res = eval_fn("faithfulness", output=rec["output"], context=rec["context"])
            scores.append({
                "trace_id": rec.get("trace_id"),
                "score": float(getattr(res, "score", 0.0) or 0.0),
                "passed": bool(getattr(res, "passed", False)),
            })
        except Exception as exc:  # pragma: no cover - depends on optional package
            scores.append({"trace_id": rec.get("trace_id"), "error": str(exc)[:200]})
    numeric = [s["score"] for s in scores if "score" in s]
    return {
        "available": True,
        "count": len(scores),
        "mean_score": round(sum(numeric) / len(numeric), 4) if numeric else 0.0,
        "passed": sum(1 for s in scores if s.get("passed")),
        "scores": scores,
    }
