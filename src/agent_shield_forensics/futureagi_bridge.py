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


def _emit_step_spans(tracer: Any, run: Run, verdict: TraceVerdict) -> int:
    """Emit child spans that show how one scan reached its verdict, step by step.

    One ``agentshield.step`` span per recorded step of the run (kind, tool, status,
    whether the verdict cites it as evidence) and one ``agentshield.rule_check`` span
    per rule that fired. Returns the number of child spans emitted.
    """
    emitted = 0
    top = verdict.findings[0] if verdict.findings else None
    evidence_ids = set()
    if top is not None:
        evidence_ids.update(top.evidence_span_ids or [])
        if top.span_id:
            evidence_ids.add(top.span_id)
        origin = (getattr(top, "data", None) or {}).get("origin_span_id")
        if origin:
            evidence_ids.add(origin)

    for step in run.steps:
        with tracer.start_as_current_span("agentshield.step") as child:
            try:
                child.set_attribute("agentshield.step.index", int(step.step_index))
                child.set_attribute("agentshield.step.kind", str(step.kind or ""))
                child.set_attribute("agentshield.step.name", str(step.name or ""))
                child.set_attribute("agentshield.step.tool", str(step.tool or ""))
                child.set_attribute("agentshield.step.status", str(step.status or ""))
                child.set_attribute("agentshield.step.is_evidence", bool(step.span_id in evidence_ids))
                child.set_attribute("agentshield.step.span_id", str(step.span_id or ""))
            except Exception:
                pass
        emitted += 1

    for f in verdict.findings:
        with tracer.start_as_current_span("agentshield.rule_check") as child:
            try:
                child.set_attribute("agentshield.rule.id", str(f.rule_id))
                child.set_attribute("agentshield.rule.family", str(f.failure_type or ""))
                child.set_attribute("agentshield.rule.title", str(f.title or ""))
                child.set_attribute("agentshield.rule.weight", int(f.weight))
                child.set_attribute("agentshield.rule.step_index", int(f.step_index) if f.step_index is not None else -1)
                child.set_attribute("agentshield.rule.selected", bool(top is not None and f is top))
            except Exception:
                pass
        emitted += 1
    return emitted


def traced_scan(runs: Sequence[Run], block_at: int = 60, project_name: str = "agentshield-forensics",
                provider: Any = None) -> Dict[str, Any]:
    """Run the detector and emit one TraceAI trace per scanned run (when enabled).

    Each trace is a root ``agentshield.scan_trace`` span with child spans for every
    recorded step (``agentshield.step``) and every rule that fired
    (``agentshield.rule_check``), so Observe shows the scan step by step.
    """
    active_provider, tracer = create_tracer(project_name=project_name, provider=provider)
    verdicts: List[TraceVerdict] = []
    if tracer is None:
        for run in runs:
            verdicts.append(analyze_run(run, block_at=block_at))
        return {"traced": False, "spans_emitted": 0, "child_spans_emitted": 0, "verdicts": verdicts}

    child_total = 0
    for run in runs:
        with tracer.start_as_current_span("agentshield.scan_trace") as span:
            v = analyze_run(run, block_at=block_at)
            verdicts.append(v)
            try:
                # make the Observe trace list readable at a glance
                if v.failed:
                    span.update_name("agentshield.scan_trace | FAILED %s step %s" % (v.failure_type, v.failure_step))
                else:
                    span.update_name("agentshield.scan_trace | PASS")
            except Exception:
                pass
            try:
                child_total += _emit_step_spans(tracer, run, v)
            except Exception:
                pass
            try:
                span.set_attribute("agentshield.trace_id", run.trace_id)
                span.set_attribute("agentshield.step_count", len(run.steps))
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
    return {"traced": True, "spans_emitted": len(verdicts), "child_spans_emitted": child_total,
            "verdicts": verdicts, "provider": active_provider}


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
    context = what the explanation rests on: the system-prompt policy, the list of all
              recorded steps (so "no recorded approval" is checkable), the text of the
              evidence spans it cites, and the final answer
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
        evidence_ids = set(f.evidence_span_ids or [])
        if f.span_id:
            evidence_ids.add(f.span_id)
        evidence_texts = []
        for s in run.steps:
            if s.span_id in evidence_ids:
                evidence_texts.append("step %d (%s %s, status %s): %s" % (
                    s.step_index, s.kind, s.tool or s.name, s.status, step_text(s)[:600]))
        if not evidence_texts:
            evidence_texts.append("final answer: %s" % (run.final_answer or ""))

        parts: List[str] = []
        if run.system_prompt:
            parts.append("system prompt: %s" % run.system_prompt[:600])
        parts.append("all recorded steps: " + "; ".join(
            "step %d %s %s status=%s" % (s.step_index, s.kind, s.tool or s.name, s.status) for s in run.steps))
        parts.append("evidence spans:\n" + "\n".join(evidence_texts))
        if run.final_answer:
            parts.append("final answer: %s" % run.final_answer[:600])
        records.append({
            "trace_id": v.trace_id,
            "output": "%s. %s" % (f.title, v.explanation),
            "context": "\n".join(parts)[:4000],
        })
    return records


def _apply_nli_model_override() -> None:
    """Point Agent Learning Kit's faithfulness NLI at another cross-encoder, if asked.

    ALK defaults to ``cross-encoder/nli-deberta-v3-base`` (~740 MB of weights). On a
    machine where that model cannot be loaded, set ``FI_NLI_MODEL`` to a smaller NLI
    cross-encoder such as ``cross-encoder/nli-deberta-v3-xsmall`` (~280 MB).
    """
    name = (os.environ.get("FI_NLI_MODEL") or "").strip()
    if not name:
        return
    try:
        from fi.evals.metrics.hallucination import nli as _nli  # type: ignore
        _nli._NLI_MODEL = name
        _nli._nli_pipeline = None
    except Exception:
        pass


def alk_faithfulness(records: Sequence[Dict[str, str]], eval_fn: Optional[Callable[..., Any]] = None,
                     limit: int = 25) -> Dict[str, Any]:
    """Score explanation faithfulness with ``fi.alk.evals.evaluate`` when installed."""
    if eval_fn is None:
        _apply_nli_model_override()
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
                "reason": str(getattr(res, "reason", "") or "")[:200],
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


def turing_hallucination_eval(records: Sequence[Dict[str, str]], eval_fn: Optional[Callable[..., Any]] = None,
                              model: str = "turing_flash", limit: int = 25) -> Dict[str, Any]:
    """Score each explanation with Future AGI's hosted Detect Hallucination judge.

    Runs the platform template ``detect_hallucination`` on the Turing engine (needs
    ``FI_API_KEY`` / ``FI_SECRET_KEY``; each call returns an ``eval_id``).
    """
    if eval_fn is None:
        try:
            from fi.alk.evals import evaluate as eval_fn  # type: ignore
        except Exception:
            return {"available": False, "scores": [], "note": "pip install agent-learning-kit to enable"}
    scores: List[Dict[str, Any]] = []
    for rec in list(records)[:limit]:
        try:
            res = eval_fn("detect_hallucination", output=rec["output"], context=rec["context"], model=model)
            meta = getattr(res, "metadata", None) or {}
            scores.append({
                "trace_id": rec.get("trace_id"),
                "score": float(getattr(res, "score", 0.0) or 0.0),
                "passed": bool(getattr(res, "passed", False)),
                "status": str(getattr(res, "status", "") or ""),
                "reason": str(getattr(res, "reason", "") or "")[:400],
                "eval_id": meta.get("eval_id") if isinstance(meta, dict) else None,
            })
        except Exception as exc:  # pragma: no cover - depends on optional package
            scores.append({"trace_id": rec.get("trace_id"), "error": str(exc)[:200]})
    numeric = [s["score"] for s in scores if "score" in s]
    return {
        "available": True,
        "engine": "turing",
        "model": model,
        "eval_name": "detect_hallucination",
        "count": len(scores),
        "mean_score": round(sum(numeric) / len(numeric), 4) if numeric else 0.0,
        "passed": sum(1 for s in scores if s.get("passed")),
        "scores": scores,
    }
