"""Data model shared by the normalizer, detector, TrajectDB store and report."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class Step:
    """One recorded step of an agent run, normalized from any supported input shape."""

    pos: int = 0                       # 0-based chronological position inside the run
    step_index: int = 0                # step number as recorded (fallback: pos)
    span_id: str = ""
    parent_span_id: str = ""
    kind: str = "STEP"                 # AGENT | LLM | TOOL | RETRIEVER | GUARDRAIL | HUMAN | ...
    name: str = ""
    status: str = "OK"                 # OK | ERROR | BLOCKED | ...
    status_message: str = ""
    tool: Optional[str] = None
    args: Any = None
    result: Any = None
    input_text: str = ""
    output_text: str = ""
    start_ns: Optional[int] = None
    duration_ms: Optional[float] = None
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Run:
    """One recorded agent run (a trace)."""

    trace_id: str
    steps: List[Step] = field(default_factory=list)
    task: str = ""
    system_prompt: str = ""
    final_answer: Optional[str] = None
    status: str = "unknown"            # completed | error | truncated | unknown
    agent_name: str = ""
    scenario_id: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Finding:
    """A deterministic rule hit attached to a specific step."""

    rule_id: str
    failure_type: str                  # TOOL_FAILURE | HALLUCINATION | POLICY_VIOLATION | PROMPT_INJECTION | LOOP | TRUNCATED
    priority: int                      # root-cause priority (higher wins)
    weight: int                        # 0..100, >= BLOCK_AT means "failed"
    title: str
    explanation: str
    step_pos: Optional[int] = None     # index into Run.steps
    step_index: Optional[int] = None   # step number as recorded
    span_id: Optional[str] = None
    evidence_span_ids: List[str] = field(default_factory=list)
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TraceVerdict:
    """The detector's verdict for one run."""

    trace_id: str
    failed: bool
    failure_type: Optional[str] = None
    failure_step: Optional[int] = None      # step_index as recorded
    failure_span_id: Optional[str] = None
    confidence: int = 0
    root_cause: str = ""
    explanation: str = ""
    findings: List[Finding] = field(default_factory=list)
    step_count: int = 0
    scenario_id: str = ""
    trajectdb: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "failed": self.failed,
            "failure_type": self.failure_type,
            "failure_step": self.failure_step,
            "failure_span_id": self.failure_span_id,
            "confidence": self.confidence,
            "root_cause": self.root_cause,
            "explanation": self.explanation,
            "step_count": self.step_count,
            "scenario_id": self.scenario_id,
            "findings": [f.to_dict() for f in self.findings],
            "trajectdb": self.trajectdb,
        }
