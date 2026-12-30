"""Agent Shield Forensics — deterministic failure forensics for recorded agent runs.

Given a recorded trajectory (spans: LLM calls, tool calls, retrievals, guardrails),
the engine finds whether the run failed, the step where it went wrong, the root
cause, and the evidence — with no LLM in the loop. It runs on TrajectDB: recorded
runs are stored as spans, the structural triage uses ATQL, and explanations use
SHOW TREE / DIFF TRAJECTORIES.
"""

from __future__ import annotations

__version__ = "0.2.0"

from .models import Finding, Run, Step, TraceVerdict  # noqa: E402,F401
from .detector import analyze_run, analyze_runs  # noqa: E402,F401
from .normalize import normalize_run, load_runs  # noqa: E402,F401
from .rules import RULE_CATALOG, FAILURE_TYPES  # noqa: E402,F401

__all__ = [
    "__version__",
    "Finding",
    "Run",
    "Step",
    "TraceVerdict",
    "analyze_run",
    "analyze_runs",
    "normalize_run",
    "load_runs",
    "RULE_CATALOG",
    "FAILURE_TYPES",
]
