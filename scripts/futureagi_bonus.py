#!/usr/bin/env python3
"""Future AGI bonus helper (optional).

Runs a small scan through Future AGI TraceAI (if FI_API_KEY / FI_SECRET_KEY are set
and fi-instrumentation-otel is installed), then scores explanation faithfulness
with the Agent Learning Kit (if agent-learning-kit is installed).

    export FI_API_KEY=... FI_SECRET_KEY=...
    pip install fi-instrumentation-otel
    python scripts/futureagi_bonus.py --input data/benchmark/traces.jsonl --limit 12

Without credentials it still runs offline and writes the report with traced=false.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from agent_shield_forensics import futureagi_bridge as fb  # noqa: E402
from agent_shield_forensics.normalize import load_runs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Trace a scan to Future AGI and/or score explanation faithfulness.")
    ap.add_argument("--input", default=os.path.join(ROOT, "data", "benchmark", "traces.jsonl"))
    ap.add_argument("--limit", type=int, default=12, help="number of runs to include (keep the eval set small)")
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "futureagi_bonus_report.json"))
    ap.add_argument("--project-name", default="agentshield-forensics")
    ap.add_argument("--skip-evals", action="store_true")
    ap.add_argument("--turing-eval", action="store_true",
                    help="also score each explanation with Future AGI's hosted detect_hallucination judge (Turing engine, uses credits)")
    args = ap.parse_args()

    status = fb.bridge_status()
    print("Future AGI bridge:", json.dumps(status))
    runs = load_runs(args.input)[:args.limit]
    out = fb.traced_scan(runs, project_name=args.project_name)
    if out["traced"]:
        fb.shutdown_provider(out.get("provider"))
    records = fb.build_faithfulness_records(runs, out["verdicts"])
    evals = {"available": False, "skipped": True} if args.skip_evals else fb.alk_faithfulness(records)
    turing = None
    if args.turing_eval and not args.skip_evals:
        turing = fb.turing_hallucination_eval(records)
    report = {
        "bridge": status,
        "project_name": args.project_name,
        "input": args.input,
        "runs_scanned": len(runs),
        "traced": out["traced"],
        "spans_emitted": out["spans_emitted"],
        "child_spans_emitted": out.get("child_spans_emitted", 0),
        "verdicts": [v.to_dict() for v in out["verdicts"]],
        "faithfulness_eval": evals,
    }
    if turing is not None:
        report["turing_hallucination_eval"] = turing
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print("runs=%d traced=%s spans_emitted=%d child_spans_emitted=%d failed=%d" % (
        len(runs), out["traced"], out["spans_emitted"], out.get("child_spans_emitted", 0),
        sum(1 for v in out["verdicts"] if v.failed)))
    print("faithfulness eval:", json.dumps({k: v for k, v in evals.items() if k != "scores"}))
    for s in evals.get("scores", []):
        print("  %s score=%s passed=%s %s" % (
            (s.get("trace_id") or "")[:12], s.get("score"), s.get("passed"), (s.get("reason") or s.get("error") or "")[:90]))
    if turing is not None:
        print("turing detect_hallucination eval:", json.dumps({k: v for k, v in turing.items() if k != "scores"}))
        for s in turing.get("scores", []):
            print("  %s score=%s passed=%s %s" % (
                (s.get("trace_id") or "")[:12], s.get("score"), s.get("passed"), (s.get("reason") or s.get("error") or "")[:90]))
    if not status["ready"]:
        print("\nTo earn the +10 bonus, set FI_API_KEY and FI_SECRET_KEY (free account at app.futureagi.com) and")
        print("pip install fi-instrumentation-otel, then rerun this script while the demo is recorded.")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
