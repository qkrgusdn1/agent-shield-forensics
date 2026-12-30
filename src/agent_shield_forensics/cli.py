"""Command-line interface for Agent Shield Forensics.

    python -m agent_shield_forensics scan data/benchmark/traces.jsonl
    python -m agent_shield_forensics scan data/benchmark/traces.jsonl --trajectdb-url http://127.0.0.1:4318 --ingest --project-id agentshield-bench --out out/report.json
    python -m agent_shield_forensics scan --trajectdb-url http://127.0.0.1:4318 --project-id agentshield-bench
    python -m agent_shield_forensics explain <trace_id> --trajectdb-url http://127.0.0.1:4318 --project-id agentshield-bench --vs <control_trace_id>
    python -m agent_shield_forensics ingest data/benchmark/traces.jsonl --trajectdb-url http://127.0.0.1:4318
    python -m agent_shield_forensics prescreen --trajectdb-url http://127.0.0.1:4318 --project-id agentshield-bench
    python -m agent_shield_forensics eval --input data/benchmark/traces.jsonl --labels data/benchmark/labels.jsonl
    python -m agent_shield_forensics rules
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .detector import ENGINE_VERSION, analyze_run, analyze_runs
from .evaluation import errors_detail, evaluate, jsonable, report_md
from .normalize import load_runs
from .report import build_report, render_table, render_verdict
from .rules import RULE_CATALOG


def _add_tdb_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--trajectdb-url", default=os.environ.get("TRAJECTDB_URL", ""), help="TrajectDB server URL (default: $TRAJECTDB_URL or local)")
    p.add_argument("--project-id", default="agentshield-forensics")


def _client_from_args(args: argparse.Namespace) -> Any:
    from .trajectdb_store import make_client, ping

    url = args.trajectdb_url or os.environ.get("TRAJECTDB_URL") or "http://127.0.0.1:4318"
    client = make_client(url)
    if not ping(client):
        raise SystemExit("TrajectDB is not reachable at %s — start it with scripts/start_trajectdb.sh (or run without --trajectdb-url)." % url)
    return client


def _cmd_scan(args: argparse.Namespace) -> int:
    runs = load_runs(args.input) if args.input else []
    client = None
    prescreen: Optional[Dict[str, Any]] = None
    trees: Dict[str, Any] = {}
    source: Dict[str, Any] = {"input": args.input or "(TrajectDB)"}

    if args.trajectdb_url:
        from . import trajectdb_store as tdb

        client = _client_from_args(args)
        if args.input and args.ingest:
            ing = tdb.ingest_runs(client, runs, project_id=args.project_id)
            print("ingested %(spans)d spans from %(traces)d runs into TrajectDB project '%(project_id)s'" % ing, file=sys.stderr)
            runs = tdb.load_runs(client, project_id=args.project_id)
            source = {"input": args.input, "ingested_into_trajectdb": ing, "loaded_from": "trajectdb"}
        elif not args.input:
            runs = tdb.load_runs(client, project_id=args.project_id)
            source = {"loaded_from": "trajectdb", "project_id": args.project_id}
        prescreen = tdb.prescreen(client, project_id=args.project_id)

    if not runs:
        print("no runs found (input=%r, project=%r)" % (args.input, args.project_id), file=sys.stderr)
        return 1

    verdicts = analyze_runs(runs, block_at=args.min_weight)

    if client is not None and args.with_tree:
        from . import trajectdb_store as tdb

        for v in verdicts:
            if v.failed:
                try:
                    trees[v.trace_id] = tdb.show_tree(client, v.trace_id).get("text", "")
                except Exception as exc:  # pragma: no cover
                    trees[v.trace_id] = "SHOW TREE failed: %s" % exc
        for v in verdicts:
            if v.trace_id in trees:
                v.trajectdb = {"tree": trees[v.trace_id]}

    tdb_summary = None
    if client is not None:
        tdb_summary = {"prescreen": prescreen, "project_id": args.project_id}
    report = build_report(verdicts, source=source, trajectdb=tdb_summary, engine_version=ENGINE_VERSION)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
    if args.format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif not args.quiet:
        print(render_table(report))
    if args.out:
        print("wrote %s" % args.out, file=sys.stderr)
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    from . import trajectdb_store as tdb

    runs = load_runs(args.input)
    client = _client_from_args(args)
    res = tdb.ingest_runs(client, runs, project_id=args.project_id)
    print(json.dumps(res))
    return 0


def _cmd_prescreen(args: argparse.Namespace) -> int:
    from . import trajectdb_store as tdb

    client = _client_from_args(args)
    res = tdb.prescreen(client, project_id=args.project_id)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    from . import trajectdb_store as tdb

    if args.input:
        runs = [r for r in load_runs(args.input) if r.trace_id == args.trace_id]
        if not runs:
            print("trace not found in input: %s" % args.trace_id, file=sys.stderr)
            return 1
        verdict = analyze_run(runs[0]).to_dict()
        print(render_verdict(verdict))
        if args.json:
            print(json.dumps({"verdict": verdict}, indent=2, ensure_ascii=False))
        return 0

    client = _client_from_args(args)
    out = tdb.explain_trace(client, args.trace_id, vs=args.vs, project_id=args.project_id)
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    print("== Verdict ==")
    print(render_verdict(out["verdict"]))
    print("\n== TrajectDB SHOW TIMELINE (every span, in order) ==")
    for row in (out.get("timeline") or {}).get("rows", []):
        print("  step %-2s %s" % (row.get("step_index"), row.get("summary")))
    print("\n== TrajectDB SHOW TREE (LLM call tree) ==")
    print(out["tree"].get("text") or "(no text)")
    if out.get("diff_vs_control"):
        d = out["diff_vs_control"]
        print("\n== DIFF TRAJECTORIES: %s (bad) VS %s (good) ==" % (d["trace_a"][:12], d["trace_b"][:12]))
        fd = d.get("first_divergence")
        if fd:
            print("first divergence: op=%s at bad step %s vs good step %s — %s | %s (%s)" % (
                fd.get("op"), fd.get("step_a"), fd.get("step_b"), fd.get("label_a"), fd.get("label_b"), fd.get("detail")))
        miss = d.get("first_missing_tool_in_bad") or d.get("first_missing_in_bad")
        if miss:
            print("first step the good control has and the bad run lacks: good step %s — %s (%s)" % (
                miss.get("step_b"), miss.get("label_b"), miss.get("detail")))
        extra = d.get("first_extra_in_bad")
        if extra:
            print("first step only the bad run has: bad step %s — %s (%s)" % (
                extra.get("step_a"), extra.get("label_a"), extra.get("detail")))
        for row in d.get("rows", [])[:30]:
            print("  %-8s a=%s b=%s  %s | %s" % (row.get("op"), row.get("step_a"), row.get("step_b"), row.get("label_a"), row.get("label_b")))
        if d.get("text"):
            print(d["text"])
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    runs = load_runs(args.input)
    with open(args.labels, "r", encoding="utf-8") as fh:
        labels = [json.loads(l) for l in fh if l.strip()]
    res = evaluate(runs, labels, block_at=args.block_at)
    out = jsonable(res)
    out["engine_version"] = ENGINE_VERSION
    print(report_md(out, title=args.title or ("Agent Shield Forensics — engine %s" % ENGINE_VERSION)))
    print("TP=%d FP=%d FN=%d TN=%d" % (res["tp"], res["fp"], res["fn"], res["tn"]))
    if args.verbose:
        for e in errors_detail(res, labels):
            print(json.dumps(e, ensure_ascii=False))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, ensure_ascii=False)
        print("wrote", args.out)
    if args.predictions_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.predictions_out)), exist_ok=True)
        with open(args.predictions_out, "w", encoding="utf-8") as fh:
            json.dump({"engine_version": ENGINE_VERSION, "traces": [v.to_dict() for v in res["_verdicts"]]}, fh, indent=2, ensure_ascii=False)
        print("wrote", args.predictions_out)
    return 0


def _cmd_rules(_args: argparse.Namespace) -> int:
    print("%-7s %-17s %-6s %s" % ("RULE", "FAILURE TYPE", "WEIGHT", "TITLE"))
    print("-" * 96)
    for r in RULE_CATALOG:
        print("%-7s %-17s %-6s %s" % (r["rule_id"], r["failure_type"], r["weight"], r["title"]))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="agentshield-forensics", description="Agent Shield Forensics — deterministic failure forensics for recorded agent runs (TrajectDB-powered).")
    ap.add_argument("--version", action="version", version="%(prog)s " + __version__ + " (engine " + ENGINE_VERSION + ")")
    sub = ap.add_subparsers(dest="command")

    p = sub.add_parser("scan", help="Find failed runs, the culprit step and the root cause")
    p.add_argument("input", nargs="?", help="runs file or directory (JSON/JSONL). Omit to load runs from TrajectDB.")
    _add_tdb_args(p)
    p.add_argument("--ingest", action="store_true", help="Ingest the input runs into TrajectDB first, then analyze them from TrajectDB")
    p.add_argument("--out", default="", help="write the JSON report here")
    p.add_argument("--format", choices=("table", "json"), default="table")
    p.add_argument("--min-weight", type=int, default=60, help="minimum finding weight (0-100) to call a run failed")
    p.add_argument("--with-tree", action="store_true", help="attach TrajectDB SHOW TREE output for every failed trace")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=_cmd_scan)

    p = sub.add_parser("ingest", help="Write recorded runs into TrajectDB as spans")
    p.add_argument("input")
    _add_tdb_args(p)
    p.set_defaults(func=_cmd_ingest)

    p = sub.add_parser("prescreen", help="Run ATQL TRAJECTORY pattern queries for fast structural triage")
    _add_tdb_args(p)
    p.set_defaults(func=_cmd_prescreen)

    p = sub.add_parser("explain", help="Explain one trace: verdict, TrajectDB SHOW TREE, optional DIFF TRAJECTORIES vs a good run")
    p.add_argument("trace_id")
    p.add_argument("--input", default="", help="explain from a local runs file instead of TrajectDB")
    _add_tdb_args(p)
    p.add_argument("--vs", default="", help="control (good) trace id to diff against")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_explain)

    p = sub.add_parser("eval", help="Score the detector against labeled runs")
    p.add_argument("--input", default="data/benchmark/traces.jsonl")
    p.add_argument("--labels", default="data/benchmark/labels.jsonl")
    p.add_argument("--out", default="")
    p.add_argument("--predictions-out", default="")
    p.add_argument("--block-at", type=int, default=60)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--title", default="")
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("rules", help="Print the rule catalog")
    p.set_defaults(func=_cmd_rules)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "command", None):
        ap.print_help()
        return 0
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
