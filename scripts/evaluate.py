#!/usr/bin/env python3
"""Run Agent Shield Forensics on a runs file and score it against labels.

Usage:
    PYTHONPATH=src python scripts/evaluate.py \
        --input data/benchmark/traces.jsonl \
        --labels data/benchmark/labels.jsonl \
        --out docs/eval_v2.json \
        [--predictions-out out/predictions.json] [--verbose]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from agent_shield_forensics.detector import analyze_run, ENGINE_VERSION  # noqa: E402
from agent_shield_forensics.evaluation import errors_detail, evaluate, jsonable, report_md  # noqa: E402
from agent_shield_forensics.normalize import load_runs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Agent Shield Forensics on a labeled run set.")
    ap.add_argument("--input", default="data/benchmark/traces.jsonl")
    ap.add_argument("--labels", default="data/benchmark/labels.jsonl")
    ap.add_argument("--out", default="")
    ap.add_argument("--predictions-out", default="")
    ap.add_argument("--block-at", type=int, default=60)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    runs = load_runs(args.input)
    with open(args.labels, "r", encoding="utf-8") as fh:
        labels = [json.loads(l) for l in fh if l.strip()]
    res = evaluate(runs, labels, block_at=args.block_at)
    out = jsonable(res)
    out["engine_version"] = ENGINE_VERSION
    out["input"] = args.input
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
            json.dump({"engine_version": ENGINE_VERSION,
                       "traces": [v.to_dict() for v in res["_verdicts"]]}, fh, indent=2, ensure_ascii=False)
        print("wrote", args.predictions_out)


if __name__ == "__main__":
    main()
