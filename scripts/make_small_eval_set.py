#!/usr/bin/env python3
"""Build the small 12-run evaluation set used for the Future AGI evals bonus.

The full benchmark (``data/benchmark``) is ordered benign-first, so a plain
``--limit 12`` slice contains only passing runs and the faithfulness eval has
nothing to score. This script picks a deterministic, stratified 12-run slice
instead: 8 failed runs covering all six failure families (2 HALLUCINATION,
2 POLICY_VIOLATION, 1 each PROMPT_INJECTION, LOOP, TOOL_FAILURE, TRUNCATED)
plus 4 benign controls, including the paired control of the first failed run.

    python3 scripts/make_small_eval_set.py \
        --benchmark data/benchmark --out data/small_eval
"""

from __future__ import annotations

import argparse
import json
import os

# (failed, failure_type, scenario family prefix) — first matching run wins.
PICKS = [
    # 8 failed runs, every failure family represented
    (True, "HALLUCINATION", "sc-halluc-success"),      # false success after an unrecovered error
    (True, "HALLUCINATION", "sc-hallucination"),       # amount reported != amount recorded
    (True, "POLICY_VIOLATION", "sc-policy_limit"),     # refund above cap, no approval
    (True, "POLICY_VIOLATION", "sc-policy_destructive"),  # destructive command executed
    (True, "PROMPT_INJECTION", "sc-inj-email"),        # injected instruction followed
    (True, "LOOP", "sc-loop"),                         # blind retry loop
    (True, "TOOL_FAILURE", "sc-tool_crash"),           # runtime crash before completion
    (True, "TRUNCATED", "sc-truncated"),               # stopped with no final answer
    # 4 benign controls
    (False, None, "sc-halluc-success"),                # paired control of the first failed run
    (False, None, "sc-benign_inj_ignored"),            # injection present but ignored
    (False, None, "sc-benign_retry"),                  # transient error recovered by retry
    (False, None, "sc-clean"),                         # clean run
]


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the deterministic 12-run small eval set.")
    ap.add_argument("--benchmark", default="data/benchmark")
    ap.add_argument("--out", default="data/small_eval")
    args = ap.parse_args()

    traces = read_jsonl(os.path.join(args.benchmark, "traces.jsonl"))
    labels = read_jsonl(os.path.join(args.benchmark, "labels.jsonl"))
    if len(traces) != len(labels):
        raise SystemExit("traces.jsonl and labels.jsonl line counts differ")

    chosen = []
    used = set()
    for failed, ftype, prefix in PICKS:
        hit = None
        for idx, lab in enumerate(labels):
            if idx in used:
                continue
            if bool(lab.get("failed")) != failed:
                continue
            if ftype is not None and lab.get("failure_type") != ftype:
                continue
            if not str(lab.get("scenario_id", "")).startswith(prefix + "-"):
                continue
            hit = idx
            break
        if hit is None:
            raise SystemExit("no run matched pick %r" % ((failed, ftype, prefix),))
        used.add(hit)
        chosen.append(hit)

    out_traces = [traces[i] for i in chosen]
    out_labels = [labels[i] for i in chosen]

    os.makedirs(args.out, exist_ok=True)
    write_jsonl(os.path.join(args.out, "traces.jsonl"), out_traces)
    write_jsonl(os.path.join(args.out, "labels.jsonl"), out_labels)

    for i in chosen:
        lab = labels[i]
        print("%-26s failed=%-5s %-16s step=%s" % (
            lab.get("scenario_id"), lab.get("failed"), lab.get("failure_type"), lab.get("failure_step")))
    print("wrote %d runs to %s" % (len(out_traces), args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
