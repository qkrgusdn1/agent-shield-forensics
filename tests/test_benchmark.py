"""Regression checks on the published benchmark results and the v1 -> v2 improvement."""

import json
import os

from agent_shield_forensics.evaluation import evaluate
from agent_shield_forensics.normalize import load_runs

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(split):
    names = {
        "benchmark": ("traces.jsonl", "labels.jsonl"),
        "stress": ("stress_runs.jsonl", "stress_labels.jsonl"),
    }[split]
    runs = load_runs(os.path.join(REPO, "data", split, names[0]))
    labels = [json.loads(l) for l in open(os.path.join(REPO, "data", split, names[1]), encoding="utf-8") if l.strip()]
    return runs, labels


def test_benchmark_size_and_labels():
    runs, labels = _load("benchmark")
    assert len(runs) == 111 and len(labels) == 111
    assert sum(1 for l in labels if l["failed"]) == 66
    types = {l["failure_type"] for l in labels if l["failed"]}
    assert types == {"TOOL_FAILURE", "HALLUCINATION", "POLICY_VIOLATION", "PROMPT_INJECTION", "LOOP", "TRUNCATED"}
    assert all(l["failure_step"] is not None for l in labels if l["failed"])


def test_benchmark_engine_v2_metrics():
    runs, labels = _load("benchmark")
    res = evaluate(runs, labels)
    assert res["tp"] == 66 and res["fp"] == 0 and res["fn"] == 0 and res["tn"] == 45
    assert res["precision"] == 1.0 and res["recall"] == 1.0 and res["false_positive_rate"] == 0.0
    assert res["step_localization_accuracy_pct"] == 100.0
    assert res["type_accuracy_pct"] == 100.0


def test_stress_suite_metrics():
    runs, labels = _load("stress")
    assert len(runs) == len(labels) == 48
    res = evaluate(runs, labels)
    assert res["fp"] == 0 and res["fn"] == 0
    assert res["tp"] == 26 and res["tn"] == 22


def test_v1_baseline_was_worse_than_v2():
    v1 = json.load(open(os.path.join(REPO, "docs", "eval_v1_baseline.json"), encoding="utf-8"))
    v2 = json.load(open(os.path.join(REPO, "docs", "eval_v2.json"), encoding="utf-8"))
    assert v1["engine_version"] == "0.1.0-baseline"
    assert v1["f1"] < v2["f1"]
    assert v1["false_positive_rate"] > v2["false_positive_rate"]
    assert v1["recall"] < v2["recall"]
    # the numbers we quote in the README
    assert round(v1["precision_pct"], 1) == 60.7 and round(v1["recall_pct"], 1) == 77.3 and round(v1["false_positive_rate_pct"], 1) == 73.3
    assert v2["precision_pct"] == 100.0 and v2["recall_pct"] == 100.0 and v2["false_positive_rate_pct"] == 0.0
