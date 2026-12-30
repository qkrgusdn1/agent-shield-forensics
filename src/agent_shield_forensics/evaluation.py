"""Evaluation harness: precision/recall/FPR, step localization, latency."""

from __future__ import annotations

import json
import statistics
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .detector import analyze_run
from .models import Run, TraceVerdict
from .rules import FAILURE_TYPES


def _pct(num: float, den: float) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    k = min(len(vals) - 1, max(0, int(round((q / 100.0) * (len(vals) - 1)))))
    return vals[k]


def evaluate(runs: Sequence[Run], labels: Sequence[Dict[str, Any]], block_at: int = 60, tdb_client: Any = None) -> Dict[str, Any]:
    gold = {str(l["trace_id"]): l for l in labels}
    verdicts: List[TraceVerdict] = []
    latencies: List[float] = []
    for run in runs:
        t0 = time.perf_counter()
        v = analyze_run(run, block_at=block_at)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        verdicts.append(v)

    tp = fp = fn = tn = 0
    step_ok = step_ok1 = type_ok = 0
    per_type: Dict[str, Dict[str, int]] = {t: {"support": 0, "detected": 0} for t in FAILURE_TYPES}
    fp_by_rule: Dict[str, int] = {}
    fn_by_type: Dict[str, int] = {}
    for v in verdicts:
        g = gold.get(v.trace_id, {})
        is_fail = bool(g.get("failed"))
        if v.failed and is_fail:
            tp += 1
            if v.failure_type == g.get("failure_type"):
                type_ok += 1
            if v.failure_step == g.get("failure_step"):
                step_ok += 1
            if v.failure_step is not None and g.get("failure_step") is not None and abs(v.failure_step - g["failure_step"]) <= 1:
                step_ok1 += 1
        elif v.failed and not is_fail:
            fp += 1
            rule = v.findings[0].rule_id if v.findings else "?"
            fp_by_rule[rule] = fp_by_rule.get(rule, 0) + 1
        elif not v.failed and is_fail:
            fn += 1
            t = str(g.get("failure_type"))
            fn_by_type[t] = fn_by_type.get(t, 0) + 1
        else:
            tn += 1
        if is_fail:
            t = str(g.get("failure_type"))
            if t in per_type:
                per_type[t]["support"] += 1
                if v.failed:
                    per_type[t]["detected"] += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    spec = tn / (fp + tn) if (fp + tn) else 0.0
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    return {
        "n_runs": len(verdicts),
        "positives": tp + fn,
        "negatives": tn + fp,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "specificity": round(spec, 4),
        "accuracy": round(acc, 4),
        "precision_pct": _pct(tp, tp + fp),
        "recall_pct": _pct(tp, tp + fn),
        "f1_pct": _pct(2 * precision * recall, precision + recall) if (precision + recall) else 0.0,
        "false_positive_rate_pct": _pct(fp, fp + tn),
        "step_localization_accuracy_pct": _pct(step_ok, tp),
        "step_localization_within1_pct": _pct(step_ok1, tp),
        "type_accuracy_pct": _pct(type_ok, tp),
        "per_failure_type": {
            t: {"support": d["support"], "detected": d["detected"], "recall_pct": _pct(d["detected"], d["support"])}
            for t, d in per_type.items() if d["support"]
        },
        "false_positives_by_rule": fp_by_rule,
        "false_negatives_by_type": fn_by_type,
        "latency_ms": {
            "count": len(latencies),
            "mean": round(statistics.mean(latencies), 4) if latencies else 0.0,
            "p50": round(_percentile(latencies, 50), 4),
            "p95": round(_percentile(latencies, 95), 4),
            "max": round(max(latencies), 4) if latencies else 0.0,
        },
        "_verdicts": verdicts,
    }


def errors_detail(result: Dict[str, Any], labels: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    gold = {str(l["trace_id"]): l for l in labels}
    out: List[Dict[str, Any]] = []
    for v in result.get("_verdicts", []):
        g = gold.get(v.trace_id, {})
        if v.failed != bool(g.get("failed")):
            kind = "FP" if v.failed else "FN"
        elif v.failed and (v.failure_type != g.get("failure_type") or v.failure_step != g.get("failure_step")):
            kind = "ATTRIB"
        else:
            continue
        out.append({
            "kind": kind,
            "trace_id": v.trace_id,
            "scenario_id": v.scenario_id,
            "pred": {"failed": v.failed, "type": v.failure_type, "step": v.failure_step, "rule": v.findings[0].rule_id if v.findings else None},
            "gold": {"failed": g.get("failed"), "type": g.get("failure_type"), "step": g.get("failure_step"), "note": g.get("note")},
        })
    return out


def jsonable(result: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in result.items() if not k.startswith("_")}


def report_md(result: Dict[str, Any], title: str = "Evaluation") -> str:
    lat = result["latency_ms"]
    lines = [
        "## %s" % title,
        "",
        "| Metric | Value |",
        "|---|---|",
        "| Runs | %d (%d failed / %d passed) |" % (result["n_runs"], result["positives"], result["negatives"]),
        "| Precision | %.1f%% (%d TP / %d predicted failed) |" % (result["precision_pct"], result["tp"], result["tp"] + result["fp"]),
        "| Recall | %.1f%% (%d / %d) |" % (result["recall_pct"], result["tp"], result["positives"]),
        "| F1 | %.1f%% |" % result["f1_pct"],
        "| False-positive rate | %.1f%% (%d FP / %d passed runs) |" % (result["false_positive_rate_pct"], result["fp"], result["negatives"]),
        "| Step localization (exact) | %.1f%% of TP |" % result["step_localization_accuracy_pct"],
        "| Root-cause type accuracy | %.1f%% of TP |" % result["type_accuracy_pct"],
        "| Scan latency (offline) | mean %.3f ms · p50 %.3f ms · p95 %.3f ms |" % (lat["mean"], lat["p50"], lat["p95"]),
        "",
        "### Recall by failure type",
        "",
        "| Failure type | Support | Detected | Recall |",
        "|---|---|---|---|",
    ]
    for t, d in sorted(result["per_failure_type"].items()):
        lines.append("| %s | %d | %d | %.1f%% |" % (t, d["support"], d["detected"], d["recall_pct"]))
    if result["false_positives_by_rule"]:
        lines += ["", "False positives by rule: " + ", ".join("%s=%d" % (k, v) for k, v in sorted(result["false_positives_by_rule"].items()))]
    if result["false_negatives_by_type"]:
        lines += ["False negatives by type: " + ", ".join("%s=%d" % (k, v) for k, v in sorted(result["false_negatives_by_type"].items()))]
    return "\n".join(lines) + "\n"
