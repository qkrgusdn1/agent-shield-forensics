#!/usr/bin/env python3
"""Score a scan report JSON (traces[].failed/failure_type/failure_step) against labels."""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List


def main() -> int:
    if len(sys.argv) < 4:
        print("usage: report_vs_labels.py REPORT.json LABELS.jsonl OUT.json", file=sys.stderr)
        return 2
    report_path, labels_path, out_path = sys.argv[1:4]
    report = json.load(open(report_path, encoding="utf-8"))
    labels = {str(l["trace_id"]): l for l in (json.loads(x) for x in open(labels_path, encoding="utf-8") if x.strip())}
    tp = fp = fn = tn = step_ok = type_ok = 0
    for t in report.get("traces", []):
        g = labels.get(str(t["trace_id"]), {})
        gold_fail = bool(g.get("failed"))
        pred_fail = bool(t.get("failed"))
        if pred_fail and gold_fail:
            tp += 1
            if t.get("failure_type") == g.get("failure_type"):
                type_ok += 1
            if t.get("failure_step") == g.get("failure_step"):
                step_ok += 1
        elif pred_fail and not gold_fail:
            fp += 1
        elif not pred_fail and gold_fail:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    metrics: Dict[str, Any] = {
        "runs": len(report.get("traces", [])),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "false_positive_rate": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
        "step_localization_accuracy_pct": round(100.0 * step_ok / tp, 2) if tp else 0.0,
        "type_accuracy_pct": round(100.0 * type_ok / tp, 2) if tp else 0.0,
        "summary_matches_labels": {},
    }
    s = report.get("summary", {})
    metrics["summary_matches_labels"] = {
        "report_failed": s.get("failed"),
        "labels_failed": sum(1 for l in labels.values() if l["failed"]),
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
