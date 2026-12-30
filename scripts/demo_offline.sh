#!/usr/bin/env bash
# Offline demo (no server, no keys): scan the 8-run example set and explain two traces.
# Usage: bash scripts/demo_offline.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"

echo "=== 1. Rules in the catalog ==="
$PY -m agent_shield_forensics rules

echo
echo "=== 2. Scan the example runs (offline) ==="
$PY -m agent_shield_forensics scan examples/demo_runs.jsonl --out out/demo_report.json

echo
echo "=== 3. Explain the hallucinated refund (step 3: issue_refund ERROR, answer claims success) ==="
BAD_ID="$($PY - <<'PY'
import json
labels = [json.loads(l) for l in open("examples/demo_labels.jsonl", encoding="utf-8")]
print(next(l["trace_id"] for l in labels if l.get("scenario_id") == "sc-halluc-success-00" and l.get("note", "").startswith("final answer claims refund")))
PY
)"
$PY -m agent_shield_forensics explain "$BAD_ID" --input examples/demo_runs.jsonl

echo
echo "=== 4. Scan the same runs on TrajectDB (ingest -> ATQL -> verdicts from TrajectDB) ==="
if { [ -f "$ROOT/.tools/bin/trajectdb" ] || command -v trajectdb >/dev/null 2>&1 || curl -fsS -m 2 http://127.0.0.1:4318/health >/dev/null 2>&1; } && $PY -c "import trajectdb" >/dev/null 2>&1; then
  if ! curl -fsS -m 2 http://127.0.0.1:4318/health >/dev/null 2>&1; then
    bash scripts/start_trajectdb.sh --data "$ROOT/.tdb_data_demo" --port 4318
  fi
  $PY -m agent_shield_forensics scan examples/demo_runs.jsonl --trajectdb-url http://127.0.0.1:4318 --ingest --project-id agentshield-demo --out out/demo_report_tdb.json
  if [ -f "$ROOT/.tdb_data_demo/trajectdb.pid" ]; then bash scripts/start_trajectdb.sh --stop --data "$ROOT/.tdb_data_demo" || true; fi
else
  echo "(TrajectDB SDK/binary not installed here. Run: pip install 'trajectdb>=1.13' && bash scripts/start_trajectdb.sh; then rerun this script for the TrajectDB section.)"
fi
