#!/usr/bin/env bash
# End-to-end proof on a live local TrajectDB server:
#   1. start TrajectDB (if not already running)
#   2. ingest the 111 synthetic benchmark runs as 626 spans into TrajectDB
#   3. read the runs back from TrajectDB and run the detector on them
#   4. run ATQL TRAJECTORY prescreen queries
#   5. score the TrajectDB-derived verdicts against labels
#   6. explain one bad run next to its paired good control with SHOW TIMELINE /
#      SHOW TREE / DIFF TRAJECTORIES
#
# Usage: bash scripts/run_trajectdb_e2e.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"
URL="${TRAJECTDB_URL:-http://127.0.0.1:4318}"
PORT="$(printf '%s' "$URL" | sed -n 's#.*:\([0-9][0-9]*\).*#\1#p')"
PORT="${PORT:-4318}"
PROJECT="${PROJECT:-agentshield-bench}"
OUT="$ROOT/out/trajectdb_e2e"
DATA_DIR="${TRAJECTDB_DATA:-$ROOT/.tdb_data}"
mkdir -p "$OUT"

STARTED=0
if ! curl -fsS -m 2 "$URL/health" >/dev/null 2>&1; then
  bash scripts/start_trajectdb.sh --data "$DATA_DIR" --port "$PORT"
  STARTED=1
fi
cleanup() {
  if [ "$STARTED" = "1" ]; then bash scripts/start_trajectdb.sh --stop --data "$DATA_DIR"; fi
}
trap cleanup EXIT

echo "== [1/5] ingest benchmark into TrajectDB and scan from TrajectDB =="
$PY -m agent_shield_forensics scan data/benchmark/traces.jsonl \
  --trajectdb-url "$URL" --ingest --project-id "$PROJECT" \
  --out "$OUT/report_tdb.json" --quiet > "$OUT/scan_stdout.txt"

echo "== [2/5] ATQL TRAJECTORY prescreen =="
$PY -m agent_shield_forensics prescreen --trajectdb-url "$URL" --project-id "$PROJECT" > "$OUT/prescreen.json"

echo "== [3/5] score TrajectDB-derived verdicts against labels =="
$PY scripts/report_vs_labels.py "$OUT/report_tdb.json" data/benchmark/labels.jsonl "$OUT/trajectdb_metrics.json"

echo "== [4/5] explain a bad run against its paired good control (SHOW TIMELINE / SHOW TREE / DIFF TRAJECTORIES) =="
PAIR_IDS="$($PY - <<'PY'
import json
runs = [json.loads(l) for l in open("data/benchmark/traces.jsonl", encoding="utf-8")]
pair = [r for r in runs if r.get("scenario_id") == "sc-halluc-success-00"]
bad = next(r["trace_id"] for r in pair if r.get("role") == "bad")
good = next(r["trace_id"] for r in pair if r.get("role") == "control")
print(bad, good)
PY
)"
BAD="${PAIR_IDS%% *}"
GOOD="${PAIR_IDS##* }"
echo "bad=$BAD good=$GOOD"
$PY -m agent_shield_forensics explain "$BAD" --trajectdb-url "$URL" --project-id "$PROJECT" --vs "$GOOD" > "$OUT/explain_pair.txt"
head -40 "$OUT/explain_pair.txt"

echo "== [5/5] artifacts =="
ls -la "$OUT"
