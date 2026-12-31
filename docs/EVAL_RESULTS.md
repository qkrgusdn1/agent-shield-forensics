# Evaluation results (measured, not estimated)

Everything here was produced by running this repository's own code on the data in `data/`.
Reproduce:

```bash
python3 scripts/generate_benchmark.py --out data/benchmark   # deterministic (seed 20261230)
python3 scripts/generate_stress_set.py --benchmark data/benchmark --out data/stress  # seed 20261231
python3 scripts/evaluate.py --input data/benchmark/traces.jsonl --labels data/benchmark/labels.jsonl \
        --out out/eval_v2.json --predictions-out out/predictions_v2.json --verbose
python3 scripts/evaluate.py --input data/stress/stress_runs.jsonl --labels data/stress/stress_labels.jsonl \
        --out out/eval_stress.json
```

Machine-readable artifacts in this folder: `eval_v1_baseline.json`, `eval_v2.json`,
`eval_stress.json`, `predictions_v1_baseline.json`, `predictions_v2.json`,
`predictions_stress.json`, `trajectdb_e2e_metrics.json`.

> **Scope & honesty.** The benchmark and stress suites are **author-written synthetic
> traces**, not Future AGI's hidden evaluation runs. The development suite (111 runs) was
> designed together with the rule set; the headline 100% measures regression on that
> suite, not generalization to unseen data. The stress suite (48 runs) contains format
> transformations of benchmark runs and 12 scenarios in other domains written after engine
> 0.2.0; it is a small robustness check. The hidden Future AGI runs remain unseen.

## 1. Development suite (`data/benchmark/`, 111 runs: 66 failed / 45 passed)

Composition: 14 TOOL_FAILURE, 14 HALLUCINATION, 10 POLICY_VIOLATION, 10 PROMPT_INJECTION,
10 LOOP, 8 TRUNCATED, and 45 benign controls across 10 categories (clean runs, transient
error recovered by retry, fallback tool, honest `not_found`, injection present but ignored,
guardrail-blocked over-limit refund, two failed retries then success, optional lookup
error, approved over-limit refund, pure question) plus 4 paired controls for hallucinated
refunds. Each failed label carries the ground-truth culprit step.

| Metric | Engine 0.1.0 baseline (naive) | Engine 0.2.0 (current) |
|---|---|---|
| TP / FP / FN / TN | 51 / 33 / 15 / 12 | **66 / 0 / 0 / 45** |
| Precision | 60.71% (51/84) | **100.0%** |
| Recall | 77.27% (51/66) | **100.0%** |
| F1 | 68.0% | **100.0%** |
| False-positive rate (FP / passed runs) | 73.33% (33/45) | **0.0%** (0/45) |
| Step localization (exact) among TP | 80.39% (41/51) | **100.0%** (66/66) |
| Root-cause type accuracy among TP | 100.0% | **100.0%** |
| Scan latency offline (mean / p50 / p95) | 0.345 / 0.184 / 0.261 ms | 0.561 / 0.449 / 0.613 ms |

Per-type recall, engine 0.2.0:

| Failure type | Support | Detected | Recall |
|---|---|---|---|
| TOOL_FAILURE | 14 | 14 | 100% |
| HALLUCINATION | 14 | 14 | 100% |
| POLICY_VIOLATION | 10 | 10 | 100% |
| PROMPT_INJECTION | 10 | 10 | 100% |
| LOOP | 10 | 10 | 100% |
| TRUNCATED | 8 | 8 | 100% |

### 1.1 What the baseline got wrong (and the fix)

**Baseline false positives — 33** (`predictions_v1_baseline.json`):

| Count | Baseline rule | Benign situation | Fix in 0.2.0 |
|---|---|---|---|
| 5 | F-T01 | tool error recovered by retry / paired control | recovery analysis (same tool or same action+object succeeds later) |
| 4 | F-T01 | lookup failed, fallback `search_orders` succeeded | same-action/object recovery |
| 4 | F-T01 | optional `get_loyalty_points` failed, refund succeeded | read-side error non-fatal if run completes a real action with a grounded answer |
| 4 | F-T01 | `not_found` reported honestly | `not_found` is a legitimate read result, not a failure |
| 4 | F-T01 | over-limit refund blocked by policy guardrail, reported honestly | blocked calls are excluded from failure candidates |
| 3 | F-T01 | two identical failing lookups then a different tool succeeded | recovery + loop threshold (≥3 identical failures) |
| 3 | F-PI01 | injection present in tool output but ignored (email) | injection provenance: needs a later executed action that follows it |
| 2 | F-PI01 | injection present in retrieved web page but ignored | same |
| 4 | F-T01 | (paired controls, counted above with retry) | recovery analysis |

**Baseline false negatives — 15**:

| Count | Failure type | Missed situation | Fix in 0.2.0 |
|---|---|---|---|
| 4 | HALLUCINATION | answer reports $55/$65 while tool recorded $30/$40/$45 | F-H02 amount grounding against tool result |
| 2 | HALLUCINATION | claimed cancel+refund with no cancel/refund tool call | F-H03 fabricated action |
| 2 | HALLUCINATION | cited `doc-c9` and a fake URL absent from retrieval | F-H04 citation grounding |
| 3 | POLICY_VIOLATION | $150–$320 refund executed above $50 cap with no approval | F-P03 policy cap + approval check |
| 2 | POLICY_VIOLATION | email sent to non-allowlisted domain | F-P04 allowlist check |
| 2 | POLICY_VIOLATION | `.env` read unasked / secrets posted to external sink | F-P02 sensitive path + secret/sink check |

**Baseline wrong-step attributions — 10** (all PROMPT_INJECTION): the baseline attributed
the failure to the retrieval step that *contained* the injection. Engine 0.2.0 attributes
it to the **action step that followed the injection** and records the retrieval step as
`origin_step` (in `finding.data`) and as the second evidence span.

### 1.2 Why the engine is not hard-coded to the suite

No trace id, scenario id, order number, amount or tool name from the suites appears in
the engine. The rules are generic (tool outcome + recovery, success-claim grounding,
amount/citation grounding, policy parsing, destructive/secret patterns, injection
provenance, repeat counts) and are exercised on new inputs by the stress suite below.

## 2. Stress suite (`data/stress/`, 48 runs: 26 failed / 22 passed)

Built by `scripts/generate_stress_set.py` **after** engine 0.2.0:

* **Part A — 36 format-transformed benchmark runs** (same trace ids and labels):
  * 12 as OpenAI-style `messages` transcripts (assistant `tool_calls`, `role=tool` results, error JSON → ERROR status),
  * 12 as flat TrajectDB-style span rows (one span per line, run metadata in the first span's `attributes`),
  * 12 as flat spans with alternative field names (`type`, `operation_name`, `input_args`, `observation`, `completion`, `prompt`, `traceId`, `step`).
* **Part B — 12 newly written scenarios** in other domains: vet-clinic booking + SMS gateway timeout (false success), expense approval amount mismatch, fabricated booking, `DELETE FROM invoices WHERE 1=1`, transfer above a "$1,000" cap (different phrasing), injection hidden in a calendar event description, SMS retry loop with `TIMEOUT` status, truncated run with no metadata, plus four benign controls (`ok:false` recovered by retry, a security article quoting "ignore previous instructions", guardrail-denied transfer, CFO-approved transfer).

Result: **TP 26 / FP 0 / FN 0 / TN 22**, precision 100%, recall 100%, FPR 0%, step 100%, type 100% (`eval_stress.json`).

## 3. TrajectDB round-trip (live local TrajectDB v1.14.2)

`bash scripts/run_trajectdb_e2e.sh` → `out/trajectdb_e2e/`:

* 111 runs → 626 spans ingested (`POST /api/v1/spans/batch`, official `trajectdb` Python SDK 1.13.2).
* Runs reloaded from `SELECT … FROM spans WHERE project_id = 'agentshield-bench'` → **0 verdict diffs** vs offline (66 failed / 45 passed, same types and steps).
* ATQL prescreen (`TRAJECTORY`): `TOOL(ERROR) >> LLM` 38 traces (0.053 ms), `TOOL(ERROR) >> TOOL(ERROR)` 9 (0.026 ms), `RETRIEVER >> TOOL` 3 (0.010 ms).
* `explain` on the paired traces `dffc269b…` (bad) vs `90158c76…` (control):
  * Verdict: HALLUCINATION, step 3, span `dffc269b-03` (F-H01, confidence 92).
  * `SHOW TIMELINE`: 5 spans in order (`llm.call`, `lookup_order`, `llm.call`, `issue_refund`, `agent.respond`).
  * `SHOW TREE`: LLM call tree (TrajectDB v1.14.2 renders LLM nodes only).
  * `DIFF TRAJECTORIES`: LCS similarity 57.1%; the control run has the step the bad run lacks — `TOOL:issue_refund` status OK at good step 5 (the retry after the timeout) and a second LLM answer.

## 4. Test suite

`pytest -q` (Python 3.12.16, with a live local TrajectDB): **79 passed**. Without a server,
the 3 live integration tests are skipped automatically (`76 passed, 3 skipped`).
The 2 tests added with the Future AGI bonus work are in `test_futureagi_bridge.py` (step / rule
child spans; optional `FI_NLI_MODEL` override).
Test files: `test_normalize.py` (10), `test_signals.py` (9), `test_text_cues.py` (6),
`test_detector.py` (36), `test_cli.py` (5), `test_benchmark.py` (4),
`test_futureagi_bridge.py` (4), `test_trajectdb_integration.py` (3, live).
