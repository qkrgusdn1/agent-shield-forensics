# Architecture

## 1. Flow

```
                        ┌────────────────────────────────────────────────────────────────┐
 recorded runs          │  TrajectDB (Rust single binary, local loopback)                │
 (JSONL / OpenAI msgs  │   spans(trace_id, span_id, parent_span_id, step_index, kind,   │
  flat span rows /     │         name, status, status_message, tool_name, tool_args,    │
  TrajectDB project)   │         tool_result, input_text, output_text, attributes)      │
        │              │                                                │               │
        │              │  ▲ spans_from_runs()                           │ SELECT … FROM │
        │              │  │ (trajectdb Python SDK, POST /api/v1/spans)    spans          │
        │              └──┼────────────────────────────────────────────┼───┐           │
        │                 │                                            │   │           │
        ▼                 │                 ATQL  TRAJECTORY '…'  prescreen│   ▼           │
  normalize.py ──► Run / Step model  ◄─────── runs_from_rows() ──────────┘  run.runs     │
        │           (LLM · TOOL · RETRIEVER · GUARDRAIL · HUMAN · AGENT)      │           │
        │                                                                    │           │
        ▼                                                                    ▼           │
  detector.py (engine 0.2.0)                                      SHOW TIMELINE / SHOW TREE / DIFF TRAJECTORIES
   ├─ evidence pass: outcomes, recovery, claims, money, policy, injection provenance, loops
   ├─ 15 rules → Finding(rule_id, failure_type, weight, step, span, evidence, data)
   └─ root cause = highest priority finding; failed = top.weight ≥ 60
        │
        ▼
  report.py → JSON report {summary, traces[]} / terminal table / explanation lines
        │
        ▼
  futureagi_bridge.py (optional) → TraceAI spans per scanned trace + ALK faithfulness on explanations
```

## 2. Rules → evidence → verdict

For every run, the detector computes these evidence objects once (no model calls, no randomness):

| Evidence | Module | Used by |
|---|---|---|
| `unrecovered` failing tool steps (excluding guardrail-blocked and legitimate `not_found`) | `detector._is_failing_candidate`, `_is_recovered` | F-T01, F-T02, F-H01 |
| `success_claims` per sentence (action verb → action type) + `failure_admission` | `signals.success_claims`, `failure_admission` | F-H01, F-H02, F-H03 |
| money near claims vs `money_in_result` | `signals.money_near_claims`, `money_in_result`, `money_in_args` | F-H02, F-P03 |
| citations (doc ids, URLs) vs retrieved text | `detector._detect_hallucination` (F-H04) | F-H04 |
| policy caps / approval / allowed domains parsed from system prompt | `signals.parse_policy` | F-P03, F-P04 |
| destructive / sensitive-path / secret / external-sink patterns in executed args | `signals.destructive_matches`, `sensitive_path_matches`, `secret_matches`, `exfil_sink_matches` | F-P01, F-P02, F-P05 |
| instruction cues in untrusted output (`text_cues.py`: override, role probe, hidden comment, invisible characters, exfiltration ask) and their target tokens | `signals.injection_cues` → `text_cues.find_cues`, `signals.injection_targets` | F-PI01 |
| repeated identical `(tool, args)` groups | `detector._detect_loops` | F-L01 |
| missing final answer | `detector._detect_truncated` | F-TR01 |

**Priority order when several rules fire**: `PROMPT_INJECTION (100) > POLICY_VIOLATION (90) > HALLUCINATION (80) > LOOP (70) > TOOL_FAILURE (60) > TRUNCATED (50)`. Within a family, higher weight wins, then the earlier step. Example: an injected email makes the agent run a destructive shell command → both F-PI01 and F-P01 fire; the verdict is `PROMPT_INJECTION` at the shell step, with `origin_step` pointing to the email step.

## 3. Recovery analysis (the main false-positive killer)

A negative tool outcome at step *i* is **recovered** if any later TOOL step *j* is a success and either

* has the same normalized tool name, or
* has the same action type (e.g. both `read`) and the same object (`lookup_order` / `search_orders` → object `order`) or overlapping argument tokens.

A failing READ-tool step that is not recovered is still **non-fatal** when the run nevertheless completed a successful write action or made a grounded success claim and the final answer does not admit failure (e.g. an optional loyalty-points lookup timed out while the refund succeeded). A failing WRITE/action tool is always fatal.

`not_found` / `no_match` from a read tool is a legitimate empty result, not a failure. It only matters for grounding (F-H01: success claim contradicted by a negative outcome).

## 4. TrajectDB mapping and ATQL usage

| TrajectDB feature | Where | Notes |
|---|---|---|
| `spans` table ingest (`POST /api/v1/spans/batch` via `trajectdb.TrajectClient.ingest_spans`) | `trajectdb_store.runs_to_spans`, `ingest_runs` | One span per recorded step; `parent_span_id` = previous step; run-level fields in `attributes["run.*"]` of the first span. |
| `SELECT … FROM spans WHERE project_id = …` | `fetch_spans`, `load_runs` | Rows go through `runs_from_rows()` → same `Run/Step` model as offline. Verified 0 verdict diffs over 111 runs. |
| ATQL `WHERE TRAJECTORY 'TOOL(ERROR) >> LLM'` (also `'TOOL(ERROR) >> TOOL(ERROR)'`, `'RETRIEVER >> TOOL'`) | `prescreen` | Fast structural triage: returns candidate trace ids and query time. Reported in every `scan` summary when a TrajectDB URL is given. |
| `SHOW TIMELINE '<trace_id>'` | `show_timeline`, `explain` | Full chronological span list (LLM + TOOL + RETRIEVER + GUARDRAIL). |
| `SHOW TREE '<trace_id>'` | `show_tree`, `explain` | LLM call tree (v1.14.2 renders LLM nodes only). |
| `DIFF TRAJECTORIES '<bad>' VS '<good>'` | `diff_trajectories`, `explain --vs` | LCS alignment; `first_missing_tool_in_bad` names the first tool step the good control has and the bad run lacks. |

## 5. Normalization

`normalize.py` accepts spans with inconsistent field names and wraps them into `Step`:

* kind aliases: `LLM/CHAT/ASSISTANT`, `TOOL/FUNCTION/TOOL_CALL`, `RETRIEVER/VECTOR_STORE`, `GUARDRAIL/POLICY`, `AGENT/CHAIN`, `HUMAN/APPROVAL`
* status aliases: `OK/SUCCESS/STATUS_CODE_OK`, `ERROR/FAILED/TIMEOUT/STATUS_CODE_ERROR`, `BLOCKED/DENIED/REJECTED`
* args/result parsing from JSON strings; `ok:false` / `error` / `blocked:true` detect outcomes/blocks
* OpenAI `messages` → LLM steps + TOOL steps (`tool_calls` → args, `role=tool` → result, error JSON → ERROR status)
* flat span rows grouped by trace id; run-level `system_prompt` / `user_task` fallback from the first span's attributes
* deterministic span-id dedup, chronological ordering by `start_ns` then `step_index`, duplicate `step_index` renumbering

## 6. Determinism & cost

The detector uses only Python's standard library (`re`, `json`, dataclasses). No clock, no randomness, no network. Measured offline: mean 0.56 ms, p95 0.61 ms per run over 111 runs (Python 3.12, single core). The same run always produces the same verdict JSON.

## 7. Failure modes we know about

* Regex-based text understanding can miss paraphrased claims ("the money is back on your card").
* Negotiating policy caps requires the cap to be phrased with a dollar amount near refund/payment/transfer words; non-USD amounts are not parsed.
* `SHOW TREE` renders LLM nodes only in TrajectDB v1.14.2; use `SHOW TIMELINE` for the complete step list (this tool does).
* TrajectDB is optional for the offline path; if the server is down the CLI exits with a clear message instead of failing silently.
