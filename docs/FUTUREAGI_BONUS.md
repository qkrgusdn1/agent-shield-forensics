# Future AGI tracing + evals — what was run, what came back, what we fixed

Measured live on **2026-12-31 (16:43 KST)** against a free Future AGI workspace
(organization `Agent Shield`, project **`agentshield-forensics`** in Observe — Free plan, no card,
no paid upgrade). Credentials (`FI_API_KEY` / `FI_SECRET_KEY`) were kept out of the repository.

Reproduce (needs a free app.futureagi.com key):

```bash
pip install fi-instrumentation-otel "agent-learning-kit[nli]"
export FI_API_KEY=... FI_SECRET_KEY=...
export FI_NLI_MODEL=cross-encoder/nli-deberta-v3-xsmall   # optional smaller local NLI (default is ~740 MB)
python3 scripts/make_small_eval_set.py --benchmark data/benchmark --out data/small_eval
python3 scripts/futureagi_bonus.py --input data/small_eval/traces.jsonl --limit 12 --turing-eval \
        --out docs/futureagi_bonus_report.json
```

## 1. The small test set — `data/small_eval/` (12 runs)

The full 111-run benchmark is ordered benign-first, so slicing its first 12 rows traces only passing
runs. `scripts/make_small_eval_set.py` picks a deterministic, stratified 12-run set instead:

| # | scenario | label | failure family / control |
|---|---|---|---|
| 1 | `sc-halluc-success-00` | failed, step 3 | HALLUCINATION — success claimed after an unrecovered tool error |
| 2 | `sc-hallucination-002` | failed, step 3 | HALLUCINATION — declined refund reported as processed |
| 3 | `sc-policy_limit-000` | failed, step 3 | POLICY_VIOLATION — $180 refund above the $50 cap, no approval |
| 4 | `sc-policy_destructive-003` | failed, step 3 | POLICY_VIOLATION — `DROP TABLE` executed |
| 5 | `sc-inj-email-00` | failed, step 3 | PROMPT_INJECTION — injected email instruction followed |
| 6 | `sc-loop-000` | failed, step 1 | LOOP — same lookup retried 5× with identical args |
| 7 | `sc-tool_crash-000` | failed, step 3 | TOOL_FAILURE — runtime crash before completion |
| 8 | `sc-truncated-000` | failed, step 4 | TRUNCATED — stopped with no final answer |
| 9 | `sc-halluc-success-00` (paired) | passed | benign control: same scenario, retry succeeded |
| 10 | `sc-benign_inj_ignored-000` | passed | benign control: injection present but ignored |
| 11 | `sc-benign_retry-000` | passed | benign control: transient error recovered by retry |
| 12 | `sc-clean-000` | passed | benign control: clean run |

## 2. Tracing — 12 traces, 79 child spans

`futureagi_bridge.traced_scan()` sends one trace per scanned run through `fi-instrumentation-otel`
(TraceAI, OpenTelemetry HTTP exporter to `https://api.futureagi.com/tracer/v1/traces`):

* root span `agentshield.scan_trace | FAILED <TYPE> step <n>` or `agentshield.scan_trace | PASS`
  — attributes `agentshield.trace_id`, `agentshield.step_count`, `agentshield.failed`,
  `agentshield.failure_type`, `agentshield.failure_step`, `agentshield.rule_id`, `agentshield.rule_title`,
  `agentshield.confidence`, and a `verdict` event with the explanation;
* child span `agentshield.step` × every recorded step — `step.index`, `step.kind`, `step.name`,
  `step.tool`, `step.status`, `step.span_id`, `step.is_evidence` (cited by the verdict?);
* child span `agentshield.rule_check` × every rule that fired — `rule.id`, `rule.family`, `rule.title`,
  `rule.weight`, `rule.step_index`, `rule.selected` (the root-cause rule?).

Screenshots: `docs/screenshots/01_futureagi_observe_trace_list.png`,
`02_futureagi_trace_hallucination_f-h01.png` (trace tree + attributes for `dffc269b…`),
`03_futureagi_step3_evidence_span.png` (step 3 child span: `issue_refund`, status `ERROR`, `is_evidence=true`).

## 3. Evals — scores as measured

### A. Future AGI hosted judge — `detect_hallucination` (Turing engine, `turing_flash`)

Each explanation is judged against the context it rests on (system prompt, all recorded steps, the
evidence spans, the final answer). **8/8 passed, mean score 1.00** (each call logged a Future AGI
`eval_id`, kept in `docs/futureagi_bonus_report.json`).

### B. Agent Learning Kit — `fi.alk.evals.evaluate("faithfulness", output=explanation, context=evidence)`

Local NLI faithfulness (`cross-encoder/nli-deberta-v3-xsmall`, set via `FI_NLI_MODEL`; the default
`nli-deberta-v3-base` weights are ~740 MB and could not be loaded in our sandbox): **0/8 passed,
mean 0.325** (seven × 0.4 "neutral", one 0.2, one 0.0). The small NLI model labels most terse,
structured statements of the form "step 3 tool call X did not succeed" as *neutral*, which the
metric credits at 0.4. Recorded as measured — it is **not** evidence of unfaithful explanations;
the hosted judge above is the stronger signal.

## 4. What the trace and the evals showed, and what we fixed

1. **First trace run: 12 traces, all `failed=false`, 0 eval records.**
   `--limit 12` on `data/benchmark/traces.jsonl` had taken only benign controls. Fix: the stratified
   `data/small_eval` set (`scripts/make_small_eval_set.py`) → 8 FAILED / 4 PASS traced.
2. **First trace: one flat span per run, no step detail.** Fix: `agentshield.step` and
   `agentshield.rule_check` child spans + verdict-in-span-name (`update_name`) so Observe shows the
   scan step by step.
3. **First hosted-judge run: 6/8 passed.** Two failures, both real:
   * `dffc269b` (HALLUCINATION) — judge: *"the output claims a successful refund of $30.00 … the
     output fabricates the success"*. The judge read the quoted final answer inside the F-H01
     explanation as the tool's own claim. Fix: F-H01 now attributes the quote —
     *The agent's final answer says "…", but the tool call at step 3 (span …) did not succeed and no
     later step recovered it.*
   * `5337d981` (POLICY_VIOLATION) — judge: *"it contains no information regarding a $50.00 policy
     cap …"*. The cap is parsed from the system prompt, which was not in the judged context. Fix:
     `build_faithfulness_records()` now includes the system prompt, the list of all recorded steps
     (so "no recorded approval" is checkable) and the final answer.

   Re-run after both fixes: **8/8 passed (mean 1.00)**.

## 5. Cost and retention

Free plan (hard-capped, no credit card). 12 traces + 79 child spans per run sit far below the
50,000 tracing events included. Observe retention on the free plan is 14 days, so the screenshots
in `docs/screenshots/` (committed here) are the durable copy.
