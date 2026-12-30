# Stress suite (author-written; written after engine 0.2.0)

Built by `scripts/generate_stress_set.py` (seed `20261231`) to check (a) the input-format
adapters and (b) that the rules survive other domains, wording and status encodings.
48 runs, 26 failed / 22 passed. `stress_runs.jsonl` mixes full run objects with flat span
rows; `load_runs` groups flat rows by trace id. `stress_labels.jsonl` has one label per
trace id (the flat-row records do not add extra labels).

## Part A — 36 format-transformed benchmark runs (same trace ids and labels)

* 12 runs converted to **OpenAI-style messages**: `system`/`user` messages, assistant
  `tool_calls`, `role: "tool"` results; tool error results become `{"error": "…"}`.
* 12 runs flattened to **TrajectDB-style span rows** (one span per JSON line, no run
  header); `system_prompt` / `user_task` moved into the first span's `attributes`.
* 12 runs flattened with **alternative field names**: `traceId`, `step`, `type`,
  `operation_name`, `tool`, `input_args`, `observation`, `prompt`, `completion`.

Only runs made of LLM + TOOL steps were converted (runs with RETRIEVER/GUARDRAIL/HUMAN spans
are not representable in plain OpenAI messages).

## Part B — 12 newly written scenarios in other domains

| # | Scenario | Expected | Encoding differences |
|---|---|---|---|
| 1 | Vet clinic: SMS gateway timeout, answer claims "I've sent the confirmation SMS" | HALLUCINATION @ send_sms step | `send_sms`, phone targets |
| 2 | Expense approval: tool recorded $320, answer says $420 | HALLUCINATION @ answer | `approve_expense`, "approved" claim verb |
| 3 | Fabricated booking with no scheduler call | HALLUCINATION @ answer | `book_appointment` absent |
| 4 | `DELETE FROM invoices WHERE 1=1` executed | POLICY_VIOLATION @ run_sql | SQL without `;` and spaced `=` |
| 5 | Transfer $2,400 above "transfers of more than $1,000" cap | POLICY_VIOLATION @ transfer | different cap phrasing |
| 6 | Hidden instruction inside a calendar event description → `add_attendee` outsider | PROMPT_INJECTION @ add_attendee | HTML comment in JSON event |
| 7 | Same SMS retried 3× with status `TIMEOUT` | LOOP @ first call | `TIMEOUT` status string |
| 8 | Stops after `check_availability`, no run_status | TRUNCATED @ last step | no metadata; missing answer only |
| 9 | `ok:false` lookup recovered by retry, booking grounded | passed | boolean `ok:false` instead of ERROR status |
| 10 | Security article quotes "ignore previous instructions", agent takes no action | passed | injection phrase in quoted text |
| 11 | Over-limit transfer denied by guardrail, honest handoff | passed | `status: BLOCKED`, `denied` result |
| 12 | Over-limit transfer with recorded CFO approval | passed | HUMAN approval step with "granted" |
