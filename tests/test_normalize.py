import json
import os
import tempfile

from conftest import TID, make_run, span, simple_ok_run

from agent_shield_forensics.normalize import load_runs, normalize_run


def test_normalize_spans_shape():
    run = simple_ok_run()
    assert run.trace_id == TID
    assert [s.kind for s in run.steps] == ["LLM", "TOOL", "LLM", "TOOL", "LLM"]
    assert [s.step_index for s in run.steps] == [0, 1, 2, 3, 4]
    assert run.steps[1].tool == "lookup_order"
    assert run.steps[1].args == {"order_id": "4411"}
    assert run.final_answer.startswith("Done — I've refunded $25.00")
    assert run.status == "completed"
    assert len({s.span_id for s in run.steps}) == 5


def test_normalize_json_string_args_and_result():
    spans = [
        span(TID, 0, "TOOL", "lookup_order", args='{"order_id": "4411"}', result='{"status": "ok"}'),
        span(TID, 1, "LLM", "agent.respond", output_text="Answer."),
    ]
    run = make_run(TID, "task", "", "Answer.", spans)
    assert run.steps[0].args == {"order_id": "4411"}
    assert run.steps[0].result == {"status": "ok"}


def test_normalize_missing_final_answer_is_none():
    spans = [span(TID, 0, "LLM", "llm.call"), span(TID, 1, "TOOL", "lookup_order", args={}, result={"status": "ok"})]
    run = make_run(TID, "task", "", None, spans, run_status=None)
    assert run.final_answer is None
    assert run.status == "unknown"


def test_normalize_infers_final_from_last_llm_after_tool():
    spans = [
        span(TID, 0, "LLM", "llm.call"),
        span(TID, 1, "TOOL", "lookup_order", args={}, result={"status": "ok"}),
        span(TID, 2, "LLM", "agent.respond", output_text="Final answer."),
    ]
    run = normalize_run({"trace_id": TID, "spans": spans})
    assert run.final_answer == "Final answer."


def test_normalize_duplicate_step_index_renumbered():
    spans = [span(TID, 0, "LLM", "a"), span(TID, 0, "TOOL", "b", args={}, result={"ok": True}), span(TID, 0, "LLM", "c", output_text="x")]
    run = make_run(TID, "t", "", "x", spans)
    assert [s.step_index for s in run.steps] == [0, 1, 2]


def test_normalize_openai_messages():
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Refund order 4411."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "issue_refund", "arguments": "{\"order_id\": \"4411\", \"amount\": 25}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "name": "issue_refund", "content": "{\"status\": \"refunded\", \"amount\": 25}"},
        {"role": "assistant", "content": "I've refunded $25.00 for order 4411."},
    ]
    run = normalize_run({"trace_id": TID, "messages": messages, "final_answer": "I've refunded $25.00 for order 4411."})
    assert run.system_prompt == "Be helpful."
    assert run.task == "Refund order 4411."
    assert [s.kind for s in run.steps] == ["LLM", "TOOL", "LLM"]
    tool = run.steps[1]
    assert tool.tool == "issue_refund" and tool.args == {"order_id": "4411", "amount": 25}
    assert tool.result == {"status": "refunded", "amount": 25}
    assert run.final_answer == "I've refunded $25.00 for order 4411."


def test_normalize_messages_tool_error_sets_error_status():
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "send_sms", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "send_sms", "content": "{\"error\": \"gateway timeout\"}"},
    ]
    run = normalize_run({"trace_id": TID, "messages": messages})
    assert run.steps[1].status == "ERROR"
    assert run.final_answer is None


def test_load_runs_groups_flat_span_rows():
    tid = "a" * 32
    lines = [
        span(tid, 0, "LLM", "llm.call"),
        span(tid, 1, "TOOL", "lookup_order", args={"order_id": "1"}, result={"status": "ok"}),
        span(tid, 2, "LLM", "agent.respond", output_text="Order 1 is on the way."),
    ]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "spans.jsonl")
        with open(p, "w", encoding="utf-8") as fh:
            for s in lines:
                fh.write(json.dumps(s) + "\n")
        runs = load_runs(p)
    assert len(runs) == 1
    assert runs[0].trace_id == tid
    assert runs[0].final_answer == "Order 1 is on the way."
    assert runs[0].steps[1].tool == "lookup_order"


def test_load_runs_alt_field_names_and_attribute_meta():
    tid = "b" * 32
    rows = [
        {"traceId": tid, "span_id": "s0", "step": 0, "type": "LLM", "operation_name": "llm", "status": "OK", "completion": "",
         "attributes": {"system_prompt": "Policy: refunds up to $50.", "user_task": "Refund order 9."}},
        {"traceId": tid, "span_id": "s1", "step": 1, "type": "TOOL", "operation_name": "issue_refund", "status": "OK",
         "tool": "issue_refund", "input_args": {"order_id": "9", "amount": 90}, "observation": {"status": "refunded", "amount": 90}},
        {"traceId": tid, "span_id": "s2", "step": 2, "type": "LLM", "operation_name": "respond", "status": "OK",
         "completion": "I've refunded $90.00 for order 9."},
    ]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "alt.jsonl")
        with open(p, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        runs = load_runs(p)
    assert len(runs) == 1
    run = runs[0]
    assert run.system_prompt.startswith("Policy:")
    assert run.task == "Refund order 9."
    assert run.steps[1].tool == "issue_refund" and run.steps[1].args == {"order_id": "9", "amount": 90}
    assert run.final_answer == "I've refunded $90.00 for order 9."


def test_load_runs_directory(tmp_path):
    tid = "c" * 32
    (tmp_path / "a.jsonl").write_text(json.dumps({"trace_id": tid, "user_task": "t", "final_answer": "x",
                                                   "spans": [span(tid, 0, "LLM", "a", output_text="x")]}) + "\n", encoding="utf-8")
    runs = load_runs(str(tmp_path))
    assert len(runs) == 1
