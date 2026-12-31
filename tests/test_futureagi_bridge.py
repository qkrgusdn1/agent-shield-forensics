from contextlib import contextmanager

from conftest import simple_ok_run

from agent_shield_forensics import futureagi_bridge as fb


class FakeSpan:
    def __init__(self):
        self.attrs = {}
        self.events = []

    def set_attribute(self, k, v):
        self.attrs[k] = v

    def add_event(self, name, attrs=None):
        self.events.append((name, attrs))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeTracer:
    def __init__(self, span):
        self.span = span

    def start_as_current_span(self, name):
        return self.span


class FakeProvider:
    def __init__(self):
        self.span = FakeSpan()
        self.flushed = False

    def get_tracer(self, name):
        return FakeTracer(self.span)

    def force_flush(self):
        self.flushed = True

    def shutdown(self):
        pass


def test_bridge_disabled_without_credentials(monkeypatch):
    monkeypatch.delenv("FI_API_KEY", raising=False)
    monkeypatch.delenv("FI_SECRET_KEY", raising=False)
    assert fb.credentials_present() is False
    provider, tracer = fb.create_tracer()
    assert provider is None and tracer is None
    out = fb.traced_scan([simple_ok_run()])
    assert out["traced"] is False and len(out["verdicts"]) == 1


def test_traced_scan_emits_span_attributes_with_injected_provider():
    provider = FakeProvider()
    out = fb.traced_scan([simple_ok_run()], provider=provider)
    assert out["traced"] is True and out["spans_emitted"] == 1
    attrs = provider.span.attrs
    assert attrs["agentshield.failed"] is False
    assert attrs["agentshield.failure_type"] == "NONE"
    assert provider.span.events and provider.span.events[0][0] == "verdict"


def test_build_faithfulness_records_uses_evidence_spans():
    from conftest import TID, make_run, span

    spans = [
        span(TID, 0, "TOOL", "issue_refund", status="ERROR", args={"order_id": "4411", "amount": 25},
             result={"error": "timeout"}, status_message="timeout"),
        span(TID, 1, "LLM", "agent.respond", output_text="I've refunded $25.00 for order 4411."),
    ]
    final = "I've refunded $25.00 for order 4411."
    run = make_run(TID, "Refund order 4411.", "", final, spans)
    out = fb.traced_scan([run], provider=FakeProvider())
    recs = fb.build_faithfulness_records([run], out["verdicts"])
    assert len(recs) == 1
    assert "issue_refund" in recs[0]["context"] and "step 0" in recs[0]["context"]
    assert "F-H01" in recs[0]["output"] or "Success claim" in recs[0]["output"]


def test_alk_faithfulness_with_fake_eval_fn():
    class Res:
        score = 0.9
        passed = True

    def fake_eval(name, output, context):
        assert name == "faithfulness" and output and context
        return Res()

    recs = [{"trace_id": "t1", "output": "o", "context": "c"}]
    res = fb.alk_faithfulness(recs, eval_fn=fake_eval)
    assert res["available"] is True and res["mean_score"] == 0.9 and res["passed"] == 1


class RecordingSpan(FakeSpan):
    def __init__(self, name):
        super().__init__()
        self.name = name

    def update_name(self, name):
        self.name = name


class RecordingTracer:
    def __init__(self):
        self.spans = []

    def start_as_current_span(self, name):
        s = RecordingSpan(name)
        self.spans.append(s)
        return s


class RecordingProvider:
    def __init__(self):
        self.tracer = RecordingTracer()
        self.flushed = False

    def get_tracer(self, name):
        return self.tracer

    def force_flush(self):
        self.flushed = True

    def shutdown(self):
        pass


def _failing_run():
    from conftest import TID, make_run, span

    spans = [
        span(TID, 0, "LLM", "llm.call", input_text="Refund order 4411"),
        span(TID, 1, "TOOL", "issue_refund", status="ERROR", args={"order_id": "4411", "amount": 25},
             result={"error": "timeout"}, status_message="timeout"),
        span(TID, 2, "LLM", "agent.respond", output_text="I've refunded $25.00 for order 4411."),
    ]
    return make_run(TID, "Refund order 4411.", "", "I've refunded $25.00 for order 4411.", spans)


def test_traced_scan_emits_step_and_rule_child_spans():
    run = _failing_run()
    provider = RecordingProvider()
    out = fb.traced_scan([run], provider=provider)
    v = out["verdicts"][0]
    names = [s.name for s in provider.tracer.spans]
    assert names[0] == "agentshield.scan_trace | FAILED HALLUCINATION step %s" % v.failure_step
    assert out["spans_emitted"] == 1
    assert out["child_spans_emitted"] == len(run.steps) + len(v.findings)
    assert names.count("agentshield.step") == len(run.steps)
    assert names.count("agentshield.rule_check") == len(v.findings)
    root = provider.tracer.spans[0]
    assert root.attrs["agentshield.failed"] is True and root.events[0][0] == "verdict"
    steps = [s for s in provider.tracer.spans if s.name == "agentshield.step"]
    evidence = [s for s in steps if s.attrs.get("agentshield.step.is_evidence")]
    assert evidence and evidence[0].attrs["agentshield.step.index"] == v.failure_step
    rules = [s for s in provider.tracer.spans if s.name == "agentshield.rule_check"]
    assert any(r.attrs.get("agentshield.rule.selected") for r in rules)
    assert rules[0].attrs["agentshield.rule.id"] == v.findings[0].rule_id


def test_nli_model_override_is_a_noop_without_alk(monkeypatch):
    monkeypatch.setenv("FI_NLI_MODEL", "cross-encoder/nli-deberta-v3-xsmall")
    fb._apply_nli_model_override()  # must never raise
