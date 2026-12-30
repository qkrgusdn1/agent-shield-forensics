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
