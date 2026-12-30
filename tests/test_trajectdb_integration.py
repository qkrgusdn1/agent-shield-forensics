"""Live TrajectDB integration tests.

Skipped automatically when no TrajectDB server is reachable at $TRAJECTDB_URL
(default http://127.0.0.1:4318). Start one with scripts/start_trajectdb.sh.
"""

import json
import os
import uuid

import pytest

from agent_shield_forensics import trajectdb_store as tdb
from agent_shield_forensics.detector import analyze_run
from agent_shield_forensics.normalize import load_runs

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACES = os.path.join(REPO, "data", "benchmark", "traces.jsonl")
LABELS = os.path.join(REPO, "data", "benchmark", "labels.jsonl")


def _client():
    try:
        client = tdb.make_client()
    except tdb.TrajectDBUnavailable:
        pytest.skip("trajectdb SDK not installed")
    if not tdb.ping(client):
        pytest.skip("no TrajectDB server at %s" % os.environ.get("TRAJECTDB_URL", tdb.DEFAULT_URL))
    return client


@pytest.fixture(scope="module")
def live():
    client = _client()
    project = "test_" + uuid.uuid4().hex[:8]
    runs = load_runs(TRACES)
    # a small slice covering every failure family + benign controls
    labels = {l["trace_id"]: l for l in (json.loads(x) for x in open(LABELS, encoding="utf-8") if x.strip())}
    picked = []
    seen = set()
    for r in runs:
        l = labels[r.trace_id]
        key = l["failure_type"] or "PASS"
        if key in seen:
            continue
        seen.add(key)
        picked.append(r)
    # add a paired bad/control pair for DIFF TRAJECTORIES
    pair = [r for r in runs if r.scenario_id == "sc-halluc-success-00"]
    picked.extend(pair)
    ing = tdb.ingest_runs(client, picked, project_id=project)
    return {"client": client, "project": project, "runs": picked, "ingest": ing, "pair": pair}


def test_ingest_and_roundtrip_verdict_parity(live):
    client, project = live["client"], live["project"]
    assert live["ingest"]["spans"] > 0
    loaded = tdb.load_runs(client, project_id=project)
    assert len(loaded) == len(live["runs"])
    by_offline = {r.trace_id: analyze_run(r) for r in live["runs"]}
    for run in loaded:
        v = analyze_run(run)
        o = by_offline[run.trace_id]
        assert (v.failed, v.failure_type, v.failure_step) == (o.failed, o.failure_type, o.failure_step), run.trace_id


def test_prescreen_atql_queries(live):
    res = tdb.prescreen(live["client"], project_id=live["project"])
    assert set(res) == {"tool_error_then_llm", "repeated_tool_errors", "retrieval_then_action"}
    for name, d in res.items():
        assert "error" not in d, d
        assert isinstance(d["trace_ids"], list)
        assert d["elapsed_ms"] >= 0


def test_explain_with_show_tree_timeline_and_diff(live):
    pair = live["pair"]
    assert len(pair) == 2
    bad = next(r for r in pair if r.meta.get("role") == "bad")
    good = next(r for r in pair if r.meta.get("role") == "control")
    out = tdb.explain_trace(live["client"], bad.trace_id, vs=good.trace_id, project_id=live["project"])
    assert out["verdict"]["failed"] is True and out["verdict"]["failure_type"] == "HALLUCINATION"
    assert out["timeline"]["rows"] and len(out["timeline"]["rows"]) == len(bad.steps)
    assert isinstance(out["tree"]["text"], str)
    diff = out["diff_vs_control"]
    assert diff["rows"] and diff["first_divergence"] is not None
    ops = {r["op"] for r in diff["rows"]}
    assert "SAME" in ops and ("ONLY_B" in ops or "ONLY_A" in ops or "CHANGED" in ops)
