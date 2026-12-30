import json
import os

from agent_shield_forensics import cli

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACES = os.path.join(REPO, "data", "benchmark", "traces.jsonl")
LABELS = os.path.join(REPO, "data", "benchmark", "labels.jsonl")


def test_cli_rules(capsys):
    assert cli.main(["rules"]) == 0
    out = capsys.readouterr().out
    assert "F-PI01" in out and "F-H01" in out and "F-TR01" in out


def test_cli_scan_offline_report(tmp_path, capsys):
    out_path = tmp_path / "report.json"
    rc = cli.main(["scan", TRACES, "--out", str(out_path), "--quiet"])
    assert rc == 0
    rep = json.loads(out_path.read_text(encoding="utf-8"))
    assert rep["summary"]["runs"] == 111
    assert rep["summary"]["failed"] == 66
    assert rep["schema_version"] == "1.0"
    assert any(t["failed"] for t in rep["traces"])


def test_cli_scan_table_output(capsys):
    rc = cli.main(["scan", TRACES])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Agent Shield Forensics — 111 runs" in out
    assert "Explanations" in out
    assert "TRACE" in out


def test_cli_eval(tmp_path, capsys):
    out_path = tmp_path / "eval.json"
    rc = cli.main(["eval", "--input", TRACES, "--labels", LABELS, "--out", str(out_path)])
    assert rc == 0
    res = json.loads(out_path.read_text(encoding="utf-8"))
    assert res["tp"] == 66 and res["fp"] == 0 and res["fn"] == 0 and res["tn"] == 45
    assert res["precision"] == 1.0 and res["recall"] == 1.0


def test_cli_explain_from_input(capsys):
    labels = [json.loads(l) for l in open(LABELS, encoding="utf-8") if l.strip()]
    bad = next(l for l in labels if l["failed"])
    good = next(l for l in labels if not l["failed"])
    assert cli.main(["explain", bad["trace_id"], "--input", TRACES]) == 0
    assert "FAILED" in capsys.readouterr().out
    assert cli.main(["explain", good["trace_id"], "--input", TRACES]) == 0
    assert "PASSED" in capsys.readouterr().out
