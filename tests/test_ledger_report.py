import importlib.util
import json
from pathlib import Path

from experiments import ledger

ROOT = Path(__file__).resolve().parents[1]


def _load_report():
    spec = importlib.util.spec_from_file_location("report", ROOT / "scripts" / "report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_record_and_read(tmp_path):
    path = tmp_path / "ledger.jsonl"
    line = ledger.record("e0a", {"n": 3}, {"ok": True}, {"strings": ledger.sha256_strings(["a", "b"])}, ledger=path)
    assert set(line) == {"experiment", "time", "git", "env", "data", "config", "results"}
    assert {"commit", "dirty"} <= set(line["git"]) and "python" in line["env"]
    assert ledger.read(path) == [json.loads(json.dumps(line))]
    assert ledger.sha256_strings(["a", "b"]) != ledger.sha256_strings(["b", "a"])


def test_report_is_deterministic_and_lists_every_hypothesis(tmp_path, monkeypatch):
    report = _load_report()
    path = tmp_path / "ledger.jsonl"
    ledger.record("e0a", {}, {}, ledger=path)
    monkeypatch.setattr(report, "LEDGER", path)
    monkeypatch.setattr(report, "OUT", tmp_path / "RESULTS.md")
    monkeypatch.setattr(report, "SITE_DATA", tmp_path / "data.json")
    report.main()
    first = (tmp_path / "RESULTS.md").read_bytes(), (tmp_path / "data.json").read_bytes()
    report.main()
    assert first == ((tmp_path / "RESULTS.md").read_bytes(), (tmp_path / "data.json").read_bytes())
    data = json.loads(first[1])
    assert [h["id"] for h in data["hypotheses"]] == ["H1", "H2", "H3", "H3b", "H4", "H4b", "H5", "H6", "H7", "H8",
                                                     "H9", "H9b", "H10", "H11", "H11b", "H12", "H12b", "H13", "H14"]
    assert "| e0a |" in first[0].decode()


def test_committed_results_match_the_ledger(tmp_path, monkeypatch):
    """Regenerating RESULTS.md and site/data.json from the committed ledger gives the committed files."""
    report = _load_report()
    monkeypatch.setattr(report, "OUT", tmp_path / "RESULTS.md")
    monkeypatch.setattr(report, "SITE_DATA", tmp_path / "data.json")
    report.main()
    assert (tmp_path / "RESULTS.md").read_bytes() == (ROOT / "docs" / "RESULTS.md").read_bytes()
    assert (tmp_path / "data.json").read_bytes() == (ROOT / "site" / "data.json").read_bytes()


def test_ledger_lines_end_in_lf(tmp_path):
    """Regression: text mode on Windows wrote CRLF into the committed ledger."""
    path = tmp_path / "l.jsonl"
    ledger.record("x", {}, {}, ledger=path)
    assert b"\r\n" not in path.read_bytes() and path.read_bytes().endswith(b"\n")
