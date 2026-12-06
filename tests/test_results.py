"""The published results, pinned. These are the verdicts and headline numbers of v1.0.0 as computed from the committed
ledger. If a change to a rule, the report or the ledger moves any of them, this fails, and the change has to be
explained in PLAN.md (a dated deviation) and CHANGELOG.md before the pins are updated. Verdicts are never reworded."""

import json
from pathlib import Path

import pytest

from scripts import report

ROOT = Path(__file__).resolve().parents[1]

VERDICTS = {
    "H1": "supported", "H2": "not supported", "H3": "not judged", "H3b": "not judged", "H4": "not supported",
    "H4b": "not supported", "H5": "supported", "H6": "supported", "H7": "supported", "H8": "supported",
    "H9": "supported", "H9b": "supported", "H10": "not supported", "H11": "not supported", "H11b": "not supported",
    "H12": "not judged", "H12b": "not judged", "H13": "supported", "H14": "not supported",
}


@pytest.fixture(scope="module")
def runs():
    return report.latest(ROOT / "results" / "ledger.jsonl")


def test_every_verdict_is_pinned(runs):
    got = {h["id"]: h["verdict"] for h in report.hypotheses(runs)}
    assert got == VERDICTS


def test_every_final_run_was_recorded_from_a_clean_tree(runs):
    dirty = [name for name, r in runs.items() if r["git"].get("dirty")]
    # the one exception is a 4-string dev survey of the search beam (FINDINGS.md); no verdict reads it
    assert dirty == ["dev_survey_beam32"]
    assert runs["dev_survey_beam32"]["config"]["split"] == "dev"


def test_no_mosaic_cell_is_safe_on_the_extended_map(runs):
    pool = report.cells(runs["e1"]) + report.cells(runs["e1b"])
    mosaic = [c for c in pool if c["cell"]["op"] == "mosaic"]
    assert len(mosaic) == 192 and not [c for c in mosaic if c["verdict"] == "safe"]


def test_blur_thresholds_on_the_extended_map(runs):
    thr = report.thresholds(runs["e1"], "blur", runs["e1b"])
    found = {k: v for k, v in thr.items() if v is not None}
    assert found == {(12, "hex"): 32.0, (16, "hex"): 24.0, (20, "hex"): 24.0, (28, "hex"): 32.0, (12, "email"): 32.0}


def test_e8_specialists_at_the_thresholds(runs):
    ts = runs["e8_specialist"]["results"]["targets"]
    got = {(t["size"], t["kind"]): (t["general_verdict"], t["specialist_verdict"]) for t in ts}
    assert got == {(12, "hex"): ("safe", "partial"), (12, "email"): ("partial", "leaky"),
                   (16, "hex"): ("safe", "leaky"), (20, "hex"): ("safe", "partial"), (28, "hex"): ("safe", "partial")}
    # every specialist came from the pinned code and was scored at a clean commit
    assert runs["e8_specialist"]["git"] == {"commit": "aa00b7a", "dirty": False}
    for t in ts:
        train = runs[f"train_a2-e8-blur-{t['size']}-{t['kind']}"]
        assert train["git"]["commit"] == "d76cc84" and not train["git"]["dirty"]
        assert train["data"]["weights_sha256"] == runs["e8_specialist"]["data"]["specialists_sha256"][
            f"a2-e8-blur-{t['size']}-{t['kind']}"]


def test_redactor_counts(runs):
    e4, e4b = runs["e4_redactor"]["results"], runs["e4b"]["results"]
    assert sum(v["flagged"] for v in e4["leak_classes"].values()) == sum(v["n"] for v in e4["leak_classes"].values()) == 700
    assert (e4["outputs_passed"], e4["outputs_total"], e4["ink_outside_docs"]) == (500, 500, 9)
    assert (e4b["outputs_passed"], e4b["outputs_total"], e4b["ink_outside_docs"]) == (500, 500, 0)


def test_published_site_data_is_the_ledgers():
    data = json.loads((ROOT / "site" / "data.json").read_text(encoding="utf-8"))
    assert {h["id"]: h["verdict"] for h in data["hypotheses"]} == VERDICTS
