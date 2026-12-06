"""E8: a specialist at every safe blur threshold, and the H14 rule (synthetic maps, stub models)."""

import importlib.util
import json
from pathlib import Path

import pytest

from experiments import e5_specialist as E5
from experiments import e8_specialist as E
from pixelproof import strings as S
from tests.test_e5 import _Stub, _maps, _report

ROOT = Path(__file__).resolve().parents[1]


def _safe_from(op, s, k):
    """Blur thresholds like the real E1b map: hex at every size, email at 12 px; mosaic never safe."""
    if op == "mosaic":
        return 1000
    return {("hex", 16): 24, ("hex", 20): 24, ("hex", 12): 32, ("hex", 28): 32, ("email", 12): 32}.get((k, s), 1000)


def test_targets_are_every_blur_row_with_a_threshold_and_nothing_else():
    e1, e1b = _maps(_safe_from)
    ts = E.targets(e1, e1b)
    assert {t["name"] for t in ts} == {"a2-e8-blur-12-hex", "a2-e8-blur-12-email", "a2-e8-blur-16-hex",
                                        "a2-e8-blur-20-hex", "a2-e8-blur-28-hex"}
    got = {(t["size"], t["kind"]): (t["star"], t["below"]) for t in ts}
    assert got[(16, "hex")] == (24.0, 16.0) and got[(12, "email")] == (32.0, 24.0)
    # no name or digits row, and none of E5's four pairs: E5 has no target on this map
    assert E5.targets(e1, e1b) == []


def _h14(verdicts):
    ts = [{"size": 12, "kind": "hex", "star": 32.0, "specialist_verdict": v} for v in verdicts]
    return _report().h14({"e8_specialist": {"results": {"targets": ts}}})


@pytest.mark.parametrize("verdicts,ok", [
    (["safe"] * 5, True),
    (["safe"] * 4 + ["partial"], True),
    (["safe"] * 3 + ["partial"] * 2, False),
    (["safe"] * 4 + ["leaky"], False),  # one leaky target is enough to reject
    (["safe"] * 4, False),  # fewer than the five pre-registered targets cannot support it
])
def test_h14_rule(verdicts, ok):
    assert _h14(verdicts)[0] is ok


def test_h14_not_judged_without_its_run_or_targets():
    rep = _report()
    assert rep.h14({})[0] is None
    assert _h14([])[0] is None


def test_scoring_uses_e8s_own_fresh_strings():
    n = 20
    e8 = S.stream("hex", "heldout", n, offset=E.OFFSET)
    assert e8 != S.stream("hex", "heldout", n, offset=E5.OFFSET) and E.SEED != E5.SEED
    t = {"op": "blur", "size": 16, "kind": "hex", "star": 24.0, "below": 16.0}
    rows = E5.score_target(t, _Stub(e8), _Stub(e8[::-1]), n=n, offset=E.OFFSET, seed=E.SEED)
    assert [r["param"] for r in rows] == [24.0, 16.0]
    assert all(r["specialist"]["exact1"] == n for r in rows)


def test_results_keep_both_verdicts_at_the_threshold():
    e1, e1b = _maps(_safe_from)

    def score(t):
        return [{"general": {"verdict": "safe"}, "specialist": {"verdict": "partial" if t["size"] == 28 else "safe"}}]

    res = E.results(e1, e1b, score)
    assert len(res["targets"]) == 5 and all(t["general_verdict"] == "safe" for t in res["targets"])
    assert [t["specialist_verdict"] for t in res["targets"] if t["size"] == 28] == ["partial"]


def test_handoff_for_e8_writes_five_two_hour_notebooks(tmp_path):
    spec = importlib.util.spec_from_file_location("kag_e8", ROOT / "scripts" / "kaggle.py")
    kag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kag)
    e1, e1b = _maps(_safe_from)
    dirs = kag.handoff("friend2", E.targets(e1, e1b), E.MINUTES, "abc1234", root=tmp_path)
    assert len(dirs) == 5 and all(d.name.startswith("pixelproof-a2-e8-blur-") for d in dirs)
    for d in dirs:
        meta = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
        src = (d / "run.py").read_text(encoding="utf-8")
        assert meta["id"] == f"friend2/{d.name}" and meta["enable_gpu"] and meta["is_private"]
        assert "a2-blur-continued.pt" in src and "'--minutes', '120'" in src


def test_the_ledger_never_names_a_friends_kaggle_account():
    spec = importlib.util.spec_from_file_location("kag_owner", ROOT / "scripts" / "kaggle.py")
    kag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kag)
    assert kag.public_owner(kag.USER) == kag.USER and kag.public_owner("someone-else") == "friend"
    ledger = (ROOT / "results" / "ledger.jsonl").read_text(encoding="utf-8")
    owners = {k.split("/")[0] for k in __import__("re").findall(r'"kaggle_kernel": "([^"]+)"', ledger)}
    assert owners <= {kag.USER, "friend"}
