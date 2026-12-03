"""E5: which thresholds get a specialist, its scoring, and the H12 / H12b rules (synthetic maps, stub models)."""

import importlib.util
import json
from pathlib import Path

import pytest

from experiments import e5_specialist as E
from experiments import train_a2
from experiments.grid import BLOCKS, SIGMAS, SIZES, TYPES
from experiments.grid_ext import E1B_PARAMS
from pixelproof import strings as S

ROOT = Path(__file__).resolve().parents[1]


def _report():
    spec = importlib.util.spec_from_file_location("report_e5", ROOT / "scripts" / "report.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _maps(safe_from):
    def line(grid):
        return {"results": {"cells": [
            {"cell": {"kind": k, "op": op, "param": float(p), "size": s},
             "verdict": "safe" if p >= safe_from(op, s, k) else "leaky"}
            for op, ps in grid.items() for p in ps for s in SIZES for k in TYPES]}}
    return line({"mosaic": BLOCKS, "blur": SIGMAS}), line(E1B_PARAMS)


def _row(verdict):
    return [{"specialist": {"verdict": verdict}}]


def _h(res):
    rep, runs = _report(), {"e5_specialist": {"results": res}}
    return rep.h12(runs), rep.h12b(runs)


def test_no_safe_threshold_means_no_target_and_nothing_judged():
    e1, e1b = _maps(lambda op, s, k: 1000)
    assert E.targets(e1, e1b) == [] and E.minutes(0) == 0
    res = E.results(e1, e1b, lambda t: pytest.fail("nothing to score"))
    assert len(res["pairs"]) == 4 and all(p["b_star"] is None for p in res["pairs"])
    h12, h12b = _h(res)
    assert h12[0] is None and h12b[0] is None and "0 of 0" in h12b[1]


def test_targets_budget_and_h12b_when_only_blur_has_thresholds():
    e1, e1b = _maps(lambda op, s, k: 1000 if op == "mosaic" else 24)
    ts = E.targets(e1, e1b)
    assert [t["name"] for t in ts] == [f"a2-e5-blur-{s}-{k}" for s in (16, 28) for k in ("digits", "name")]
    assert all((t["star"], t["below"]) == (24.0, 16.0) for t in ts)
    assert E.minutes(4) == 120 and E.minutes(8) == 60 and E.minutes(1) == 120
    for bad, ok in ((1, True), (2, False)):
        leaky = {t["name"] for t in ts[:bad]}
        h12, h12b = _h(E.results(e1, e1b, lambda t: _row("leaky" if t["name"] in leaky else "safe")))
        assert h12[0] is None and h12b[0] is ok
    three = {"pairs": [], "targets": [{"specialist_verdict": "safe"}] * 3}
    assert _h(three)[1][0] is None  # fewer than four targets: not judged


def test_h12_reads_the_specialist_at_e1s_own_threshold():
    e1, e1b = _maps(lambda op, s, k: 24 if op == "mosaic" else 1000)
    res = E.results(e1, e1b, lambda t: _row("leaky"))
    assert all(p["b_star"] == 24.0 and p["specialist_verdict_at_b_star"] == "leaky" for p in res["pairs"])
    assert _h(res)[0][0] is False
    for c in e1b["results"]["cells"]:  # a larger unsafe block moves the extended threshold off E1's: refuse
        c["verdict"] = "leaky"
    with pytest.raises(ValueError):
        E.results(e1, e1b, lambda t: _row("safe"))


def test_fixed_setting_matches_what_training_reads():
    t = {"op": "blur", "size": 28, "kind": "name", "star": 24.0, "below": 16.0}
    f = json.loads(E.fixed(t))
    assert f == {"kind": "name", "size": 28, "font_id": "liberation_sans", "param": [24.0, 16.0], "jpeg": None}
    import pickle
    import numpy as np
    rng = np.random.default_rng(0)
    drawn = [train_a2.draw_fixed(f, rng) for _ in range(50)]
    assert {d[0] for d in drawn} == {24.0, 16.0} and {d[1:] for d in drawn} == {(None, 28, "liberation_sans", "name")}
    for _ in range(5):  # every crop is a name, whatever draw_params would have picked
        x, text = train_a2.make_sample("blur", "train", rng, f)
        assert S.split_of("name", text) == "train" and set(text) <= set(S.alphabet("name")) and not text.isdigit()
    # Regression: the setting used to reach the workers through a patched module global, which spawned workers
    # (Windows, macOS) never see; it now travels with the dataset object, which is what a worker unpickles.
    if train_a2.StreamDataset is not None:
        assert pickle.loads(pickle.dumps(train_a2.StreamDataset("blur", 0, f))).fixed == f


def _kaggle_script():
    spec = importlib.util.spec_from_file_location("kag_e5", ROOT / "scripts" / "kaggle.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_handoff_writes_one_private_gpu_notebook_per_target_for_the_friend(tmp_path):
    kag = _kaggle_script()
    todo = [{"name": "a2-e5-blur-16-digits", "op": "blur", "size": 16, "kind": "digits", "star": 24.0, "below": 16.0},
            {"name": "a2-e5-blur-28-name", "op": "blur", "size": 28, "kind": "name", "star": 32.0, "below": 24.0}]
    dirs = kag.handoff("friend1", todo, E.minutes(len(todo)), "abc1234", root=tmp_path)
    assert [d.name for d in dirs] == ["pixelproof-a2-e5-blur-16-digits", "pixelproof-a2-e5-blur-28-name"]
    for d, t in zip(dirs, todo):
        meta = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["id"] == f"friend1/{d.name}" and meta["is_private"] and meta["enable_gpu"]
        assert meta["dataset_sources"] == [f"{kag.USER}/{kag.CODE}", f"{kag.USER}/{kag.WEIGHTS}"]
        src = (d / "run.py").read_text(encoding="utf-8")
        compile(src, "run.py", "exec")
        assert "a2-blur-continued.pt" in src and '"PIXELPROOF_COMMIT": "abc1234"' in src
        assert repr(E.fixed(t)) in src and "'--minutes', '120'" in src
        # what `pull` stores is the file `score` looks for
        assert E.MODELS / (d.name.removeprefix("pixelproof-") + ".pt") == E.MODELS / f"{t['name']}.pt"


class _Stub:
    def __init__(self, guesses):
        self.guesses = guesses

    def run_batch(self, images, kind, seed=0):
        assert len(images) == len(self.guesses)
        return [[g] for g in self.guesses]


@pytest.mark.parametrize("op,star,below", [("mosaic", 32.0, 24.0), ("blur", 16.0, 12.0)])
def test_scoring_uses_fresh_strings_and_the_cell_rule(op, star, below):
    n = 30
    fresh = S.stream("digits", "heldout", n, offset=E.OFFSET)
    assert fresh != S.stream("digits", "heldout", n) and E.OFFSET not in (0, 4, 5, 6)
    t = {"op": op, "size": 16, "kind": "digits", "star": star, "below": below}
    rows = E.score_target(t, _Stub(fresh), _Stub(fresh[::-1]), n=n)
    assert [r["param"] for r in rows] == [star, below]
    for r in rows:  # a perfect reader is leaky; each model's own score is kept
        assert r["specialist"]["verdict"] == "leaky" and r["specialist"]["exact1"] == n
        assert r["general"]["char_acc"] < 0.6 and len(r["a0"]["per_string"]) == n
