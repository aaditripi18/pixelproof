"""E1b (the extended map): its grid, thresholds on E1 and E1b together, H3b, H4b and the report table."""

import importlib.util
from pathlib import Path

from experiments import run_map
from experiments.grid import BLOCKS, SIGMAS, SIZES, TYPES
from experiments.grid_ext import E1B_BLOCKS, E1B_SIGMAS, EXT, e1b_cells

ROOT = Path(__file__).resolve().parents[1]
X_HEIGHT = {12: 6, 16: 8, 20: 10, 28: 14}


def _report():
    spec = importlib.util.spec_from_file_location("report_e1b", ROOT / "scripts" / "report.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cell(op, p, s, k, verdict):
    v = {"verdict": verdict}
    return {"cell": {"kind": k, "op": op, "param": float(p), "size": s}, "x_height": X_HEIGHT[s], "verdict": verdict,
            "a1_verdict": v, "a2_verdict": v, "a0": {"char_acc": 0.2}, "a1": {"char_acc": 0.5}, "a2": {"char_acc": 0.4}}


def _runs(safe_from):
    """E1 and E1b lines where cells are safe from safe_from(op, size, kind) upward, else leaky."""
    def line(name, params):
        cs = [_cell(op, p, s, k, "safe" if p >= safe_from(op, s, k) else "leaky")
              for op, ps in params.items() for p in ps for s in SIZES for k in TYPES]
        return {"experiment": name, "git": {"commit": "abc1234"}, "time": "t", "config": {"n": 100},
                "results": {"cells": cs}}
    return {"e1": line("e1", {"mosaic": BLOCKS, "blur": SIGMAS}),
            "e1b": line("e1b", {"mosaic": E1B_BLOCKS, "blur": E1B_SIGMAS})}


def test_e1b_grid_and_registration():
    cells = e1b_cells()
    assert len(cells) == (len(E1B_BLOCKS) + len(E1B_SIGMAS)) * len(SIZES) * len(TYPES) == 112
    assert run_map.N["e1b"] == 100 and run_map.CELLS["e1b"] is e1b_cells
    assert min(E1B_BLOCKS) > max(BLOCKS) and min(E1B_SIGMAS) > max(SIGMAS)
    assert EXT["mosaic"] == BLOCKS + E1B_BLOCKS and list(EXT["blur"]) == sorted(EXT["blur"])
    # the grid's own module stays out of the attack-code fingerprint, so earlier rows stay comparable
    assert "experiments/grid_ext.py" not in run_map.ATTACK_PATHS


def test_thresholds_on_the_extended_grid_and_h3b_h4b():
    rep = _report()
    # mosaic safe from 4 x-heights (32 px at 8 px x-height), digits a step later than hex
    runs = _runs(lambda op, s, k: (4 * X_HEIGHT[s] + (8 if k == "digits" else 0)) if op == "mosaic" else 16)
    assert rep.thresholds(runs["e1"]) [(16, "hex")] is None                      # beyond E1's grid
    ext = rep.thresholds(runs["e1"], "mosaic", runs["e1b"])
    assert ext[(16, "hex")] == 32 and ext[(16, "digits")] == 40 and ext[(28, "hex")] == 64     # safe from 56: 64
    assert ext[(28, "digits")] == 64                                               # safe from 56 + 8 = 64
    beyond = rep.thresholds(_runs(lambda op, s, k: 65)["e1"], "mosaic", _runs(lambda op, s, k: 65)["e1b"])
    assert all(v is None for v in beyond.values())                                 # nothing safe: "> 64"
    ok3, ev3 = rep.h3b(runs)
    assert ok3 is not None and "extended grid" in ev3
    ok4, ev4 = rep.h4b(runs)
    assert ok4 is True and "16px 40 vs 32" in ev4
    assert rep.h3({"e1": runs["e1"]})[0] is None                                   # H3 itself stays as on E1
    assert rep.h3b({"e1": runs["e1"]})[0] is None


def test_report_renders_e1b():
    rep = _report()
    md = rep.results_md(_runs(lambda op, s, k: 32 if op == "mosaic" else 16))
    assert "## E1b: the map extended until safety appears" in md
    e1b = md.split("## E1b")[1]
    assert "| size, type | 32 | 40 | 48 | 64 | threshold (extended grid) |" in e1b
    assert "| 16px hex | . 0.50 (./.) |" in e1b
