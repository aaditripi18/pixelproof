"""E7 (real tools' defaults on the map) and H13's rule, on a synthetic E1 ledger line."""

import importlib.util
import re
from pathlib import Path

import pytest

from experiments import e7_tools as E
from experiments.grid import SIZES, TYPES
from experiments.grid_ext import EXT

ROOT = Path(__file__).resolve().parents[1]


def _report():
    spec = importlib.util.spec_from_file_location("report_e7", ROOT / "scripts" / "report.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _maps(verdict_of):
    """Synthetic E1 and E1b ledger lines over the extended grid."""
    cells = []
    for op, grid in EXT.items():
        for p in grid:
            for s in SIZES:
                for k in TYPES:
                    cells.append({"cell": {"kind": k, "op": op, "param": float(p), "size": s},
                                  "verdict": verdict_of(op, p, s, k), "a0": {"char_acc": 0.2},
                                  "a1": {"char_acc": 0.5}, "a2": {"char_acc": 0.4}})
    small = {"mosaic": 24, "blur": 12}
    e1 = [c for c in cells if c["cell"]["param"] <= small[c["cell"]["op"]]]
    e1b = [c for c in cells if c["cell"]["param"] > small[c["cell"]["op"]]]
    line = lambda name, cs: {"experiment": name, "git": {"commit": "abc1234"}, "time": "t", "results": {"cells": cs}}
    return line("e1", e1), line("e1b", e1b)


def test_every_default_is_cited_at_a_pinned_commit():
    for d in E.TOOLS:
        assert re.search(r"@ [0-9a-f]{40}, \S+:\d", d.source), d
        if d.mapped():
            assert d.op in ("mosaic", "blur") and d.value > 0 and not d.reason
        else:
            assert d.reason
    assert sum(d.mapped() for d in E.TOOLS) == 5


def test_lookup_is_never_optimistic():
    assert E.grid_value("mosaic", 16) == 16 and E.grid_value("blur", 1.5) == 1.5
    assert E.grid_value("blur", 30) == 24                   # between grid values: the weaker neighbour
    assert E.grid_value("blur", 99) == max(EXT["blur"])     # above the grid: the largest value's verdict
    assert E.grid_value("mosaic", 18) == 16                 # between: the weaker neighbour
    with pytest.raises(ValueError):
        E.grid_value("mosaic", 2)                           # below: no grid value is as weak


def test_e7_and_h13_on_a_synthetic_map():
    # blocks of 12 px and more are safe, smaller ones leaky; blur sigma 3 and more safe
    res = E.run(*_maps(lambda op, p, s, k: "safe" if (p >= 12 if op == "mosaic" else p >= 3) else "leaky"))
    got = {(t["tool"], t["feature"]): t.get("summary") for t in res["tools"]}
    assert got[("GIMP 3 (GEGL)", "Pixelize")] == "safe"            # 16
    assert got[("GIMP 3 (GEGL)", "Gaussian Blur")] == "leaky"      # 1.5
    assert got[("Shutter", "Pixelize")] == "leaky"                 # 10
    assert got[("ShareX (new editor)", "Blur")] == "safe"          # 30 -> 24
    assert got[("Flameshot", "Pixelate")] is None
    rep = _report()
    ok, ev = rep.h13({"e7_tools": {"results": res, "git": {"commit": "x"}}})
    assert ok is True and "Shutter Pixelize (mosaic 10, looked up at 10): leaky" in ev
    all_safe = E.run(*_maps(lambda *a: "safe"))
    assert rep.h13({"e7_tools": {"results": all_safe, "git": {"commit": "x"}}})[0] is False
    assert rep.h13({})[0] is None


def test_report_renders_e7():
    runs = {"e7_tools": {"experiment": "e7_tools", "git": {"commit": "abc1234"}, "time": "t",
                         "results": E.run(*_maps(lambda *a: "partial"))}}
    rep = _report()
    md = rep.results_md(runs)
    assert "## E7: default settings of real tools" in md and "| Flameshot | Pixelate |" in md
    assert len(rep.site_data(runs)["tools"]) == len(E.TOOLS)
