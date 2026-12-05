"""E5: does a specialist, fine-tuned at a safe threshold, break it? (PLAN.md, E5 and the amendment of 2026-12-01)

    python -m experiments.e5_specialist plan     targets and training settings (starts nothing)
    python -m experiments.e5_specialist score --a2-mosaic M.pt --a2-blur B.pt
                                                 scores results/models/<target name>.pt and records the ledger line

Needs the final stages of E1 and E1b. Four (size, type) pairs for each operator; a pair is a target when its
threshold lies inside the extended grid. With no target there is nothing to train, and `score` records that.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from experiments import ledger
from experiments.cells import Cell, run_a0, samples
from experiments.grid import BLOCKS
from experiments.grid_ext import EXT
from pixelproof import metrics as M, render as R

PAIRS = tuple((size, kind) for size in (16, 28) for kind in ("digits", "name"))
N, OFFSET, SEED = 200, 12, 120_000
TOTAL_MINUTES, MAX_MINUTES = 480, 120
MODELS = ledger.ROOT / "results" / "models"


def star(cells: list[dict], op: str, size: int, kind: str, grid) -> float | None:
    """The smallest grid value with it and every larger one safe, or None."""
    v = {float(c["cell"]["param"]): c["verdict"] for c in cells
         if (c["cell"]["op"], c["cell"]["size"], c["cell"]["kind"]) == (op, size, kind)}
    return M.threshold([float(p) for p in grid], [v[float(p)] for p in grid])


def pairs_on_e1(e1: dict) -> list[dict]:
    """H12's four pairs, with b* on E1's own grid."""
    return [{"size": s, "kind": k, "b_star": star(e1["results"]["cells"], "mosaic", s, k, BLOCKS),
             "specialist_verdict_at_b_star": None} for s, k in PAIRS]


def targets(e1: dict, e1b: dict) -> list[dict]:
    """The pairs, per operator, whose threshold lies inside the extended grid."""
    pool = e1["results"]["cells"] + e1b["results"]["cells"]
    out = []
    for op, grid in EXT.items():
        values = [float(p) for p in grid]
        for size, kind in PAIRS:
            t = star(pool, op, size, kind, grid)
            if t is not None:
                i = values.index(t)
                out.append({"name": f"a2-e5-{op}-{size}-{kind}", "op": op, "size": size, "kind": kind, "star": t,
                            "below": values[i - 1] if i else None})
    return out


def params(t: dict) -> list[float]:
    return [p for p in (t["star"], t["below"]) if p is not None]


def fixed(t: dict) -> str:
    """train_a2's --fixed value for a target."""
    return json.dumps({"kind": t["kind"], "size": t["size"], "font_id": R.MAIN_FONT, "param": params(t), "jpeg": None})


def minutes(n_targets: int) -> int:
    return min(MAX_MINUTES, TOTAL_MINUTES // n_targets) if n_targets else 0


def score_target(t: dict, specialist, general, n: int = N, offset: int = OFFSET, seed: int = SEED) -> list[dict]:
    """A0, the general A2 and the specialist on the same fresh strings, at the threshold and the value below it
    (E8 passes its own offset and seed)."""
    rows = []
    for p in params(t):
        cell = Cell(t["kind"], t["op"], int(p) if t["op"] == "mosaic" else p, t["size"])
        smp = samples(cell, "heldout", n, seed, offset=offset)
        texts, images = [s.text for s in smp], [s.image() for s in smp]
        a0 = run_a0(cell, smp, seed)
        row = {"param": p, "strings_sha256": ledger.sha256_strings(texts), "a0": a0}
        for name, model in (("general", general), ("specialist", specialist)):
            sc = M.score(model.run_batch(images, t["kind"], seed=seed), texts)
            row[name] = {**sc, **M.cell_verdict(sc, a0)}
        rows.append(row)
    return rows


def results(e1: dict, e1b: dict, score) -> dict:
    """`score(target)` gives a target's rows; the first row is the one at its threshold."""
    pairs = pairs_on_e1(e1)
    scored = []
    for t in targets(e1, e1b):
        rows = score(t)
        scored.append({**t, "rows": rows, "specialist_verdict": rows[0]["specialist"]["verdict"]})
    for p in pairs:
        if p["b_star"] is None:
            continue
        match = [t for t in scored if (t["op"], t["size"], t["kind"], t["star"]) ==
                 ("mosaic", p["size"], p["kind"], p["b_star"])]
        if not match:
            raise ValueError(f"H12's pair {p} has no specialist at its E1 threshold")
        p["specialist_verdict_at_b_star"] = match[0]["specialist_verdict"]
    return {"pairs": pairs, "targets": scored}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sc = sub.add_parser("score")
    sc.add_argument("--a2-mosaic", required=True)
    sc.add_argument("--a2-blur", required=True)
    a = ap.parse_args(argv)
    last = {line["experiment"]: line for line in ledger.read()}
    if "e1" not in last or "e1b" not in last:
        sys.exit("E1 and E1b need ledger lines first (run their final stages)")
    e1, e1b = last["e1"], last["e1b"]
    todo = targets(e1, e1b)
    if a.cmd == "plan":
        print(f"{len(todo)} targets, {minutes(len(todo))} minutes each")
        for t in todo:
            print(f"{t['name']}: op {t['op']}, --fixed '{fixed(t)}'")
        return
    paths = {t["name"]: MODELS / f"{t['name']}.pt" for t in todo}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        sys.exit("specialists not trained yet: " + ", ".join(missing))
    general = {"mosaic": Path(a.a2_mosaic), "blur": Path(a.a2_blur)}
    used = {op: general[op] for op in sorted({t["op"] for t in todo})}
    for op, path in used.items():  # the same general checkpoints as the maps
        if ledger.sha256_file(path) != e1["data"][f"a2_{op}_sha256"]:
            sys.exit(f"{path} is not the {op} model E1 used")

    def score(t):
        from pixelproof.attacks.learned import Learned
        return score_target(t, Learned(paths[t["name"]], alpha=0.0), Learned(used[t["op"]], alpha=0.0))

    res = results(e1, e1b, score)
    ledger.record("e5_specialist", {"n": N, "offset": OFFSET, "seed": SEED, "alpha": 0.0, "split": "heldout",
                                    "minutes_per_target": minutes(len(todo))}, res,
                  {"e1_commit": e1["git"]["commit"], "e1b_commit": e1b["git"]["commit"],
                   "specialists_sha256": {k: ledger.sha256_file(p) for k, p in paths.items()},
                   "general_sha256": {op: ledger.sha256_file(p) for op, p in used.items()}})
    print(f"{len(todo)} targets scored; specialist verdicts: {[t['specialist_verdict'] for t in res['targets']]}")


if __name__ == "__main__":
    main()
