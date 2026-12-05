"""E8: does a specialist break the extended blur thresholds? (PLAN.md, amendment of 2026-12-05)

    python -m experiments.e8_specialist plan     targets and training settings (starts nothing)
    python -m experiments.e8_specialist score --a2-blur B.pt
                                                 scores results/models/<target name>.pt and records the ledger line

Every (size, type) row of the extended blur grid whose threshold lies inside it is a target. Training and
scoring are E5's (experiments.e5_specialist), with E8's own fresh held-out strings.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from experiments import e5_specialist as E5, ledger
from experiments.grid import SIZES, TYPES
from experiments.grid_ext import EXT

OP = "blur"
N, OFFSET, SEED = 200, 13, 130_000
MINUTES = 120
MODELS = E5.MODELS


def targets(e1: dict, e1b: dict) -> list[dict]:
    """All (size, type) rows of the extended blur grid with a threshold inside it."""
    pool = e1["results"]["cells"] + e1b["results"]["cells"]
    values = [float(p) for p in EXT[OP]]
    out = []
    for size in SIZES:
        for kind in TYPES:
            t = E5.star(pool, OP, size, kind, EXT[OP])
            if t is not None:
                i = values.index(t)
                out.append({"name": f"a2-e8-{OP}-{size}-{kind}", "op": OP, "size": size, "kind": kind, "star": t,
                            "below": values[i - 1] if i else None})
    return out


def results(e1: dict, e1b: dict, score) -> dict:
    """`score(target)` gives a target's rows; the first row is the one at its threshold."""
    scored = []
    for t in targets(e1, e1b):
        rows = score(t)
        scored.append({**t, "rows": rows, "general_verdict": rows[0]["general"]["verdict"],
                       "specialist_verdict": rows[0]["specialist"]["verdict"]})
    return {"targets": scored}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("score").add_argument("--a2-blur", required=True)
    a = ap.parse_args(argv)
    last = {line["experiment"]: line for line in ledger.read()}
    if "e1" not in last or "e1b" not in last:
        sys.exit("E1 and E1b need ledger lines first (run their final stages)")
    e1, e1b = last["e1"], last["e1b"]
    todo = targets(e1, e1b)
    if a.cmd == "plan":
        print(f"{len(todo)} targets, {MINUTES} minutes each")
        for t in todo:
            print(f"{t['name']}: --fixed '{E5.fixed(t)}'")
        return
    paths = {t["name"]: MODELS / f"{t['name']}.pt" for t in todo}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        sys.exit("specialists not trained yet: " + ", ".join(missing))
    general = Path(a.a2_blur)
    if ledger.sha256_file(general) != e1["data"]["a2_blur_sha256"]:
        sys.exit(f"{general} is not the blur model E1 used")

    def score(t):
        from pixelproof.attacks.learned import Learned
        return E5.score_target(t, Learned(paths[t["name"]], alpha=0.0), Learned(general, alpha=0.0),
                               n=N, offset=OFFSET, seed=SEED)

    res = results(e1, e1b, score)
    ledger.record("e8_specialist", {"n": N, "offset": OFFSET, "seed": SEED, "alpha": 0.0, "split": "heldout",
                                    "minutes_per_target": MINUTES}, res,
                  {"e1_commit": e1["git"]["commit"], "e1b_commit": e1b["git"]["commit"],
                   "specialists_sha256": {k: ledger.sha256_file(p) for k, p in paths.items()},
                   "general_sha256": {OP: ledger.sha256_file(general)}})
    print(f"{len(todo)} targets scored; specialist verdicts: {[t['specialist_verdict'] for t in res['targets']]}")


if __name__ == "__main__":
    main()
