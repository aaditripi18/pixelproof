"""E1, E2a, E2b: the safety map on held-out strings (PLAN.md).

    python -m experiments.run_map e1  --a2-mosaic M.pt --a2-blur B.pt --alpha 0.5 [--workers 15]
    python -m experiments.run_map e2a ...      (8 fonts; A1 does not know the font: it tries each dev font)
    python -m experiments.run_map e2b ...      (JPEG 95..30)

Every cell of a type uses the same held-out strings (E1: 200, E2a/E2b: the first 100 of those), each string
with the same theme and paddings in every cell. A0 and A1 run in a process pool, A2 in batches in this
process. Per-string character accuracies are recorded, so every verdict can be recomputed from the ledger.
Progress goes to results/logs/<exp>.partial.jsonl (one line per finished cell, resumable).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from dataclasses import asdict

from experiments import ledger
from experiments.cells import Cell, run_a0, run_a1, samples
from experiments.grid import e1_cells, e2a_cells, e2b_cells
from pixelproof import metrics as M, render as R, strings as S

SEED = {"e1": 10_000, "e2a": 10_000, "e2b": 10_000}  # the same layouts per string across the three maps
N = {"e1": 200, "e2a": 100, "e2b": 100}
CELLS = {"e1": e1_cells, "e2a": e2a_cells, "e2b": e2b_cells}
BEAM = 32


def a1_job(args):
    exp, cell = args
    smp = samples(cell, "heldout", N[exp], SEED[exp])
    fonts = R.DEV_FONTS if exp == "e2a" else None
    a0 = run_a0(cell, smp, SEED[exp])
    a1 = run_a1(cell, smp, BEAM, SEED[exp], fonts)
    return cell, a0, a1


def _brief(s: dict) -> dict:
    return {k: s[k] for k in ("n", "char_acc", "exact1", "exact5", "per_string") if k in s} | (
        {"fallbacks": s["fallbacks"], "seconds": round(s["seconds"], 1)} if "fallbacks" in s else {})


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=tuple(CELLS))
    ap.add_argument("--a2-mosaic", required=True)
    ap.add_argument("--a2-blur", required=True)
    ap.add_argument("--alpha", type=float, required=True, help="A2's prior weight, fixed on dev (tune_a2)")
    ap.add_argument("--workers", type=int, default=15)
    a = ap.parse_args(argv)
    from pixelproof.attacks.learned import Learned
    a2 = {"mosaic": Learned(a.a2_mosaic, alpha=a.alpha), "blur": Learned(a.a2_blur, alpha=a.alpha)}
    partial = ledger.ROOT / "results" / "logs" / f"{a.exp}.partial.jsonl"
    done = {}
    if partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["key"]] = r
    cells = [c for c in CELLS[a.exp]() if c.key() not in done]
    t0 = time.time()
    print(f"{a.exp}: {len(done)} cells done, {len(cells)} to run", flush=True)
    with mp.Pool(a.workers) as pool:
        for cell, a0, a1 in pool.imap_unordered(a1_job, [(a.exp, c) for c in cells]):
            smp = samples(cell, "heldout", N[a.exp], SEED[a.exp])
            model = a2[cell.op]
            before = model.fallbacks
            preds = model.run_batch([s.image() for s in smp], cell.kind, seed=SEED[a.exp])
            s2 = M.score(preds, [s.text for s in smp])
            s2["fallbacks"], s2["seconds"] = model.fallbacks - before, 0.0
            v1, v2 = M.cell_verdict(a1, a0), M.cell_verdict(s2, a0)
            row = {"key": cell.key(), "cell": asdict(cell), "x_height": R.x_height(cell.font_id, cell.size),
                   "strings_sha256": ledger.sha256_strings([s.text for s in smp]),
                   "a0": _brief(a0), "a1": _brief(a1), "a2": _brief(s2), "a1_verdict": v1, "a2_verdict": v2,
                   "verdict": M.combine(v1["verdict"], v2["verdict"])}
            with open(partial, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            done[row["key"]] = row
            print(f'{row["key"]:44s} a0 {a0["char_acc"]:.2f} a1 {a1["char_acc"]:.2f} a2 {s2["char_acc"]:.2f} '
                  f'{row["verdict"]}', flush=True)
    rows = [done[c.key()] for c in CELLS[a.exp]()]
    data = {"heldout_strings_sha256": {k: ledger.sha256_strings(S.stream(k, "heldout", N[a.exp])) for k in S.TYPES},
            "a2_mosaic_sha256": ledger.sha256_file(a.a2_mosaic), "a2_blur_sha256": ledger.sha256_file(a.a2_blur)}
    ledger.record(a.exp, {"n": N[a.exp], "seed": SEED[a.exp], "a1_beam": BEAM, "a2_alpha": a.alpha,
                          "a2_beam": a2["mosaic"].beam, "split": "heldout"},
                  {"cells": rows, "wall_seconds": round(time.time() - t0)}, data)


if __name__ == "__main__":
    main()
