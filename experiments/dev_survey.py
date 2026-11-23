"""Dev-set survey: A1's accuracy and cost across the E1 grid (n strings per cell), for tuning only.

    python -m experiments.dev_survey --n 4 --beam 32 [--name dev_survey_b32]

Recorded in the ledger as a dev experiment; held-out strings are never touched here.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time

from experiments import ledger
from experiments.cells import Cell, run_cell
from experiments.grid import e1_cells


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--name", default=None)
    ap.add_argument("--ops", default="mosaic,blur")
    a = ap.parse_args(argv)
    cells = [c for c in e1_cells() if c.op in a.ops.split(",")]
    jobs = [(c, "dev", a.n, 20_000, a.beam, ("a1",), {}) for c in cells]
    t0 = time.time()
    rows = []
    partial = ledger.ROOT / "results" / "logs" / f"{a.name or 'dev_survey'}.partial.jsonl"
    with mp.Pool(a.workers) as pool:
        for r in pool.imap_unordered(run_cell, jobs):
            rows.append({"key": r["key"], "a0": r["a0"]["char_acc"], "a1": r["a1"]["char_acc"],
                         "a1_exact1": r["a1"]["exact1"], "seconds": round(r["a1"]["seconds"], 1),
                         "fallbacks": r["a1"]["fallbacks"]})
            with open(partial, "a", encoding="utf-8") as f:
                f.write(json.dumps(rows[-1]) + "\n")
            print(f'{r["key"]:40s} a0 {r["a0"]["char_acc"]:.2f} a1 {r["a1"]["char_acc"]:.2f} '
                  f'ex {r["a1"]["exact1"]}/{a.n} {r["a1"]["seconds"]:.0f}s', flush=True)
    rows.sort(key=lambda r: r["key"])
    ledger.record(a.name or f"dev_survey_beam{a.beam}", {"n": a.n, "beam": a.beam, "split": "dev", "ops": a.ops},
                  {"cells": rows, "wall_seconds": round(time.time() - t0)})


if __name__ == "__main__":
    main()
