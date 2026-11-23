"""Fix A2's decoding on dev: the prior weight alpha (beam width 10, as PLAN.md fixes).

    python -m experiments.tune_a2 --a2-mosaic M.pt --a2-blur B.pt

Dev strings only: 20 per cell over both operators, all 8 parameters, sizes 12 and 20, all four types
(128 cells). The alpha with the highest mean character accuracy is used for every held-out run.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments import ledger
from experiments.cells import Cell, samples
from experiments.grid import PARAMS
from pixelproof import metrics as M, strings as S

ALPHAS = (0.0, 0.25, 0.5, 1.0)
SEED = 21_000


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a2-mosaic", required=True)
    ap.add_argument("--a2-blur", required=True)
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args(argv)
    from pixelproof.attacks.learned import Learned, ctc_grammar_beam
    models = {"mosaic": Learned(a.a2_mosaic), "blur": Learned(a.a2_blur)}
    t0 = time.time()
    scores = {al: [] for al in ALPHAS}
    for op, params in PARAMS.items():
        for p in params:
            for size in (12, 20):
                for kind in S.TYPES:
                    cell = Cell(kind, op, p, size)
                    smp = samples(cell, "dev", a.n, SEED)
                    lps = models[op].logprobs([s.image() for s in smp])
                    for al in ALPHAS:
                        preds = [ctc_grammar_beam(lp, kind, 10, al) or [""] for lp in lps]
                        scores[al].append(M.score(preds, [s.text for s in smp])["char_acc"])
    means = {al: float(np.mean(v)) for al, v in scores.items()}
    best = max(ALPHAS, key=lambda al: (means[al], -al))
    ledger.record("dev_tune_a2", {"alphas": list(ALPHAS), "n": a.n, "cells": len(scores[ALPHAS[0]]), "split": "dev"},
                  {"mean_char_acc": {str(k): v for k, v in means.items()}, "alpha": best,
                   "wall_seconds": round(time.time() - t0)},
                  {"a2_mosaic_sha256": ledger.sha256_file(a.a2_mosaic), "a2_blur_sha256": ledger.sha256_file(a.a2_blur)})
    print(means, "->", best)


if __name__ == "__main__":
    main()
