"""E0d: both attacks on solid crops must be at chance (PLAN.md, deviation of 2026-11-24).

    python -m experiments.e0d_solid --a2-mosaic M.pt --alpha 0

The crops are the size of 100 dev samples of E0b's impossible cell (16 px digits, mosaic, one block per
four characters) with every pixel the sample's background value: nothing in them depends on the string.
"""

from __future__ import annotations

import argparse

import numpy as np

from experiments import ledger
from experiments.cells import Cell, run_a1, samples
from experiments.e0_validation import N, SEED, impossible_block
from pixelproof import metrics as M, render as R
from pixelproof.attacks.prior import Prior


class _Solid:
    """A sample whose image is solid background (same size, text and theme as the original)."""

    def __init__(self, s: R.Sample):
        self.text, self.kind = s.text, s.kind
        self._img = np.full(s.image().shape, R.THEMES[s.theme][1], np.uint8)

    def image(self) -> np.ndarray:
        return self._img


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a2-mosaic", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    a = ap.parse_args(argv)
    from pixelproof.attacks.learned import Learned
    cell = Cell("digits", "mosaic", impossible_block(), 16)
    smp = [_Solid(s) for s in samples(cell, "dev", N, SEED)]
    truths = [s.text for s in smp]
    a0 = M.score([Prior(cell.kind, SEED + i).run() for i in range(len(smp))], truths)
    a1 = run_a1(cell, smp, 32, SEED)
    a2 = M.score(Learned(a.a2_mosaic, alpha=a.alpha).run_batch([s.image() for s in smp], cell.kind, seed=SEED), truths)
    checks = {"a1": abs(a1["char_acc"] - a0["char_acc"]) <= 0.02, "a2": abs(a2["char_acc"] - a0["char_acc"]) <= 0.02}
    ledger.record("e0d_solid", {"n": N, "seed": SEED, "split": "dev", "cell": cell.key(), "a2_alpha": a.alpha},
                  {"a0": a0["char_acc"], "a1": a1["char_acc"], "a2": a2["char_acc"], "a1_fallbacks": a1["fallbacks"],
                   "checks": checks, "all_pass": all(checks.values())},
                  {"a2_mosaic_sha256": ledger.sha256_file(a.a2_mosaic)})
    print(a0["char_acc"], a1["char_acc"], a2["char_acc"], checks)


if __name__ == "__main__":
    main()
