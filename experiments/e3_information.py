"""E3: how much information each setting destroys, independent of any attack (PLAN.md, E3).

For every E1 cell (png), 50 held-out strings: at every character position, substitute each
other character of the type's alphabet (keeping the string's format: a separator is never
replaced), render with the same layout, redact with the same grid offset, and record whether
the redacted image changes at all. Characters giving the identical image form a class; the
recoverable information at a position is at most log2|alphabet| - log2|class| bits.

    python -m experiments.e3_information [--n 50] [--workers 15]
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import time

import numpy as np

from experiments import ledger
from experiments.cells import Cell, samples
from experiments.grid import e1_cells
from pixelproof import render as R, strings as S

SEED = 30_000
FORMAT_CHARS = {"digits": " ", "email": "@.", "name": " "}


def substitutable(kind: str) -> str:
    return "".join(c for c in S.alphabet(kind) if c not in FORMAT_CHARS.get(kind, ""))


def info_for_cell(args) -> dict:
    cell, n = args
    alpha = substitutable(cell.kind)
    changed, total, bits_bound, bits_max = 0, 0, 0.0, 0.0
    t0 = time.perf_counter()
    for s in samples(cell, "heldout", n, SEED):
        base = s.redaction.apply(R.render(s.text, s.font_id, s.size, s.theme, s.layout))
        for i, ch in enumerate(s.text):
            if ch not in alpha:
                continue
            same = 1  # the character itself
            for c in alpha:
                if c == ch:
                    continue
                alt = s.text[:i] + c + s.text[i + 1:]
                # the crop keeps the original size (the redaction box does not change); alt text may be wider
                img = R.render(alt, s.font_id, s.size, s.theme, s.layout, shape=base.shape)
                diff = not np.array_equal(s.redaction.apply(img), base)
                changed += diff
                total += 1
                same += not diff
            bits_max += math.log2(len(alpha))
            bits_bound += math.log2(len(alpha)) - math.log2(same)
    return {"key": cell.key(), "cell": cell.__dict__, "substitutions": total, "changed": changed,
            "share_changed": changed / total if total else None, "bits_bound": bits_bound, "bits_max": bits_max,
            "bits_share": bits_bound / bits_max if bits_max else None, "seconds": round(time.perf_counter() - t0, 1)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=15)
    a = ap.parse_args(argv)
    cells = e1_cells()
    rows = []
    with mp.Pool(a.workers) as pool:
        for r in pool.imap_unordered(info_for_cell, [(c, a.n) for c in cells]):
            rows.append(r)
            print(f'{r["key"]:42s} changed {r["share_changed"]:.4f} bits {r["bits_share"]:.3f}', flush=True)
    rows.sort(key=lambda r: r["key"])
    strings_hash = {k: ledger.sha256_strings(S.stream(k, "heldout", a.n)) for k in S.TYPES}
    ledger.record("e3_information", {"n": a.n, "seed": SEED, "split": "heldout"}, {"cells": rows},
                  {"heldout_strings_sha256": strings_hash})


if __name__ == "__main__":
    main()
