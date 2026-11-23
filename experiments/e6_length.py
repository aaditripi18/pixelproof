"""E6: does the redaction box's width give the secret's length away? (PLAN.md E6; H11)

    python -m experiments.e6_length

For `email` and `name` secrets at the end of a form line, at each font size: boxes drawn tight to the
text (the control) and pixelproof's boxes (grown, then padded to the width quantum). An attacker who knows
the font size (the box height shows it) predicts the length as the one whose mean box width, fitted on dev
documents, is nearest. Accuracy = exact length right, on held-out documents.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments import ledger
from experiments.e4_corpus import image_doc
from pixelproof import redact as X, strings as S

SIZES = (12, 16, 20, 28)
KINDS = ("email", "name")
SEED = 60_000


def widths(kind: str, size: int, split: str, n: int, offset: int) -> list[tuple[int, int, int]]:
    """(length, tight width, pixelproof width) per document."""
    out = []
    for i, s in enumerate(S.stream(kind, split, n, offset=offset)):
        d = image_doc(kind, s, size, np.random.default_rng([SEED, SIZES.index(size), i]), theme="light")
        used = X.place(d.rgb, [d.box])[0]
        out.append((len(s), d.box.w, used.w))
    return out


def fit(rows: list[tuple[int, int, int]], col: int) -> dict[int, float]:
    by: dict[int, list[int]] = {}
    for r in rows:
        by.setdefault(r[0], []).append(r[col])
    return {L: float(np.mean(ws)) for L, ws in by.items()}


def predict(means: dict[int, float], w: float) -> int:
    return min(means, key=lambda L: (abs(means[L] - w), L))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dev", type=int, default=400)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args(argv)
    t0 = time.time()
    res, hashes = {}, {}
    for kind in KINDS:
        res[kind] = {}
        for size in SIZES:
            dev = widths(kind, size, "dev", a.n_dev, offset=6)
            held = widths(kind, size, "heldout", a.n, offset=6)
            cell = {}
            for name, col in (("tight", 1), ("pixelproof", 2)):
                means = fit(dev, col)
                err = np.array([abs(predict(means, r[col]) - r[0]) for r in held])
                cell[name] = float((err == 0).mean())
                cell[name + "_within1"] = float((err <= 1).mean())
                cell[name + "_mae"] = float(err.mean())
            cell["distinct_widths_pixelproof"] = len({r[2] for r in held})
            res[kind][str(size)] = cell
        hashes[kind] = ledger.sha256_strings(S.stream(kind, "heldout", a.n, offset=6))
        res[kind]["pooled"] = {m: float(np.mean([res[kind][str(s)][m] for s in SIZES]))
                               for m in ("tight", "pixelproof", "tight_within1", "pixelproof_within1", "tight_mae",
                                         "pixelproof_mae")}
    ledger.record("e6_length", {"n_dev": a.n_dev, "n": a.n, "sizes": list(SIZES), "seed": SEED, "offset": 6},
                  {"accuracy": res, "wall_seconds": round(time.time() - t0)}, {"heldout_strings_sha256": hashes})
    print({k: v["pooled"] for k, v in res.items()})


if __name__ == "__main__":
    main()
