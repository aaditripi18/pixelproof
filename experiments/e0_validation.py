"""E0: validation on dev data only (PLAN.md E0).

    python -m experiments.e0_validation --a2-mosaic M.pt --a2-blur B.pt --alpha A

(a) operators and generators: mosaic of a constant image is constant, mosaic(1) and blur(0) are identities,
    the generators' formats hold and no card-like number passes the Luhn check, over 10,000 draws per type.
(b) attack sanity: at the easiest cell (mosaic 4 px, 28 px font, png, digits) A1 and A2 must each reach
    character accuracy >= 0.95; at the cell built to be impossible (one mosaic block as tall as the tallest
    possible crop and as wide as four characters, 16 px font, digits) both must be within 0.02 of A0.
(c) reproduction, descriptive: A2 at Garske and Noack's setting (8 x 8 blocks, a 22 pt font at 96 dpi =
    29 px, png), next to their reported label error rate under 50%.
"""

from __future__ import annotations

import argparse
import math
import re

import numpy as np

from experiments import ledger
from experiments.cells import Cell, run_a0, run_a1, samples
from pixelproof import metrics as M, ops, render as R, strings as S

SEED = 50_000
N = 100
FORMATS = {"digits": r"[3-6]\d{3} \d{4} \d{4} \d{4}", "hex": r"[0-9a-f]{32}",
           "email": r"[a-z]+[._]?[a-z]+(\d\d)?@example\.(com|org|net)", "name": r"[A-Z][a-z]+ [A-Z][a-z]+"}


def part_a() -> dict:
    rng = np.random.default_rng(SEED)
    img = rng.integers(0, 256, (31, 77), dtype=np.uint8)
    const = np.full((31, 77), 141, np.uint8)
    checks = {
        "mosaic_constant": all(np.array_equal(ops.mosaic(const, b, (b - 1, 0)), const) for b in range(1, 30)),
        "mosaic_1_identity": bool(np.array_equal(ops.mosaic(img, 1), img)),
        "blur_0_identity": bool(np.array_equal(ops.blur(img, 0), img)),
    }
    for kind in S.TYPES:
        draws = S.stream(kind, "dev", 10_000, offset=77)
        checks[f"format_{kind}"] = all(re.fullmatch(FORMATS[kind], d) for d in draws)
        if kind == "digits":
            checks["luhn_all_fail"] = not any(S.luhn_valid(d) for d in draws)
    return {"checks": checks, "all_pass": all(checks.values())}


def impossible_block(size: int = 16) -> int:
    f = R.font(R.MAIN_FONT, size)
    asc, desc = f.getmetrics()
    tallest = asc + desc + 16  # paddings of up to 8 px above and below
    return max(tallest, math.ceil(4 * f.getlength("0")))


def _cell_scores(cell: Cell, model, beam_a1: int = 32) -> dict:
    smp = samples(cell, "dev", N, SEED)
    a0 = run_a0(cell, smp, SEED)
    a1 = run_a1(cell, smp, beam_a1, SEED)
    preds = model.run_batch([s.image() for s in smp], cell.kind, seed=SEED)
    a2 = M.score(preds, [s.text for s in smp])
    return {k: {"char_acc": v["char_acc"], "exact1": v["exact1"], "n": v["n"]} for k, v in
            (("a0", a0), ("a1", a1), ("a2", a2))}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a2-mosaic", required=True)
    ap.add_argument("--a2-blur", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    a = ap.parse_args(argv)
    from pixelproof.attacks.learned import Learned
    m = Learned(a.a2_mosaic, alpha=a.alpha)
    easy = _cell_scores(Cell("digits", "mosaic", 4, 28), m)
    b = impossible_block()
    hard = _cell_scores(Cell("digits", "mosaic", b, 16), m)
    garske = _cell_scores(Cell("name", "mosaic", 8, 29), m)
    b_ok = {"easy_a1": easy["a1"]["char_acc"] >= 0.95, "easy_a2": easy["a2"]["char_acc"] >= 0.95,
            "impossible_a1": abs(hard["a1"]["char_acc"] - hard["a0"]["char_acc"]) <= 0.02,
            "impossible_a2": abs(hard["a2"]["char_acc"] - hard["a0"]["char_acc"]) <= 0.02}
    res = {"a": part_a(), "b": {"easy": easy, "impossible": hard, "impossible_block": b, "checks": b_ok,
                                "all_pass": all(b_ok.values())},
           "c": {"setting": "mosaic 8 px, 29 px font (22 pt at 96 dpi), png, names", "a2": garske["a2"],
                 "a2_label_error_rate": 1 - garske["a2"]["char_acc"], "garske_noack_2022": "label error rate < 50%"}}
    ledger.record("e0_validation", {"n": N, "seed": SEED, "split": "dev", "a2_alpha": a.alpha}, res,
                  {"a2_mosaic_sha256": ledger.sha256_file(a.a2_mosaic)})
    print(res["a"]["all_pass"], b_ok, res["c"]["a2_label_error_rate"])


if __name__ == "__main__":
    main()
