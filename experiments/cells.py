"""Run attacks on one cell (one redaction setting) and score them against A0.

A cell = (string type, operator, parameter, font, font size, JPEG quality). Within an
experiment every cell of a type uses the same strings (so cells are paired), and string i
gets the same theme and paddings in every cell (its rng is seeded by the experiment seed
and i); the mosaic grid offset is drawn from the same rng.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from pixelproof import metrics as M, render as R, strings as S
from pixelproof.attacks.prior import Prior
from pixelproof.attacks.search import Knowledge, Search


@dataclass(frozen=True)
class Cell:
    kind: str
    op: str
    param: float
    size: int
    font_id: str = R.MAIN_FONT
    jpeg: int | None = None

    def key(self) -> str:
        q = "png" if self.jpeg is None else f"q{self.jpeg}"
        return f"{self.kind}|{self.op}|{self.param:g}|{self.size}|{self.font_id}|{q}"


def samples(cell: Cell, split: str, n: int, seed: int, offset: int = 0) -> list[R.Sample]:
    texts = S.stream(cell.kind, split, n, offset=offset)
    out = []
    for i, t in enumerate(texts):
        rng = np.random.default_rng([seed, i])
        out.append(R.draw_sample(t, cell.kind, cell.font_id, cell.size, cell.op, cell.param, cell.jpeg, rng))
    return out


def run_a1(cell: Cell, smp: list[R.Sample], beam: int, seed: int, search_fonts: tuple[str, ...] | None = None) -> dict:
    """A1 on every sample. With search_fonts (font unknown, E2a), search with each font and keep the lowest-error answer."""
    preds, fallbacks, t0 = [], 0, time.perf_counter()
    for i, s in enumerate(smp):
        img = s.image()
        if search_fonts is None:
            a = Search(Knowledge(cell.kind, cell.font_id, cell.size, cell.op, cell.param, cell.jpeg), beam=beam,
                       seed=seed + i)
            preds.append(a.run(img))
            fallbacks += a.fallbacks
        else:
            best = None
            for f in search_fonts:
                a = Search(Knowledge(cell.kind, f, cell.size, cell.op, cell.param, cell.jpeg), beam=beam, seed=seed + i)
                guesses, err = a.run_scored(img)
                fallbacks += a.fallbacks
                if guesses and (best is None or err < best[1]):
                    best = (guesses, err)
            preds.append(best[0] if best else Prior(cell.kind, seed + i).run())
    sc = M.score(preds, [s.text for s in smp])
    sc.update(fallbacks=fallbacks, seconds=time.perf_counter() - t0, top1=[p[0] if p else "" for p in preds])
    return sc


def run_a0(cell: Cell, smp: list[R.Sample], seed: int) -> dict:
    preds = [Prior(cell.kind, seed + i).run() for i in range(len(smp))]
    return M.score(preds, [s.text for s in smp])


def run_cell(args) -> dict:
    cell, split, n, seed, beam, attacks, extra = args
    smp = samples(cell, split, n, seed)
    out = {"cell": asdict(cell), "key": cell.key(), "split": split, "n": n,
           "strings_sha256": __import__("experiments.ledger", fromlist=["x"]).sha256_strings([s.text for s in smp])}
    a0 = run_a0(cell, smp, seed)
    out["a0"] = a0
    if "a1" in attacks:
        a1 = run_a1(cell, smp, beam, seed, extra.get("search_fonts"))
        out["a1"] = a1
        out["a1_verdict"] = M.cell_verdict(a1, a0, seed)
    out["x_height"] = R.x_height(cell.font_id, cell.size)
    return out
