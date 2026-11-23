"""The pre-registered grids (PLAN.md, "Experiments")."""

from __future__ import annotations

from pixelproof import render as R
from experiments.cells import Cell

BLOCKS = (4, 6, 8, 10, 12, 16, 20, 24)
SIGMAS = (1, 1.5, 2, 3, 4, 6, 8, 12)
SIZES = (12, 16, 20, 28)
TYPES = ("digits", "hex", "email", "name")
JPEGS = (95, 85, 75, 50, 30)
PARAMS = {"mosaic": BLOCKS, "blur": SIGMAS}


def e1_cells() -> list[Cell]:
    return [Cell(t, op, p, size) for op, ps in PARAMS.items() for p in ps for size in SIZES for t in TYPES]


def e2a_cells() -> list[Cell]:
    return [Cell(t, op, p, 16, font_id=f) for f in R.FONT_FILES for op, ps in PARAMS.items() for p in ps
            for t in ("digits", "hex")]


def e2b_cells() -> list[Cell]:
    return [Cell(t, op, p, 16, jpeg=q) for q in JPEGS for op, ps in PARAMS.items() for p in ps for t in TYPES]
