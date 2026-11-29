"""E1b's grid (PLAN.md, amendment 2026-11-29 (2)): E1 extended until safety appears.

Kept apart from experiments/grid.py, which is part of the attack-code fingerprint (run_map.ATTACK_PATHS): rows
computed before and after E1b was added stay comparable. A cell carries its own parameters, so the attack does
not depend on these lists.
"""

from __future__ import annotations

from experiments.cells import Cell
from experiments.grid import BLOCKS, SIGMAS, SIZES, TYPES

E1B_BLOCKS = (32, 40, 48, 64)
E1B_SIGMAS = (16, 24, 32)
E1B_PARAMS = {"mosaic": E1B_BLOCKS, "blur": E1B_SIGMAS}
EXT = {"mosaic": BLOCKS + E1B_BLOCKS, "blur": SIGMAS + E1B_SIGMAS}  # the extended grid (union)


def e1b_cells() -> list[Cell]:
    return [Cell(t, op, p, size) for op, ps in E1B_PARAMS.items() for p in ps for size in SIZES for t in TYPES]
