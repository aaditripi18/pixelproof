"""A0: ignores the image and draws from the type's generator. Its score is the chance level of a cell."""

from __future__ import annotations

import numpy as np

from .. import strings


class Prior:
    def __init__(self, kind: str, seed: int = 0):
        self.kind = kind
        self.rng = np.random.default_rng([seed, 7])

    def run(self, img=None, top: int = 5) -> list[str]:
        gen = strings.GENERATORS[self.kind]
        return [gen(self.rng) for _ in range(top)]
