"""Synthetic secret strings (PLAN.md, "Data").

Every generator takes a numpy Generator, so a stream is reproducible from its seed.
Card-like numbers always FAIL the Luhn check: they look like card numbers but are
not valid ones. Names and emails need the public name lists (added with the data
registry); the types here need no data.
"""

from __future__ import annotations

import numpy as np

DIGITS = "0123456789"
HEX = "0123456789abcdef"

# separators are part of the format, so A0 (prior only) gets them right for free
ALPHABETS = {"digits": DIGITS, "hex": HEX}

# first digits that look like an issuer (4 Visa-like, 5 Mastercard-like, 3 Amex-like, 6 Discover-like)
_ISSUER = "3456"

# PLAN.md "Splits": three disjoint streams from separate seeds
STREAM_SEEDS = {"train": 1_000, "dev": 2_000, "heldout": 3_000}


def luhn_valid(number: str) -> bool:
    ds = [int(c) for c in number if c.isdigit()]
    total = 0
    for i, d in enumerate(reversed(ds)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def card_like(rng: np.random.Generator) -> str:
    """16 digits in groups of four, issuer-like first digit, never Luhn-valid."""
    ds = [_ISSUER[rng.integers(len(_ISSUER))]] + [DIGITS[i] for i in rng.integers(0, 10, 15)]
    raw = "".join(ds)
    if luhn_valid(raw):
        # exactly one last digit in ten makes it valid; shift it by a non-zero amount to break the checksum
        raw = raw[:-1] + str((int(raw[-1]) + 1 + int(rng.integers(9))) % 10)
    return " ".join(raw[i:i + 4] for i in range(0, 16, 4))


def hex_key(rng: np.random.Generator, n: int = 32) -> str:
    return "".join(HEX[i] for i in rng.integers(0, 16, n))


GENERATORS = {"digits": card_like, "hex": hex_key}


def stream(kind: str, split: str, n: int, offset: int = 0) -> list[str]:
    """n strings of one type from one split's stream; `offset` gives a separate sub-stream (e.g. per experiment)."""
    if split not in STREAM_SEEDS:
        raise ValueError(f"unknown split {split!r}")
    rng = np.random.default_rng([STREAM_SEEDS[split], offset, sorted(GENERATORS).index(kind)])
    gen = GENERATORS[kind]
    return [gen(rng) for _ in range(n)]
