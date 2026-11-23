"""Synthetic secret strings (PLAN.md, "Data") and the grammar each type is drawn from.

Every generator takes a numpy Generator, so a stream is reproducible from its seed.
Card-like numbers always FAIL the Luhn check. Names and emails are random
combinations from the US Census 1990 name lists (public domain), weighted by
frequency; emails use only the reserved example.com/.org/.net domains (RFC 2606).

The same grammar the generator samples from is what the attacks know (Kerckhoffs):
`Grammar.next(state)` gives the allowed next characters with their prior
log-probabilities, so the search attack (A1) is a dictionary attack exactly as
strong as the public lists allow.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

import numpy as np

DIGITS = "0123456789"
HEX = "0123456789abcdef"
LOWER = "abcdefghijklmnopqrstuvwxyz"
DOMAINS = ("example.com", "example.org", "example.net")
EMAIL_SEPS = (".", "_", "")

# first digits that look like an issuer (3 Amex-like, 4 Visa-like, 5 Mastercard-like, 6 Discover-like)
_ISSUER = "3456"

# PLAN.md "Splits": three streams from separate seeds, made disjoint by construction: a string belongs to the
# split its SHA-256 bucket (0-9) names, and each stream rejects strings of other buckets. Frequent names
# ("James Smith") would otherwise occur in every split.
STREAM_SEEDS = {"train": 1_000, "dev": 2_000, "heldout": 3_000}
SPLIT_BUCKETS = {"heldout": (0, 1), "dev": (2, 3), "train": (4, 5, 6, 7, 8, 9)}
TYPES = ("digits", "hex", "email", "name")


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


# ---------------------------------------------------------------- grammar

@dataclass
class _Node:
    children: dict = field(default_factory=dict)
    weight: float = 0.0  # total weight of the words through this node
    end: float = 0.0  # weight of the words ending here


class Choice:
    """A weighted set of words (a trie). The empty word is allowed if it has a weight."""

    def __init__(self, words: dict[str, float]):
        self.root = _Node()
        self.words = dict(words)
        for w, p in words.items():
            if p <= 0:
                raise ValueError("weights must be positive")
            n = self.root
            n.weight += p
            for c in w:
                n = n.children.setdefault(c, _Node())
                n.weight += p
            n.end += p
        self._keys = list(self.words)
        p = np.array([self.words[k] for k in self._keys])
        self._p = p / p.sum()

    def sample(self, rng: np.random.Generator) -> str:
        return self._keys[rng.choice(len(self._keys), p=self._p)]


class Grammar:
    """A sequence of Choice slots; strings are one word from each slot, concatenated.

    A prefix can be parsed more than one way (an empty email separator lets "johna" be
    a longer first name or "john" + a surname starting with "a"), so a state is a tuple
    of paths (log prior of the prefix along that path, slot index, trie node).
    `next(state)` gives {char: (conditional log prior, new state)}; `final(state)` the
    conditional log prior of ending here (None if the string cannot end).
    """

    def __init__(self, slots: list[Choice]):
        self.slots = slots

    def start(self):
        return ((0.0, 0, self.slots[0].root),)

    def sample(self, rng: np.random.Generator) -> str:
        return "".join(s.sample(rng) for s in self.slots)

    def _closure(self, lw, i, node):
        """Every (log weight, slot, node) reachable from a path by ending slots (epsilon moves)."""
        out = [(lw, i, node)]
        if node.end > 0 and i + 1 < len(self.slots):
            out += self._closure(lw + math.log(node.end / node.weight), i + 1, self.slots[i + 1].root)
        return out

    @staticmethod
    def _total(paths) -> float:
        return float(np.logaddexp.reduce([p[0] for p in paths]))

    def next(self, state) -> dict:
        total = self._total(state)
        grow: dict = {}
        for path in state:
            for lw, i, node in self._closure(*path):
                for c, child in node.children.items():
                    grow.setdefault(c, []).append((lw + math.log(child.weight / node.weight), i, child))
        return {c: (self._total(paths) - total, tuple(paths)) for c, paths in grow.items()}

    def final(self, state):
        ends = [lw + math.log(node.end / node.weight)
                for path in state for lw, i, node in self._closure(*path)
                if i == len(self.slots) - 1 and node.end > 0]
        return float(np.logaddexp.reduce(ends)) - self._total(state) if ends else None

    def contains(self, s: str) -> bool:
        st = self.start()
        for c in s:
            nxt = self.next(st)
            if c not in nxt:
                return False
            st = nxt[c][1]
        return self.final(st) is not None


def _read_names(name: str) -> dict[str, float]:
    text = resources.files("pixelproof").joinpath("names", name).read_text(encoding="ascii")
    return {n: float(w) for n, w in (line.split("\t") for line in text.splitlines())}


@lru_cache(maxsize=None)
def grammar(kind: str) -> Grammar:
    if kind == "digits":
        d = Choice({c: 1.0 for c in DIGITS})
        sp = Choice({" ": 1.0})
        return Grammar([Choice({c: 1.0 for c in _ISSUER})] + [d] * 3 + ([sp] + [d] * 4) * 3)
    if kind == "hex":
        return Grammar([Choice({c: 1.0 for c in HEX})] * 32)
    first, last = _read_names("first.tsv"), _read_names("last.tsv")
    if kind == "name":
        return Grammar([Choice(first), Choice({" ": 1.0}), Choice(last)])
    if kind == "email":
        two = {f"{i:02d}": 0.5 / 100 for i in range(100)}
        return Grammar([Choice({k.lower(): v for k, v in first.items()}),
                        Choice({s: 1.0 for s in EMAIL_SEPS}),
                        Choice({k.lower(): v for k, v in last.items()}),
                        Choice({"": 0.5, **two}),
                        Choice({"@": 1.0}),
                        Choice({d: 1.0 for d in DOMAINS})])
    raise ValueError(f"unknown type {kind!r}")


def alphabet(kind: str) -> str:
    """Every character a string of this type can contain."""
    g = grammar(kind)
    return "".join(sorted({c for s in g.slots for w in s.words for c in w}))


# ---------------------------------------------------------------- generators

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


def name(rng: np.random.Generator) -> str:
    return grammar("name").sample(rng)


def email(rng: np.random.Generator) -> str:
    return grammar("email").sample(rng)


GENERATORS = {"digits": card_like, "hex": hex_key, "email": email, "name": name}


def bucket(kind: str, s: str) -> int:
    return hashlib.sha256(f"{kind}	{s}".encode("utf-8")).digest()[0] % 10


def split_of(kind: str, s: str) -> str:
    b = bucket(kind, s)
    return next(name for name, bs in SPLIT_BUCKETS.items() if b in bs)


def draw(kind: str, split: str, rng: np.random.Generator) -> str:
    """One string of this split: the generator's distribution restricted to the split's buckets."""
    gen = GENERATORS[kind]
    allowed = SPLIT_BUCKETS[split]
    while True:
        s = gen(rng)
        if bucket(kind, s) in allowed:
            return s


def stream(kind: str, split: str, n: int, offset: int = 0) -> list[str]:
    """n strings of one type from one split's stream; `offset` gives a separate sub-stream (e.g. per experiment)."""
    if split not in STREAM_SEEDS:
        raise ValueError(f"unknown split {split!r}")
    rng = np.random.default_rng([STREAM_SEEDS[split], offset, TYPES.index(kind)])
    return [draw(kind, split, rng) for _ in range(n)]
