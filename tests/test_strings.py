import re

import numpy as np
import pytest

from pixelproof import strings


def test_luhn_reference_values():
    assert strings.luhn_valid("4539 1488 0343 6467")  # a published Luhn-valid test number
    assert strings.luhn_valid("79927398713")  # the textbook example
    assert not strings.luhn_valid("79927398710")


def test_card_like_format_and_never_luhn_valid():
    rng = np.random.default_rng(0)
    for _ in range(10_000):
        s = strings.card_like(rng)
        assert re.fullmatch(r"[3-6]\d{3} \d{4} \d{4} \d{4}", s)
        assert not strings.luhn_valid(s)


def test_card_like_breaks_a_valid_draw():
    """The repair branch: a draw that happens to be Luhn-valid must come out invalid with only its last digit changed."""
    class Fixed:
        def __init__(self):
            self.calls = 0

        def integers(self, *a):
            self.calls += 1
            if self.calls == 1:
                return 1  # issuer "4"
            if self.calls == 2:
                return np.array([int(c) for c in "539148803436467"])  # 4539148803436467 is valid
            return 0
    s = strings.card_like(Fixed())
    assert not strings.luhn_valid(s) and s.replace(" ", "")[:15] == "453914880343646"


def test_hex_key():
    s = strings.hex_key(np.random.default_rng(1))
    assert re.fullmatch(r"[0-9a-f]{32}", s)


def test_streams_reproducible_and_disjoint():
    for kind in strings.GENERATORS:
        a = strings.stream(kind, "heldout", 500)
        assert a == strings.stream(kind, "heldout", 500)
        assert not set(a) & set(strings.stream(kind, "dev", 2000))
        assert not set(a) & set(strings.stream(kind, "train", 2000))
        assert a != strings.stream(kind, "heldout", 500, offset=1)
        assert {strings.split_of(kind, x) for x in a} == {"heldout"}


def test_split_buckets_cover_and_partition():
    allb = [b for bs in strings.SPLIT_BUCKETS.values() for b in bs]
    assert sorted(allb) == list(range(10))


def test_unknown_split():
    with pytest.raises(ValueError):
        strings.stream("digits", "test", 1)
