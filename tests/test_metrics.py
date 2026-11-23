import numpy as np

from pixelproof import metrics as M


def test_levenshtein_and_char_accuracy():
    assert M.levenshtein("kitten", "sitting") == 3
    assert M.levenshtein("", "abc") == 3
    assert M.char_accuracy("abcd", "abcd") == 1.0
    assert M.char_accuracy("abxd", "abcd") == 0.75
    assert M.char_accuracy("zzzzzzzz", "ab") == 0.0  # clipped


def test_wilson_reference():
    lo, hi = M.wilson(0, 200)
    assert lo == 0.0 and 0.018 < hi < 0.019
    lo, hi = M.wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3


def test_score_and_verdicts():
    truths = ["1234"] * 200
    perfect = M.score([["1234"]] * 200, truths)
    blind = M.score([["0000", "1111"]] * 200, truths)
    assert perfect["exact1"] == 200 and perfect["char_acc"] == 1.0
    assert M.cell_verdict(perfect, blind)["verdict"] == "leaky"
    assert M.cell_verdict(blind, blind)["verdict"] == "safe"
    # a small lift without exact hits is partial
    rng = np.random.default_rng(0)
    a0 = {"n": 200, "per_string": rng.uniform(0.2, 0.3, 200).tolist(), "exact5": 0}
    small = {"n": 200, "per_string": (np.array(a0["per_string"]) + 0.03).tolist(), "exact5": 0}
    assert M.cell_verdict(small, a0)["verdict"] == "partial"
    # a few exact top-5 hits above A0's rate are a leak even with no character lift
    hits = {"n": 200, "per_string": a0["per_string"], "exact5": 10}
    assert M.cell_verdict(hits, a0)["verdict"] == "leaky"


def test_combine_and_threshold():
    assert M.combine("safe", "safe") == "safe"
    assert M.combine("safe", "partial") == "partial"
    assert M.combine("partial", "leaky") == "leaky"
    assert M.threshold([4, 8, 12, 16], ["leaky", "partial", "safe", "safe"]) == 12
    assert M.threshold([4, 8, 12, 16], ["leaky", "safe", "partial", "safe"]) == 16
    assert M.threshold([4, 8], ["leaky", "partial"]) is None


def test_bootstrap_is_seeded():
    x = np.arange(50, dtype=float)
    assert M.bootstrap_mean_ci(x, 3) == M.bootstrap_mean_ci(x, 3)
    lo, hi = M.bootstrap_mean_ci(x)
    assert lo < 24.5 < hi
