import numpy as np
import pytest

from pixelproof import metrics as M, render as R, strings as S
from pixelproof.attacks.prior import Prior
from pixelproof.attacks.search import Knowledge, Search, detect_offset, detect_theme


def _run(kind, op, param, size, jpeg, n, seed=11, beam=16):
    rng = np.random.default_rng(seed)
    texts = S.stream(kind, "dev", n, offset=seed)
    preds = []
    for t in texts:
        s = R.draw_sample(t, kind, "liberation_sans", size, op, param, jpeg, rng)
        preds.append(Search(Knowledge(kind, "liberation_sans", size, op, param, jpeg), beam=beam).run(s.image()))
    return preds, texts


@pytest.mark.parametrize("kind,op,param,size,jpeg", [
    ("digits", "mosaic", 4, 28, None),  # E0b's easiest cell
    ("name", "mosaic", 8, 16, None),
    ("email", "mosaic", 8, 12, 75),  # regression: with JPEG the window must be cropped at a grid line
    ("hex", "blur", 2, 16, None),
])
def test_search_recovers_easy_cells(kind, op, param, size, jpeg):
    preds, texts = _run(kind, op, param, size, jpeg, 3)
    assert M.score(preds, texts)["exact1"] == 3


def test_blank_window_ties_do_not_drop_the_truth():
    """Regression: pruning on a window every hypothesis leaves blank cut the true layout at random."""
    preds, texts = _run("digits", "mosaic", 4, 28, None, 6, seed=5)
    assert [p[0] for p in preds] == texts


def test_detectors():
    rng = np.random.default_rng(2)
    for b in (4, 7, 12):
        s = R.draw_sample("Mary Smith", "name", "liberation_sans", 20, "mosaic", b, None, rng)
        assert detect_offset(s.image(), b) == s.redaction.offset
        assert detect_theme(s.image()) == s.theme


def test_large_blocks_still_give_a_valid_guess_and_ties_are_random():
    """A block covering the whole crop leaves only the total ink: the search must still answer with a string of the
    type, and exact ties must be broken at random (Gumbel on the prior), not always the same way."""
    k = Knowledge("digits", "liberation_sans", 12, "mosaic", 64, None)
    s = R.draw_sample("4111 1111 1111 1111", "digits", "liberation_sans", 12, "mosaic", 64, None,
                      np.random.default_rng(0))
    guesses = set()
    for i in range(4):
        out = Search(k, beam=4, seed=i).run(s.image())
        assert out and all(S.grammar("digits").contains(g) for g in out)
        guesses.add(out[0])
    assert len(guesses) > 1


def test_fallback_when_nothing_fits():
    k = Knowledge("digits", "liberation_sans", 12, "mosaic", 4, None)
    a = Search(k, beam=2)
    out = a.run(np.full((19, 40), 250, np.uint8))  # far too narrow for 16 digits
    assert a.fallbacks == 1 and len(out) == 5 and all(S.grammar("digits").contains(g) for g in out)


def test_prior_attack():
    a0 = Prior("hex", seed=1)
    g = a0.run(None)
    assert len(g) == 5 and all(S.grammar("hex").contains(x) for x in g)


def test_ink_never_reaches_past_the_assumed_end():
    """The cropped lower bound assumes no glyph's ink extends more than max(4, size // 2) px past its pen end."""
    chars = "".join(sorted({c for k in S.TYPES for c in S.alphabet(k)}))
    for fid in R.FONT_FILES:
        for size in (12, 16, 20, 28):
            comp = R.Compositor(fid, size)
            for c in chars:
                m = comp.mask(c, (comp.h + 20, 80), 10, 4)
                xs = np.nonzero(m.any(axis=0))[0]
                if len(xs):
                    assert xs.max() < 10 + np.ceil(comp.pen(c)) + max(4, size // 2), (fid, size, c)


@pytest.mark.parametrize("op,param", [("mosaic", 6), ("mosaic", 13), ("blur", 2.0), ("blur", 7.0)])
def test_cropped_scoring_equals_full_width(op, param):
    rng = np.random.default_rng(3)
    text = S.stream("hex", "dev", 1)[0]
    s = R.draw_sample(text, "hex", "liberation_sans", 20, op, param, None, rng)
    a = Search(Knowledge("hex", "liberation_sans", 20, op, param, None), beam=4)
    a.run(s.image())  # sets theme, offset and target
    comp = a.comp
    masks, pens = [], []
    for k in range(4, 24, 3):
        prefix = text[:k]
        masks.append(comp.mask(prefix, s.image().shape, s.layout.left, s.layout.top))
        pens.append(comp.pen(prefix))
    masks = np.stack(masks)
    ink_end = s.layout.left + int(np.ceil(max(pens))) + max(4, 20 // 2)
    for xe in (0, 24, 60):
        assert np.allclose(a._score(masks, xe, ink_end), a._score(masks, xe, None))
