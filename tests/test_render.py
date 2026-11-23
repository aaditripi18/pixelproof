import numpy as np
import pytest

from pixelproof import render as R, strings as S


def test_every_font_renders_and_heldout_fonts_are_separate():
    assert set(R.DEV_FONTS) | set(R.HELDOUT_FONTS) == set(R.FONT_FILES)
    assert not set(R.DEV_FONTS) & set(R.HELDOUT_FONTS)
    for fid in R.FONT_FILES:
        img = R.render("Ag 0123", fid, 16)
        assert img.dtype == np.uint8 and img.min() < 100 and img.max() == 250


def test_crop_size_and_layout():
    lay = R.Layout(3, 5, 7, 2)
    img = R.render("4532 1234", "liberation_sans", 20, "dark", lay)
    asc, desc = R.font("liberation_sans", 20).getmetrics()
    assert img.shape == (5 + asc + desc + 2, 3 + R.text_width("4532 1234", "liberation_sans", 20) + 7)
    assert (img[:, :2] == 30).all()  # dark background, untouched padding


@pytest.mark.parametrize("fid", list(R.FONT_FILES))
def test_compositor_equals_pillow(fid):
    """The search attack draws prefixes glyph by glyph; it must equal Pillow's rendering exactly."""
    for size in (12, 16, 20, 28):
        comp = R.Compositor(fid, size)
        for kind in S.TYPES:
            for text in S.stream(kind, "dev", 2, offset=9):
                for theme in R.THEMES:
                    lay = R.Layout(2, 6, 8, 3)
                    ref = R.render(text, fid, size, theme, lay)
                    assert np.array_equal(R.blend(comp.mask(text, ref.shape, lay.left, lay.top), theme), ref)


def test_x_height_grows_with_size():
    xs = [R.x_height("liberation_sans", s) for s in (12, 16, 20, 28)]
    assert xs == sorted(xs) and xs[0] > 0


def test_draw_sample_ranges():
    rng = np.random.default_rng(0)
    seen_themes = set()
    for _ in range(200):
        s = R.draw_sample("Ann Lee", "name", "liberation_sans", 16, "mosaic", 8, None, rng)
        assert all(2 <= v <= 8 for v in (s.layout.left, s.layout.top, s.layout.right, s.layout.bottom))
        assert all(0 <= o < 8 for o in s.redaction.offset)
        seen_themes.add(s.theme)
    assert seen_themes == {"light", "dark"}
    b = R.draw_sample("Ann Lee", "name", "liberation_sans", 16, "blur", 2.0, 75, rng)
    assert b.redaction.offset == (0, 0) and b.image().shape == b.clean().shape
