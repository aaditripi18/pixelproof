import numpy as np
import pytest

from pixelproof import ops


def _img(h=23, w=41, c=None, seed=0):
    shape = (h, w) if c is None else (h, w, c)
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def test_mosaic_identity_and_constant():
    img = _img()
    assert np.array_equal(ops.mosaic(img, 1), img)
    const = np.full((20, 30), 137, np.uint8)
    assert np.array_equal(ops.mosaic(const, 7, (3, 5)), const)


@pytest.mark.parametrize("b,off", [(4, (0, 0)), (5, (2, 3)), (8, (7, 1)), (50, (0, 0))])
def test_mosaic_blocks_match_a_direct_average(b, off):
    img = _img(c=3)
    out = ops.mosaic(img, b, off)
    dy, dx = off
    # every pixel equals the rounded mean of its block, blocks defined independently here
    yb = (np.arange(img.shape[0]) + dy) // b  # grid lines where (y + dy) % b == 0
    xb = (np.arange(img.shape[1]) + dx) // b
    for by in np.unique(yb):
        for bx in np.unique(xb):
            m = np.ix_(yb == by, xb == bx)
            block = img[m[0], m[1]].reshape(-1, 3).astype(float)
            assert np.array_equal(out[m[0], m[1]].reshape(-1, 3)[0], np.rint(block.mean(0)).astype(np.uint8))
            assert (out[m[0], m[1]].reshape(-1, 3) == out[m[0], m[1]].reshape(-1, 3)[0]).all()


def test_mosaic_rejects_bad_args():
    with pytest.raises(ValueError):
        ops.mosaic(_img(), 0)
    with pytest.raises(ValueError):
        ops.mosaic(_img(), 4, (4, 0))


def test_blur_identity_constant_and_mass():
    img = _img()
    assert np.array_equal(ops.blur(img, 0), img)
    const = np.full((15, 15), 200, np.uint8)
    assert np.array_equal(ops.blur(const, 2.5), const)
    k = ops.gaussian_kernel(1.5)
    assert len(k) == 2 * 5 + 1 and abs(k.sum() - 1) < 1e-12
    # an impulse spreads into the separable kernel
    imp = np.zeros((31, 31), np.uint8)
    imp[15, 15] = 255
    out = ops.blur(imp, 1.0).astype(float)
    k1 = ops.gaussian_kernel(1.0)
    expect = np.rint(255 * np.outer(k1, k1))
    assert np.array_equal(out[12:19, 12:19], expect)


def test_blur_rejects_negative():
    with pytest.raises(ValueError):
        ops.blur(_img(), -1)


def test_jpeg_roundtrip():
    img = _img(c=3)
    assert np.array_equal(ops.jpeg(img, None), img)
    out = ops.jpeg(img, 75)
    assert out.shape == img.shape and out.dtype == np.uint8 and not np.array_equal(out, img)
    g = _img()
    assert ops.jpeg(g, 90).shape == g.shape
