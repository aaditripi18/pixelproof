"""Redaction operators (PLAN.md, "Data"): mosaic, Gaussian blur, JPEG.

Images are uint8 arrays, H x W (grayscale) or H x W x C. Operators return new arrays.
"""

from __future__ import annotations

import io
import math
from functools import lru_cache

import numpy as np
from PIL import Image


def mosaic(img: np.ndarray, b: int, offset: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Average each b x b block in sRGB values, as common editors do.

    Grid lines sit where (y + dy) % b == 0 and (x + dx) % b == 0, with offset = (dy, dx), 0 <= offset < b;
    partial blocks at the edges are averaged over the pixels they contain.
    """
    if b < 1:
        raise ValueError("block size must be >= 1")
    dy, dx = offset
    if not (0 <= dy < b and 0 <= dx < b):
        raise ValueError("offset must satisfy 0 <= offset < b")
    h, w = img.shape[:2]
    ys = np.array(_edges(h, b, dy))
    xs = np.array(_edges(w, b, dx))
    # exact integer block sums (float64 holds them exactly), then the mean, rounded once
    sums = np.add.reduceat(np.add.reduceat(img.astype(np.float64), ys[:-1], axis=0), xs[:-1], axis=1)
    hy, wx = np.diff(ys), np.diff(xs)
    count = np.outer(hy, wx)
    mean = sums / (count if img.ndim == 2 else count[..., None])
    small = np.clip(np.rint(mean), 0, 255).astype(np.uint8)
    return np.repeat(np.repeat(small, hy, axis=0), wx, axis=1)


def _edges(n: int, b: int, off: int) -> list[int]:
    first = (b - off) % b or b  # the first block is cut short by the offset
    edges = [0]
    e = first
    while e < n:
        edges.append(e)
        e += b
    edges.append(n)
    return edges


def gaussian_kernel(sigma: float) -> np.ndarray:
    r = math.ceil(3 * sigma)
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


@lru_cache(maxsize=512)
def _blur_matrix(n: int, sigma: float) -> np.ndarray:
    """n x n matrix M with (M @ v) = v convolved with the kernel, edges replicated."""
    k = gaussian_kernel(sigma)
    r = len(k) // 2
    m = np.zeros((n, n))
    rows = np.repeat(np.arange(n), len(k))
    cols = np.clip(np.arange(n)[:, None] + np.arange(len(k))[None, :] - r, 0, n - 1).ravel()
    np.add.at(m, (rows, cols), np.tile(k, n))
    return m


def blur_float(x: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian over the last two axes of a float array (..., H, W): taps in a fixed order, edges
    replicated. The generator (blur) and the search attack both use this, so their arithmetic is identical."""
    k = gaussian_kernel(sigma)
    r = len(k) // 2
    h, w = x.shape[-2:]
    lead = [(0, 0)] * (x.ndim - 2)
    p = np.pad(x, lead + [(0, 0), (r, r)], mode="edge")
    rows = k[0] * p[..., :, 0:w]
    for j in range(1, len(k)):
        rows = rows + k[j] * p[..., :, j:j + w]
    p = np.pad(rows, lead + [(r, r), (0, 0)], mode="edge")
    out = k[0] * p[..., 0:h, :]
    for j in range(1, len(k)):
        out = out + k[j] * p[..., j:j + h, :]
    return out


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur, kernel radius ceil(3 sigma), edges replicated. sigma 0 is the identity."""
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if sigma == 0:
        return img.copy()
    x = img.astype(np.float64)
    if img.ndim == 3:  # H x W x C: blur each channel
        out = np.moveaxis(blur_float(np.moveaxis(x, 2, 0), float(sigma)), 0, 2)
    else:
        out = blur_float(x, float(sigma))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, quality: int | None) -> np.ndarray:
    """Round-trip through Pillow JPEG at `quality` (4:2:0 subsampling for colour). None means lossless (png)."""
    if quality is None:
        return img.copy()
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality), subsampling="4:2:0")
    buf.seek(0)
    return np.asarray(Image.open(buf).convert(Image.fromarray(img).mode)).copy()
