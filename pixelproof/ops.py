"""Redaction operators (PLAN.md, "Data"): mosaic, Gaussian blur, JPEG.

Images are uint8 arrays, H x W (grayscale) or H x W x C. Operators return new arrays.
"""

from __future__ import annotations

import io
import math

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
    src = img.astype(np.float64)
    out = np.empty_like(src)
    h, w = img.shape[:2]
    ys = _edges(h, b, dy)
    xs = _edges(w, b, dx)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        for x0, x1 in zip(xs[:-1], xs[1:]):
            block = src[y0:y1, x0:x1]
            out[y0:y1, x0:x1] = block.mean(axis=(0, 1))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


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


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur, kernel radius ceil(3 sigma), edges replicated. sigma 0 is the identity."""
    if sigma < 0:
        raise ValueError("sigma must be >= 0")
    if sigma == 0:
        return img.copy()
    k = gaussian_kernel(sigma)
    r = len(k) // 2
    src = img.astype(np.float64)
    pad = [(r, r), (r, r)] + [(0, 0)] * (img.ndim - 2)
    p = np.pad(src, pad, mode="edge")
    h, w = img.shape[:2]
    rows = sum(k[i] * p[:, i:i + w] for i in range(len(k)))  # along x
    out = sum(k[i] * rows[i:i + h] for i in range(len(k)))  # along y
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, quality: int | None) -> np.ndarray:
    """Round-trip through Pillow JPEG at `quality` (4:2:0 subsampling for colour). None means lossless (png)."""
    if quality is None:
        return img.copy()
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality), subsampling="4:2:0")
    buf.seek(0)
    return np.asarray(Image.open(buf).convert(Image.fromarray(img).mode)).copy()
