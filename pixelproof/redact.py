"""The redactor (PLAN.md, "The redactor's definition of safe").

    boxes = [Box(x, y, w, h), ...]   # pixels (images) or PDF points from the page's top-left (PDFs)
    out, used = redact_image(rgb, boxes)
    data, used = redact_pdf(pdf_bytes, boxes_per_page, dpi=200)

Every box is (1) grown until the one-pixel ring around it is uniform, so descenders and
anti-aliased edges of the secret are covered; (2) widened to the next multiple of the
padding quantum, so its width does not give the length away; (3) filled with one solid
colour. Images are written as fresh PNGs (pixel data only); PDFs are rasterised and
written by pdfwrite as image-only pages, so no text layer, annotation, thumbnail,
metadata or earlier revision survives.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

FILL = (0, 0, 0)
QUANTUM_PER_HEIGHT = 2.0  # width quantum = 2 x box height: about four characters of the boxed text
MAX_GROW = 0.5  # a box grows by at most half its height on each side to clear ink
LOSSY_MARGIN = 2  # px added on every side after growing, when growth had to tolerate compression noise


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    def clip(self, width: int, height: int) -> "Box":
        x0, y0 = max(0, self.x), max(0, self.y)
        x1, y1 = min(width, self.x + self.w), min(height, self.y + self.h)
        return Box(x0, y0, max(0, x1 - x0), max(0, y1 - y0))


def _ring(img: np.ndarray, b: Box) -> np.ndarray:
    """Pixels of the one-pixel ring just outside the box (those inside the image)."""
    h, w = img.shape[:2]
    parts = []
    if b.y - 1 >= 0:
        parts.append(img[b.y - 1, max(b.x - 1, 0):min(b.x + b.w + 1, w)])
    if b.y + b.h < h:
        parts.append(img[b.y + b.h, max(b.x - 1, 0):min(b.x + b.w + 1, w)])
    if b.x - 1 >= 0:
        parts.append(img[b.y:b.y + b.h, b.x - 1])
    if b.x + b.w < w:
        parts.append(img[b.y:b.y + b.h, b.x + b.w])
    return np.concatenate([p.reshape(-1, img.shape[2]) for p in parts]) if parts else np.zeros((0, img.shape[2]))


def background(ring: np.ndarray) -> np.ndarray:
    """The most common colour of a ring (the page background around the box)."""
    vals, counts = np.unique(ring.astype(int), axis=0, return_counts=True)
    return vals[counts.argmax()]


def ring_uniform(img: np.ndarray, b: Box, tol: int = 0) -> bool:
    r = _ring(img, b)
    return len(r) == 0 or bool((np.abs(r.astype(int) - background(r)) <= tol).all())


def grow(img: np.ndarray, b: Box, tol: int = 0) -> Box:
    """Grow the box one pixel at a time on each side whose ring segment differs from the background
    (by more than `tol`), up to MAX_GROW x the box height."""
    h, w = img.shape[:2]
    limit = max(2, int(math.ceil(MAX_GROW * b.h)))
    for _ in range(limit):
        ring = _ring(img, b)
        if len(ring) == 0 or ring_uniform(img, b, tol):
            return b
        ref = background(ring)

        def bad(seg):
            return seg.size and (np.abs(seg.reshape(-1, img.shape[2]).astype(int) - ref) > tol).any()
        x0, y0, x1, y1 = b.x, b.y, b.x + b.w, b.y + b.h
        if y0 > 0 and bad(img[y0 - 1, max(x0 - 1, 0):min(x1 + 1, w)]):
            y0 -= 1
        if y1 < h and bad(img[y1, max(x0 - 1, 0):min(x1 + 1, w)]):
            y1 += 1
        if x0 > 0 and bad(img[y0:y1, x0 - 1]):
            x0 -= 1
        if x1 < w and bad(img[y0:y1, x1]):
            x1 += 1
        nb = Box(x0, y0, x1 - x0, y1 - y0)
        if nb == b:
            break
        b = nb
    return b


def pad_width(img: np.ndarray, b: Box, quantum: float | None = None, tol: int = 0) -> tuple[Box, bool]:
    """Widen the box to the next multiple of the quantum (default 2 x box height), only over background.

    Columns are taken to the right, then to the left, while the column and the one beyond it are background
    (so the ring stays clean and no other text is covered). Returns the box and whether the full width was
    reached; when text follows the secret on the same line, its position shows the width anyway.
    """
    h, w = img.shape[:2]
    q = max(1, int(round(quantum if quantum else QUANTUM_PER_HEIGHT * b.h)))
    need = int(math.ceil(b.w / q) * q) - b.w
    ring = _ring(img, b)
    if need == 0 or len(ring) == 0:
        return b, True
    bg = background(ring)
    y0, y1 = max(b.y - 1, 0), min(b.y + b.h + 1, h)

    def clear(c: int) -> bool:
        return c < 0 or c >= w or bool((np.abs(img[y0:y1, c].astype(int) - bg) <= tol).all())

    x0, x1 = b.x, b.x + b.w
    while need and x1 < w and clear(x1) and clear(x1 + 1):
        x1 += 1
        need -= 1
    while need and x0 > 0 and clear(x0 - 1) and clear(x0 - 2):
        x0 -= 1
        need -= 1
    return Box(x0, b.y, x1 - x0, b.h), need == 0


def place(img: np.ndarray, boxes: list[Box], quantum: float | None = None, tol: int = 0,
          report: list | None = None) -> list[Box]:
    """Grow each box to clear the secret's ink, then pad its width over background. `report` collects, per box,
    whether the ring is clean and whether the width padding was complete."""
    h, w = img.shape[:2]
    out = []
    for b in boxes:
        g = grow(img, b.clip(w, h), tol)
        if tol > 0:  # lossy source: faint anti-aliased ink within tol of the background sits 1-2 px out
            g = Box(g.x - LOSSY_MARGIN, g.y - LOSSY_MARGIN, g.w + 2 * LOSSY_MARGIN, g.h + 2 * LOSSY_MARGIN).clip(w, h)
        padded, full = pad_width(img, g, quantum, tol)
        out.append(padded)
        if report is not None:
            report.append({"box": asdict(padded), "ink_cleared": ring_uniform(img, padded, tol), "width_padded": full})
    return out


def fill(img: np.ndarray, boxes: list[Box], color=FILL) -> np.ndarray:
    out = img.copy()
    for b in boxes:
        out[b.y:b.y + b.h, b.x:b.x + b.w] = color
    return out


def to_rgb(img: Image.Image) -> np.ndarray:
    """Flatten any mode (palette, alpha, CMYK, layers/frames: the first frame) onto white, as RGB."""
    img.seek(0) if hasattr(img, "seek") else None
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return np.asarray(Image.alpha_composite(bg, rgba).convert("RGB")).copy()
    return np.asarray(img.convert("RGB")).copy()


def png_bytes(rgb: np.ndarray) -> bytes:
    """A PNG with pixel data only: Pillow writes IHDR, IDAT and IEND and nothing else when given no info."""
    buf = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buf, format="PNG", optimize=False)
    return buf.getvalue()


JPEG_TOL = 24  # a JPEG source has compression noise: ink is what differs from the background by more than this


def redact_image(data: bytes, boxes: list[Box], quantum: float | None = None, tol: int | None = None,
                 report: list | None = None) -> tuple[bytes, list[Box]]:
    with Image.open(io.BytesIO(data)) as im:
        rgb = to_rgb(im)
        if tol is None:
            tol = JPEG_TOL if im.format == "JPEG" else 0
    used = place(rgb, boxes, quantum, tol, report)
    return png_bytes(fill(rgb, used)), used


def pdf_pages(data: bytes, dpi: float) -> list[np.ndarray]:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(data)
    try:
        return [np.asarray(doc[i].render(scale=dpi / 72.0, may_draw_forms=True).to_pil().convert("RGB")).copy()
                for i in range(len(doc))]
    finally:
        doc.close()


def find_text_boxes(data: bytes, pattern: str) -> dict[int, list[tuple[float, float, float, float]]]:
    """Boxes (points, from the page's top-left: x, y, w, h) of every regex match in each page's text layer."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(data)
    out: dict[int, list] = {}
    try:
        for i in range(len(doc)):
            page = doc[i]
            tp = page.get_textpage()
            text = tp.get_text_range()
            height = page.get_height()
            for m in re.finditer(pattern, text):
                xs, ys = [], []
                for k in range(m.start(), m.end()):
                    l, b, r, t = tp.get_charbox(k)
                    if r > l and t > b:
                        xs += [l, r]
                        ys += [height - t, height - b]
                if xs:
                    out.setdefault(i, []).append((min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)))
            tp.close()
    finally:
        doc.close()
    return out


def find_text_strings(data: bytes, pattern: str) -> list[str]:
    """The matched strings themselves (verify then checks the output does not contain them)."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(data)
    out = []
    try:
        for i in range(len(doc)):
            tp = doc[i].get_textpage()
            out += [m.group(0) for m in re.finditer(pattern, tp.get_text_range())]
            tp.close()
    finally:
        doc.close()
    return sorted(set(out))


def redact_pdf(data: bytes, boxes: dict[int, list[tuple[float, float, float, float]]], dpi: float = 200,
               quantum: float | None = None, report: list | None = None) -> tuple[bytes, dict[int, list[Box]]]:
    """Rasterise every page at `dpi`, fill the boxes (points, top-left origin), write an image-only PDF."""
    from .pdfwrite import image_pdf
    s = dpi / 72.0
    pages, used = [], {}
    for i, rgb in enumerate(pdf_pages(data, dpi)):
        px = [Box(int(math.floor(x * s)), int(math.floor(y * s)), int(math.ceil((x + w) * s) - math.floor(x * s)),
                  int(math.ceil((y + h) * s) - math.floor(y * s))) for x, y, w, h in boxes.get(i, [])]
        rep: list = []
        placed = place(rgb, px, quantum, 0, rep)
        if report is not None:
            report += [{"page": i, **r} for r in rep]
        used[i] = placed
        pages.append(fill(rgb, placed))
    return image_pdf(pages, dpi), used


def boxes_json(used) -> list:
    if isinstance(used, dict):
        return [{"page": p, **asdict(b)} for p, bs in sorted(used.items()) for b in bs]
    return [asdict(b) for b in used]
