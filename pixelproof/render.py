"""Render one line of text as a grayscale crop, and the full redaction pipeline (PLAN.md, "Data").

Layout uses Pillow's BASIC engine on every platform (libraqm, where installed, shapes
text differently), so a crop is identical on Windows, Linux and macOS for a given
Pillow/FreeType build.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib import resources

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import ops

FONT_FILES = {
    "liberation_sans": "LiberationSans-Regular.ttf",
    "liberation_serif": "LiberationSerif-Regular.ttf",
    "liberation_mono": "LiberationMono-Regular.ttf",
    "dejavu_sans": "DejaVuSans.ttf",
    "noto_sans": "NotoSans-Variable.ttf",  # default instance: wght 400, wdth 100
    "roboto": "Roboto-Variable.ttf",  # default instance: wght 400, wdth 100
    "inter": "Inter-Variable.ttf",  # default instance: opsz 14, wght 400
    "ibm_plex_mono": "IBMPlexMono-Regular.ttf",
}
DEV_FONTS = ("liberation_sans", "liberation_serif", "liberation_mono", "dejavu_sans", "noto_sans", "roboto")
HELDOUT_FONTS = ("inter", "ibm_plex_mono")
MAIN_FONT = "liberation_sans"

# (text, background) grey levels; the attacker knows both palettes (Kerckhoffs)
THEMES = {"light": (32, 250), "dark": (230, 30)}


@lru_cache(maxsize=None)
def font(font_id: str, size: int) -> ImageFont.FreeTypeFont:
    path = resources.files("pixelproof").joinpath("fonts", FONT_FILES[font_id])
    with resources.as_file(path) as p:
        return ImageFont.truetype(str(p), size, layout_engine=ImageFont.Layout.BASIC)


def x_height(font_id: str, size: int) -> int:
    l, t, r, b = font(font_id, size).getbbox("x", anchor="ls")
    return b - t


@dataclass(frozen=True)
class Layout:
    """Where the text sits in its crop: paddings in pixels (left, top, right, bottom)."""
    left: int = 4
    top: int = 4
    right: int = 4
    bottom: int = 4


def text_width(text: str, font_id: str, size: int) -> int:
    return int(np.ceil(font(font_id, size).getlength(text)))


def crop_size(text: str, font_id: str, size: int, layout: Layout) -> tuple[int, int]:
    asc, desc = font(font_id, size).getmetrics()
    return (layout.top + asc + desc + layout.bottom, layout.left + text_width(text, font_id, size) + layout.right)


def render(text: str, font_id: str, size: int, theme: str = "light", layout: Layout = Layout(),
           shape: tuple[int, int] | None = None) -> np.ndarray:
    """H x W uint8 crop. `shape` forces the canvas size (the search attack renders prefixes on the observed canvas)."""
    fg, bg = THEMES[theme]
    h, w = shape or crop_size(text, font_id, size, layout)
    img = Image.new("L", (w, h), bg)
    ImageDraw.Draw(img).text((layout.left, layout.top), text, font=font(font_id, size), fill=fg, anchor="la")
    return np.asarray(img).copy()


@lru_cache(maxsize=None)
def _blend_lut(theme: str) -> np.ndarray:
    fg, bg = THEMES[theme]
    m = np.arange(256, dtype=np.int32)
    t = bg * (255 - m) + fg * m + 128
    return ((t + (t >> 8)) >> 8).astype(np.uint8)


def blend(mask: np.ndarray, theme: str) -> np.ndarray:
    """Pillow's text fill: bg + (fg - bg) * mask / 255 with its MULDIV255 rounding (tested equal to render)."""
    return _blend_lut(theme)[mask]


class Compositor:
    """Builds the text mask glyph by glyph, exactly as Pillow's BASIC layout does (tested on every font and size).

    Each glyph is rendered once per (character, sub-pixel phase) and composited with Pillow's rule
    out = new + old * (255 - new) / 255, so extending a prefix by one character costs one small patch.
    """

    def __init__(self, font_id: str, size: int):
        self.f = font(font_id, size)
        asc, desc = self.f.getmetrics()
        self.pad = size  # room around a glyph patch (ink can overhang its pen position)
        self.h = asc + desc
        self._glyphs: dict = {}
        self._pens: dict = {}

    def pen(self, prefix: str) -> float:
        x = self._pens.get(prefix)
        if x is None:
            x = self._pens[prefix] = self.f.getlength(prefix)
        return x

    def glyph(self, c: str, frac: float):
        key = (c, round(frac * 64))
        g = self._glyphs.get(key)
        if g is None:
            w = int(np.ceil(self.f.getlength(c))) + 2 * self.pad + 2
            img = Image.new("L", (w, self.h + 2 * self.pad), 0)
            ImageDraw.Draw(img).text((self.pad + key[1] / 64, self.pad), c, font=self.f, fill=255, anchor="la")
            a = np.asarray(img)
            ys, xs = np.nonzero(a)
            if len(ys) == 0:
                g = (np.zeros((0, 0), np.uint8), 0, 0)
            else:
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                g = (a[y0:y1, x0:x1].astype(np.int32), int(y0) - self.pad, int(x0) - self.pad)
            self._glyphs[key] = g
        return g

    def add(self, mask: np.ndarray, c: str, x: float, left: int, top: int) -> np.ndarray:
        """A new mask with character c drawn at pen position x (pixels from `left`)."""
        out = mask.copy()
        xi = int(np.floor(x))
        patch, dy, dx = self.glyph(c, x - xi)
        if patch.size == 0:
            return out
        y0, x0 = top + dy, left + xi + dx
        h, w = patch.shape
        ya, xa = max(y0, 0), max(x0, 0)
        yb, xb = min(y0 + h, out.shape[0]), min(x0 + w, out.shape[1])
        if ya >= yb or xa >= xb:
            return out
        new = patch[ya - y0:yb - y0, xa - x0:xb - x0]
        old = out[ya:yb, xa:xb].astype(np.int32)
        out[ya:yb, xa:xb] = new + (old * (255 - new) + 127) // 255
        return out

    def mask(self, text: str, shape: tuple[int, int], left: int, top: int) -> np.ndarray:
        m = np.zeros(shape, np.uint8)
        for i, c in enumerate(text):
            m = self.add(m, c, self.pen(text[:i]), left, top)
        return m


@dataclass(frozen=True)
class Redaction:
    op: str  # "mosaic" | "blur"
    param: float  # block size b (px) or sigma (px)
    offset: tuple[int, int] = (0, 0)  # mosaic grid offset (dy, dx)
    jpeg: int | None = None  # JPEG quality, None = png (lossless)

    def apply(self, img: np.ndarray) -> np.ndarray:
        if self.op == "mosaic":
            out = ops.mosaic(img, int(self.param), self.offset)
        elif self.op == "blur":
            out = ops.blur(img, float(self.param))
        else:
            raise ValueError(f"unknown op {self.op!r}")
        return ops.jpeg(out, self.jpeg)


@dataclass(frozen=True)
class Sample:
    text: str
    kind: str
    font_id: str
    size: int
    theme: str
    layout: Layout
    redaction: Redaction

    def clean(self) -> np.ndarray:
        return render(self.text, self.font_id, self.size, self.theme, self.layout)

    def image(self) -> np.ndarray:
        return self.redaction.apply(self.clean())

    def to_dict(self) -> dict:
        return asdict(self)


def draw_sample(text: str, kind: str, font_id: str, size: int, op: str, param: float, jpeg: int | None,
                rng: np.random.Generator) -> Sample:
    """Random theme (half each), paddings 2-8 px, mosaic grid offset uniform in [0, b)."""
    theme = "light" if rng.random() < 0.5 else "dark"
    layout = Layout(*(int(v) for v in rng.integers(2, 9, 4)))
    offset = (0, 0)
    if op == "mosaic":
        b = int(param)
        offset = (int(rng.integers(b)), int(rng.integers(b)))
    return Sample(text, kind, font_id, size, theme, layout, Redaction(op, param, offset, jpeg))
