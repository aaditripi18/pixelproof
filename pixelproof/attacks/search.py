"""A1: candidate search (PLAN.md, "Attacks").

Render candidate prefixes with the known font and size, redact them exactly as the
target was redacted, and keep the prefixes whose redacted pixels match best. Written
from the method descriptions of Hill et al. 2016 and Unredacter (no code copied).

The search runs in lockstep along x. At each frontier X every hypothesis is extended
until the pixels left of X depend only on its prefix; hypotheses are then compared
on the widest window all of them determine. Hypotheses tied at the cut-off are kept
(a blank window ties them all exactly) up to a pool cap; beyond that, ties are broken
by the type's prior with Gumbel noise, so an uninformative search draws from the prior
like A0 instead of always guessing the same string.

Prefixes are drawn with render.Compositor (glyph by glyph, identical to Pillow, tested),
and only the compared window is redacted: mosaic blocks, the blur support and JPEG
8x8 blocks left of the window edge do not depend on anything right of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .. import ops, render as R, strings

INK_MARGIN = 2  # px: the next glyph's ink may start this far left of its pen position
TIE_POOL = 16  # at most beam * TIE_POOL hypotheses survive a prune through exact ties
POOL = 4  # the hard cap on hypotheses between frontiers is beam * TIE_POOL * POOL
CHUNK = 512  # hypotheses scored per batch (memory: CHUNK x H x W floats)


@dataclass(frozen=True)
class Knowledge:
    """What the attacker knows (PLAN.md, "Threat model")."""
    kind: str
    font_id: str
    size: int
    op: str
    param: float
    jpeg: int | None


@dataclass
class Hyp:
    prefix: str
    state: tuple
    left: int
    top: int
    mask: np.ndarray
    pen: float  # pen x after the prefix (pixels from `left`)
    logprior: float
    tie: float  # logprior + Gumbel noise: the tie-break key
    done: bool = False


def detect_theme(img: np.ndarray) -> str:
    return "light" if img.mean() > 128 else "dark"


def detect_offset(img: np.ndarray, b: int) -> tuple[int, int]:
    """Mosaic grid offset (dy, dx): the phase whose block boundaries carry the pixel changes."""
    def phase(a: np.ndarray) -> int:  # a[i-1] = sum of |pixel i - pixel i-1|, i = 1..n-1
        i = np.arange(1, len(a) + 1)
        return int(np.argmax([a[(i + d) % b == 0].sum() for d in range(b)]))
    f = img.astype(np.int32)
    return phase(np.abs(np.diff(f, axis=0)).sum(axis=1)), phase(np.abs(np.diff(f, axis=1)).sum(axis=0))


@lru_cache(maxsize=None)
def width_range(kind: str, font_id: str, size: int, n: int = 4000) -> tuple[int, int]:
    """Smallest and largest rendered width over n draws from the type's generator (dev stream), +-2 px."""
    f = R.font(font_id, size)
    ws = [math.ceil(f.getlength(t)) for t in strings.stream(kind, "dev", n, offset=99)]
    return min(ws) - 2, max(ws) + 2


class Search:
    def __init__(self, know: Knowledge, beam: int = 32, seed: int = 0, step_blur: int = 4):
        self.k = know
        self.beam = beam
        self.rng = np.random.default_rng(seed)
        self.g = strings.grammar(know.kind)
        self.comp = R.Compositor(know.font_id, know.size)
        self.step_blur = step_blur
        self.fallbacks = 0  # searches that ended with no complete string (then the guess is a prior draw)
        self.wmin, self.wmax = width_range(know.kind, know.font_id, know.size)

    def _redact(self, img: np.ndarray, offset) -> np.ndarray:
        k = self.k
        out = ops.mosaic(img, int(k.param), offset) if k.op == "mosaic" else ops.blur(img, float(k.param))
        return ops.jpeg(out, k.jpeg)

    def _crop_for(self, xe: int, width: int) -> int:
        """Columns to redact so that [0, xe) comes out exactly as in the full image."""
        if self.k.op == "blur":
            return min(width, xe + math.ceil(3 * float(self.k.param)) + 1)
        # mosaic: the next grid line at or right of xe (with JPEG, xe is a JPEG block edge, not a grid line;
        # cropping inside a mosaic block would average it differently from the full image)
        b, dx = int(self.k.param), self.offset[1]
        return min(width, xe + (-(xe + dx)) % b)

    def _determined(self, h: Hyp, width: int, offset) -> int:
        """Columns [0, xe) of the redacted image that depend only on this prefix."""
        if h.done:
            return width
        k = self.k
        x_ink = h.left + math.floor(h.pen) - INK_MARGIN
        if k.op == "mosaic":
            b, dx = int(k.param), offset[1]
            xe = x_ink - ((x_ink + dx) % b)  # last grid line at or left of x_ink
        else:
            xe = x_ink - math.ceil(3 * float(k.param))
        if k.jpeg is not None:
            xe = (xe // 8) * 8
        return max(0, min(xe, width))

    def _frontiers(self, width: int, offset) -> list[int]:
        k = self.k
        if k.op == "mosaic":
            b, dx = int(k.param), offset[1]
            xs = [x for x in range(1, width + 1) if (x + dx) % b == 0]
        else:
            xs = list(range(self.step_blur, width, self.step_blur))
        if k.jpeg is not None:
            xs = [(x // 8) * 8 for x in xs]
        return sorted({x for x in xs if 0 < x < width} | {width})

    def _gumbel(self) -> float:
        return float(-np.log(-np.log(self.rng.random())))

    def run(self, img: np.ndarray, top: int = 5) -> list[str]:
        return self.run_scored(img, top)[0]

    def run_scored(self, img: np.ndarray, top: int = 5) -> tuple[list[str], float]:
        """The top guesses and the whole-image squared error of the best (inf after a prior fallback)."""
        k = self.k
        h_img, w_img = img.shape
        self.theme = detect_theme(img)
        self.offset = detect_offset(img, int(k.param)) if k.op == "mosaic" else (0, 0)
        self.target = img.astype(np.float64)
        self._win: dict = {}
        pad_v = h_img - self.comp.h
        tops = [t for t in range(2, 9) if 2 <= pad_v - t <= 8] or [min(max(2, pad_v // 2), 8)]
        blank = np.zeros(img.shape, np.uint8)
        # left paddings that leave room for some string of this type with a 2-8 px right padding
        lefts = [left for left in range(2, 9) if w_img - left - 8 <= self.wmax and w_img - left - 2 >= self.wmin]
        hyps = [Hyp("", self.g.start(), left, t, blank, 0.0, 0.0, self._gumbel()) for left in lefts or range(2, 9)
                for t in tops]

        for X in self._frontiers(w_img, self.offset):
            ready, pending = [], hyps
            cap = self.beam * TIE_POOL * POOL  # the pool stays bounded while a frontier needs several characters
            while pending:
                grown = []
                for h in pending:
                    if h.done or self._determined(h, w_img, self.offset) >= X:
                        ready.append(h)
                    else:
                        grown += self._extend(h, w_img)
                        if len(grown) > 4 * cap:
                            grown = self._prune(grown, cap, ties=False)
                if len(grown) > cap:
                    grown = self._prune(grown, cap, ties=False)
                pending = grown
            hyps = self._prune(ready, self.beam)
            if not hyps:
                break
        finished = [h for h in hyps if h.done]
        if not finished:
            self.fallbacks += 1
            gen = strings.GENERATORS[k.kind]
            return [gen(self.rng) for _ in range(top)], float("inf")
        errs = self._sse_batch(finished, w_img)
        scored = [h for _, _, h in sorted(zip(errs, [-h.tie for h in finished], finished), key=lambda t: (t[0], t[1]))]
        out: list[str] = []
        for h in scored:
            if h.prefix not in out:
                out.append(h.prefix)
            if len(out) == top:
                break
        return out, float(min(errs))

    def _fits(self, left: int, pen: float, width: int, final: bool) -> bool:
        right = width - left - int(math.ceil(pen))
        return 2 <= right <= 8 if final else right >= 2

    def _extend(self, h: Hyp, width: int) -> list[Hyp]:
        out = []
        lp_end = self.g.final(h.state)
        if lp_end is not None and self._fits(h.left, h.pen, width, True):
            out.append(Hyp(h.prefix, h.state, h.left, h.top, h.mask, h.pen, h.logprior + lp_end,
                           h.tie + lp_end, True))
        for c, (lp, st) in self.g.next(h.state).items():
            pen = self.comp.pen(h.prefix + c)
            if not self._fits(h.left, pen, width, False):
                continue
            mask = self.comp.add(h.mask, c, h.pen, h.left, h.top)
            out.append(Hyp(h.prefix + c, st, h.left, h.top, mask, pen, h.logprior + lp,
                           h.logprior + lp + self._gumbel()))
        return out

    def _sse(self, h: Hyp, xe: int) -> float:
        return float(self._sse_batch([h], xe)[0])

    def _sse_batch(self, hyps: list[Hyp], xe: int) -> np.ndarray:
        """Squared error of each hypothesis's redacted window [0, xe) against the target, computed in one batch."""
        out = np.zeros(len(hyps))
        if xe <= 0 or not hyps:
            return out
        todo = []
        for i, h in enumerate(hyps):
            v = self._win.get((h.prefix, h.left, h.top, h.done, xe))
            if v is None:
                todo.append(i)
            else:
                out[i] = v
        if todo:
            vals = []
            for j in range(0, len(todo), CHUNK):
                part = [hyps[i] for i in todo[j:j + CHUNK]]
                # right of every prefix's last possible ink the candidates are plain background
                ink_end = max(h.left + math.ceil(h.pen) for h in part) + max(4, self.k.size // 2)
                vals.append(self._score(np.stack([h.mask for h in part]), xe, ink_end))
            vals = np.concatenate(vals)
            for i, v in zip(todo, vals):
                h = hyps[i]
                self._win[(h.prefix, h.left, h.top, h.done, xe)] = v
                out[i] = v
        return out

    def _score(self, masks: np.ndarray, xe: int, ink_end: int | None = None) -> np.ndarray:
        """Exact squared error on the determined window [0, xe), plus (lossless only) an admissible lower bound
        on the rest of the image.

        Ink only accumulates: compositing a glyph never lowers the mask, and blending, block averaging, blur and
        rounding are all monotone. So wherever a prefix's partial rendering is already darker than the target
        (lighter, on the dark theme), no continuation can make up the difference, and that difference is a lower
        bound on the final error. Prefixes that overshoot are pruned early.

        Right of `ink_end` (plus the blur's reach) every candidate is plain background, the lightest value (darkest,
        on the dark theme), which can never be past the target: the bound is exactly 0 there, so only the columns up
        to it are computed.
        """
        k = self.k
        w = self.target.shape[1]
        # overshoot = how far a prefix is already past the target: light theme, ink lowers values, so a prefix value
        # below the target is past it (target - value > 0); dark theme, the reverse
        sign = 1.0 if self.theme == "light" else -1.0
        if k.jpeg is None:
            end = w if ink_end is None else max(xe, min(w, ink_end))
            if k.op == "mosaic":
                b = int(k.param)
                crop = min(w, end + (-(end + self.offset[1])) % b)  # the next grid line
                imgs = R.blend(masks[:, :, :crop], self.theme)
                ys = np.array(ops._edges(imgs.shape[1], b, self.offset[0]))
                xs = np.array(ops._edges(crop, b, self.offset[1]))
                sums = np.add.reduceat(np.add.reduceat(imgs, ys[:-1], axis=1, dtype=np.int64), xs[:-1], axis=2)
                hy, wx = np.diff(ys), np.diff(xs)
                cnt = np.outer(hy, wx)
                means = np.clip(np.rint(sums / cnt), 0, 255)
                tb = self.target[ys[:-1]][:, xs[:-1]]  # lossless target: constant on each block
                nb = int(np.searchsorted(xs, xe))  # blocks left of xe (xe is a grid line here)
                d = means - tb
                err = d * d * cnt
                lb = np.maximum(0.0, -sign * d) ** 2 * cnt  # d = value - target
                return err[:, :, :nb].sum(axis=(1, 2)) + lb[:, :, nb:].sum(axis=(1, 2))
            sig = float(k.param)
            reach = math.ceil(3 * sig)
            # the blurred values left of end + reach see the crop edge only through background columns
            crop = w if end + 2 * reach + 2 >= w else end + 2 * reach + 2
            imgs = R.blend(masks[:, :, :crop], self.theme)
            red = np.clip(np.rint(ops.blur_float(imgs.astype(np.float64), sig)), 0, 255)
            d = red - self.target[:, :crop]
            return (d[:, :, :xe] ** 2).sum(axis=(1, 2)) + (np.maximum(0.0, -sign * d[:, :, xe:]) ** 2).sum(axis=(1, 2))
        # JPEG is not monotone: exact window only
        crop = self._crop_for(xe, w)
        imgs = R.blend(masks[:, :, :crop], self.theme)
        res = np.empty(len(imgs))
        for i, img in enumerate(imgs):
            dd = self._redact(img, self.offset)[:, :xe].astype(np.float64) - self.target[:, :xe]
            res[i] = (dd * dd).sum()
        return res

    def _prune(self, hyps: list[Hyp], keep: int, ties: bool = True) -> list[Hyp]:
        """Keep the `keep` best (ties at the cut-off too, up to keep * TIE_POOL, if `ties`; the pool cap is hard)."""
        if not hyps:
            return []
        # the widest window every hypothesis determines
        w = self.target.shape[1]
        common = min(self._determined(h, w, self.offset) for h in hyps)
        seen, scored = set(), []
        for h in hyps:
            key = (h.prefix, h.left, h.top, h.done)
            if key in seen:
                continue
            seen.add(key)
            scored.append(h)
        errs = self._sse_batch(scored, common)
        scored = [(float(e), -h.tie, h) for e, h in zip(errs, scored)]
        scored.sort(key=lambda t: (t[0], t[1]))
        if len(scored) <= keep or not ties:
            return [h for _, _, h in scored[:keep]]
        # keep everything tied with the cut-off (cutting exact ties at random would drop the truth), up to a cap
        cutoff = scored[keep - 1][0]
        n = keep
        while n < len(scored) and n < keep * TIE_POOL and scored[n][0] <= cutoff + 1e-9:
            n += 1
        return [h for _, _, h in scored[:n]]
