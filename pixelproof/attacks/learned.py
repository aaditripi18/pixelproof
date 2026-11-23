"""A2: a learned text recogniser for redacted crops (PLAN.md, "Attacks").

CRNN: a convolutional encoder turns the crop (height normalised to 32 px) into a sequence
of column features, a two-layer bidirectional LSTM reads it, and a CTC head gives
per-column character probabilities. One model is trained for mosaic and one for blur, on
synthetic crops from the `train` string stream (experiments/train_a2.py). The model is
not told the redaction parameter.

Decoding is a CTC prefix beam search (width 10) constrained by the string type's grammar,
the same public prior A1 uses, so both attacks know the same things. The prior's weight
(`alpha`) is chosen on dev.

torch is needed only here (pip install "pixelproof[attack]").
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from .. import strings

CHARS = " .0123456789@ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz"
BLANK = len(CHARS)  # CTC blank is the last class
INDEX = {c: i for i, c in enumerate(CHARS)}
HEIGHT = 32
STRIDE = 4  # input columns per output step


def preprocess(img: np.ndarray) -> np.ndarray:
    """uint8 crop -> float32 1 x 32 x W', ink = 1 on either theme."""
    x = img.astype(np.float32)
    if x.mean() < 128:  # dark theme: light text on dark background
        x = 255.0 - x
    h, w = x.shape
    nw = max(STRIDE * 4, int(round(w * HEIGHT / h)))
    x = np.asarray(Image.fromarray(x.astype(np.uint8)).resize((nw, HEIGHT), Image.BILINEAR), dtype=np.float32)
    return ((255.0 - x) / 255.0)[None]


def encode(text: str) -> list[int]:
    return [INDEX[c] for c in text]


def build_model():
    import torch.nn as nn

    def block(cin, cout, pool=None):
        layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        if pool:
            layers.append(nn.MaxPool2d(pool, pool))
        return layers

    class CRNN(nn.Module):
        def __init__(self, n_classes: int = len(CHARS) + 1):
            super().__init__()
            self.cnn = nn.Sequential(
                *block(1, 64, (2, 2)),  # 16 x W/2
                *block(64, 128, (2, 2)),  # 8 x W/4
                *block(128, 256), *block(256, 256, (2, 1)),  # 4 x W/4
                *block(256, 384), *block(384, 384, (2, 1)),  # 2 x W/4
                nn.Conv2d(384, 384, (2, 1), bias=False), nn.BatchNorm2d(384), nn.ReLU(inplace=True),  # 1 x W/4
            )
            self.rnn = nn.LSTM(384, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
            self.head = nn.Linear(512, n_classes)

        def forward(self, x):  # x: N x 1 x 32 x W
            f = self.cnn(x).squeeze(2).permute(0, 2, 1)  # N x T x 384
            f, _ = self.rnn(f)
            return self.head(f).log_softmax(-1)  # N x T x C

    return CRNN()


def out_lengths(widths) -> list[int]:
    return [w // STRIDE for w in widths]


def _logsumexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def ctc_grammar_beam(logp: np.ndarray, kind: str, beam: int = 10, alpha: float = 0.0, top: int = 5,
                     prune: float = -12.0) -> list[str]:
    """CTC prefix beam search over T x C log-probabilities, extensions restricted to the type's grammar.

    Score = CTC log-likelihood + alpha * grammar log-prior; a string must be complete under the grammar.
    """
    g = strings.grammar(kind)
    ninf = -math.inf
    # prefix -> [log p ending in blank, log p ending in non-blank, grammar state, log prior]
    beams: dict[str, list] = {"": [0.0, ninf, g.start(), 0.0]}
    nexts: dict = {}
    for t in range(logp.shape[0]):
        row = logp[t]
        cand = [c for c in range(len(CHARS)) if row[c] > prune]
        new: dict[str, list] = {}

        def entry(p, st, lp):
            e = new.get(p)
            if e is None:
                e = new[p] = [ninf, ninf, st, lp]
            return e

        for prefix, (pb, pnb, st, lp) in beams.items():
            tot = _logsumexp(pb, pnb)
            e = entry(prefix, st, lp)
            e[0] = _logsumexp(e[0], tot + row[BLANK])  # blank
            if prefix:
                last = INDEX[prefix[-1]]
                e[1] = _logsumexp(e[1], pnb + row[last])  # repeat collapses
            allowed = nexts.get(prefix)  # the prefix fixes the grammar state
            if allowed is None:
                allowed = nexts[prefix] = g.next(st)
            for ci in cand:
                c = CHARS[ci]
                if c not in allowed:
                    continue
                clp, cst = allowed[c]
                ne = entry(prefix + c, cst, lp + clp)
                if prefix and c == prefix[-1]:
                    ne[1] = _logsumexp(ne[1], pb + row[ci])  # a repeated char needs a blank in between
                else:
                    ne[1] = _logsumexp(ne[1], tot + row[ci])
        ranked = sorted(new.items(), key=lambda kv: -(_logsumexp(kv[1][0], kv[1][1]) + alpha * kv[1][3]))
        beams = dict(ranked[:beam])
    finals = []
    for prefix, (pb, pnb, st, lp) in beams.items():
        end = g.final(st)
        if end is not None:
            finals.append((_logsumexp(pb, pnb) + alpha * (lp + end), prefix))
    finals.sort(reverse=True)
    return [p for _, p in finals[:top]]


class Learned:
    """Load a trained model and attack crops. `alpha` and `beam` are fixed on dev before the held-out runs."""

    def __init__(self, weights: str | Path, device: str = "cpu", beam: int = 10, alpha: float = 0.0):
        import torch
        self.torch = torch
        self.model = build_model()
        state = torch.load(weights, map_location=device, weights_only=True)
        self.model.load_state_dict({k: v.float() for k, v in state.items()})
        self.model.eval().to(device)
        self.device, self.beam, self.alpha = device, beam, alpha

    def logprobs(self, imgs: list[np.ndarray]) -> list[np.ndarray]:
        torch = self.torch
        xs = [preprocess(i) for i in imgs]
        w = max(x.shape[2] for x in xs)
        batch = np.zeros((len(xs), 1, HEIGHT, w), np.float32)
        for i, x in enumerate(xs):
            batch[i, :, :, :x.shape[2]] = x
        with torch.no_grad():
            out = self.model(torch.from_numpy(batch).to(self.device)).cpu().numpy()
        return [o[:L] for o, L in zip(out, out_lengths([x.shape[2] for x in xs]))]

    fallbacks = 0  # crops for which no complete string survived decoding (the guess is then a prior draw)

    def run_batch(self, imgs: list[np.ndarray], kind: str, top: int = 5, seed: int = 0) -> list[list[str]]:
        res = []
        rng = np.random.default_rng([seed, 11])
        for lp in self.logprobs(imgs):
            guesses = ctc_grammar_beam(lp, kind, self.beam, self.alpha, top)
            if not guesses:
                self.fallbacks += 1
                guesses = [strings.GENERATORS[kind](rng) for _ in range(top)]
            res.append(guesses)
        return res
