import ast
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch

from pixelproof import render as R, strings as S
from pixelproof.attacks import learned as L

ROOT = Path(__file__).resolve().parents[1]


def _spell(text: str, t_per_char: int = 3, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """CTC log-probabilities that spell `text`: each char for a few steps, then a blank."""
    rng = np.random.default_rng(seed)
    steps = []
    for c in text:
        steps += [L.INDEX[c]] * t_per_char + [L.BLANK]
    logits = np.full((len(steps), len(L.CHARS) + 1), -8.0) + noise * rng.standard_normal((len(steps), len(L.CHARS) + 1))
    for t, k in enumerate(steps):
        logits[t, k] = 0.0
    return logits - np.log(np.exp(logits).sum(1, keepdims=True))


def test_ctc_grammar_beam_reads_repeats_and_respects_the_grammar():
    text = "4111 1111 1111 1111"
    assert L.ctc_grammar_beam(_spell(text), "digits")[0] == text
    # the unconstrained best path "A111 ..." is not a card-like number: the grammar forces a valid one
    lp = _spell(text)
    first = slice(0, 3)
    lp[first, L.INDEX["4"]], lp[first, L.INDEX["A"]] = -3.0, -0.05
    out = L.ctc_grammar_beam(lp, "digits")
    assert out and all(S.grammar("digits").contains(g) for g in out) and out[0][1:] == text[1:]


def test_ctc_grammar_beam_names_and_top5():
    text = "Mary Smith"
    out = L.ctc_grammar_beam(_spell(text, noise=0.5), "name", beam=10)
    assert out[0] == text and 1 <= len(out) <= 5 and len(set(out)) == len(out)


def test_preprocess_is_theme_invariant():
    lay = R.Layout(4, 4, 4, 4)
    light = L.preprocess(R.render("Ann Lee", "liberation_sans", 16, "light", lay))
    dark = L.preprocess(R.render("Ann Lee", "liberation_sans", 16, "dark", lay))
    assert light.shape[1] == L.HEIGHT and light.shape == dark.shape
    assert np.abs(light - dark).mean() < 0.1 and light.max() > 0.5


def test_model_shapes():
    m = L.build_model().eval()
    with torch.no_grad():
        out = m(torch.zeros(2, 1, L.HEIGHT, 128))
    assert out.shape == (2, 128 // L.STRIDE, len(L.CHARS) + 1)
    assert torch.allclose(out.exp().sum(-1), torch.ones(2, 32), atol=1e-4)


def test_training_smoke_saves_loadable_weights(tmp_path):
    spec = importlib.util.spec_from_file_location("train_a2", ROOT / "experiments" / "train_a2.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    tr.main(["--op", "blur", "--steps", "3", "--batch", "4", "--workers", "0", "--eval-every", "2", "--dev-n", "8",
             "--out", str(tmp_path)])
    info = json.loads((tmp_path / "a2_blur_train.json").read_text(encoding="utf-8"))
    assert info["steps"] == 3 and info["commit"] == "local" and info["params"] > 1_000_000
    m = L.Learned(tmp_path / "a2_blur.pt")
    s = R.draw_sample("Ann Lee", "name", "liberation_sans", 16, "blur", 2.0, None, np.random.default_rng(0))
    guesses = m.run_batch([s.image()], "name")[0]
    assert guesses and all(S.grammar("name").contains(g) for g in guesses)


def test_training_crops_come_from_the_train_split():
    from experiments.train_a2 import make_sample
    rng = np.random.default_rng(0)
    for _ in range(50):
        x, text = make_sample("mosaic", "train", rng)
        assert x.shape[1] == L.HEIGHT
        kind = next(k for k in S.TYPES if S.grammar(k).contains(text))
        assert S.split_of(kind, text) == "train"


def test_kaggle_notebook_is_valid_python_and_pins_versions():
    spec = importlib.util.spec_from_file_location("kag", ROOT / "scripts" / "kaggle.py")
    kag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kag)
    src = kag.notebook("abc1234", "'--op', 'mosaic', '--minutes', '5'")
    ast.parse(src)
    assert "PIXELPROOF_COMMIT" in src and "abc1234" in src
    assert all(p in src for p in kag.PINS) and kag.PINS[0].startswith("pillow==")


def test_kaggle_push_refusal_is_an_error(monkeypatch):
    """Regression: the Kaggle CLI exits 0 when it refuses a push ('Maximum batch CPU session count of 5 reached'),
    and the driver reported the notebook as started."""
    import subprocess
    import pytest
    spec = importlib.util.spec_from_file_location("kag2", ROOT / "scripts" / "kaggle.py")
    kag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kag)
    monkeypatch.setattr(kag, "kaggle", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, "Kernel push error: Maximum batch CPU session count of 5 reached.", ""))
    with pytest.raises(kag.PushRefused):
        kag.start("x", "abc1234", "", source="print(1)", gpu=False)


def test_kaggle_push_offline_is_retried_not_fatal(monkeypatch):
    """Regression: a dropped connection (DNS failure) during a push ended the shard queue for good."""
    import subprocess
    import pytest
    spec = importlib.util.spec_from_file_location("kag3", ROOT / "scripts" / "kaggle.py")
    kag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kag)
    msg = "HTTPSConnectionPool(host='api.kaggle.com', port=443): Max retries exceeded (NameResolutionError)"
    monkeypatch.setattr(kag, "kaggle", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", msg))
    with pytest.raises(kag.Offline):
        kag.start("x", "abc1234", "", source="print(1)", gpu=False)
    monkeypatch.setattr(kag, "kaggle", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "403 Forbidden"))
    with pytest.raises(SystemExit):
        kag.start("x", "abc1234", "", source="print(1)", gpu=False)
