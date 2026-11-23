"""The browser redactor (site/engine/redact.js) places exactly the boxes pixelproof/redact.py places.

Runs the JS engine under Node on the same images and boxes and compares the results. CI installs Node.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from experiments import e4_corpus as C
from pixelproof import redact as X, render as R, strings as S

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "site" / "engine" / "redact.js"


def _node():
    node = shutil.which("node")
    if node is None:
        pytest.fail("Node is required for the JS parity tests (CI installs it)")
    return node


def _cases():
    out = []
    rng = np.random.default_rng(0)
    for i, (kind, size, theme) in enumerate([("digits", 12, "light"), ("name", 20, "dark"), ("email", 28, "light"),
                                             ("hex", 16, "dark"), ("name", 28, "light")]):
        secret = S.stream(kind, "dev", 6, offset=11)[i]
        d = C.image_doc(kind, secret, size, rng, theme=theme)
        tight = C.user_box(d.box, rng, jitter=3)
        out.append((d.rgb, [d.box, tight], None, 0))
        out.append((d.rgb, [tight], 17.5, 0))  # a user quantum (half-even rounding)
    # a following word blocks the padding; an edge case at the image border
    img = np.full((40, 200, 3), 240, np.uint8)
    line = R.render("Ann Lee ref", "liberation_sans", 16, "light", R.Layout(0, 0, 0, 0))
    img[5:5 + line.shape[0], 150 - 60:150 - 60 + line.shape[1]] = line[..., None]
    out.append((img, [X.Box(90, 5, 50, line.shape[0]), X.Box(-5, -5, 30, 20), X.Box(0, 0, 200, 40)], None, 0))
    noisy = np.clip(img.astype(int) + np.random.default_rng(1).integers(-10, 11, img.shape), 0, 255).astype(np.uint8)
    out.append((noisy, [X.Box(90, 5, 50, line.shape[0])], None, 24))
    return out


def test_js_engine_matches_python(tmp_path):
    node = _node()
    payload = []
    expected = []
    for rgb, boxes, quantum, tol in _cases():
        h, w = rgb.shape[:2]
        rgba = np.concatenate([rgb, np.full((h, w, 1), 255, np.uint8)], axis=2)
        payload.append({"w": w, "h": h, "data": rgba.ravel().tolist(), "boxes": [b.__dict__ for b in boxes],
                        "quantum": quantum, "tol": tol})
        rep = []
        X.place(rgb, boxes, quantum, tol, rep)
        expected.append([{"box": r["box"], "inkCleared": bool(r["ink_cleared"]), "widthPadded": bool(r["width_padded"])}
                         for r in rep])
    (tmp_path / "in.json").write_text(json.dumps(payload), encoding="utf-8")
    script = tmp_path / "run.js"
    script.write_text(
        "const E = require(" + json.dumps(str(ENGINE)) + ");\n"
        "const fs = require('fs');\n"
        "const cases = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));\n"
        "const out = cases.map(c => E.place({w: c.w, h: c.h, data: Uint8ClampedArray.from(c.data)}, c.boxes, c.quantum, c.tol));\n"
        "process.stdout.write(JSON.stringify(out));\n", encoding="utf-8")
    r = subprocess.run([node, str(script), str(tmp_path / "in.json")], capture_output=True, text=True, check=True)
    assert json.loads(r.stdout) == expected


def test_js_png_chunk_check(tmp_path):
    node = _node()
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    import io
    rgb = np.zeros((4, 4, 3), np.uint8)
    clean = X.png_bytes(rgb)
    info = PngInfo()
    info.add_text("Comment", "secret")
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG", pnginfo=info)
    script = tmp_path / "png.js"
    script.write_text(
        "const E = require(" + json.dumps(str(ENGINE)) + ");\n"
        "const a = Uint8Array.from(" + json.dumps(list(clean)) + ");\n"
        "const b = Uint8Array.from(" + json.dumps(list(buf.getvalue())) + ");\n"
        "process.stdout.write(JSON.stringify([E.pngChunks(a), E.pngChunks(b)]));\n", encoding="utf-8")
    r = subprocess.run([node, str(script)], capture_output=True, text=True, check=True)
    a, b = json.loads(r.stdout)
    assert a == ["IHDR", "IDAT", "IEND"] and "tEXt" in b
