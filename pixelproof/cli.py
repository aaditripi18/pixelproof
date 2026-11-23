"""pixelproof command line.

  pixelproof redact IN OUT --box X,Y,W,H [--box ...]        image: boxes in pixels; output is a PNG
  pixelproof redact IN.pdf OUT.pdf --find REGEX [--dpi 200]  PDF: boxes from the text layer (or --box P,X,Y,W,H
                                                             in points from the page's top-left)
  pixelproof verify FILE [--box ...] [--secret S ...] [--dpi 200] [--json]
  pixelproof attack CROP --kind digits --font liberation_sans --size 16 --op mosaic --param 8 [--jpeg 75]
                    [--weights a2_mosaic.pt]

`redact` verifies its own output (the boxes it used, and with --find the matched strings as secrets) and
exits 1 if any check fails. Nothing is sent anywhere: the tool reads and writes local files only.
Exit codes: 0 ok, 1 a check failed, 2 bad input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, redact as X, verify as V


def _nums(s: str, n: int) -> list[float]:
    parts = [float(v) for v in s.split(",")]
    if len(parts) != n:
        raise ValueError(f"expected {n} comma-separated numbers, got {s!r}")
    return parts


def _print_report(rep: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(rep, indent=1))
        return
    for c in rep["checks"]:
        print(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['check']}")
        for d in c["detail"]:
            print(f"       {d}")
    print("verified: safe" if rep["ok"] else "verified: NOT safe")


def cmd_redact(a) -> int:
    data = Path(a.input).read_bytes()
    kind = V.file_type(data)
    report: list = []
    secrets: list[str] = list(a.secret or [])
    if kind == "pdf":
        boxes: dict[int, list] = {}
        for b in a.box or []:
            p, x, y, w, h = _nums(b, 5)
            boxes.setdefault(int(p), []).append((x, y, w, h))
        if a.find:
            for p, bs in X.find_text_boxes(data, a.find).items():
                boxes.setdefault(p, []).extend(bs)
            secrets += X.find_text_strings(data, a.find)
        if not boxes:
            print("nothing to redact: give --box P,X,Y,W,H or --find REGEX", file=sys.stderr)
            return 2
        out, used = X.redact_pdf(data, boxes, a.dpi, a.quantum, report)
    else:
        if a.find:
            print("--find reads a PDF's text layer; for an image give --box X,Y,W,H", file=sys.stderr)
            return 2
        bs = [X.Box(*(int(v) for v in _nums(b, 4))) for b in a.box or []]
        if not bs:
            print("nothing to redact: give --box X,Y,W,H", file=sys.stderr)
            return 2
        out, used = X.redact_image(data, bs, a.quantum, None, report)
    Path(a.output).write_bytes(out)
    if not a.json:
        for r in report:
            note = "" if r["width_padded"] else ("  [width not padded: other text follows on the line, so its "
                                                 "position shows the width anyway]")
            print(f"box {r['box']}{'' if r['ink_cleared'] else ' [ink continues past the growth limit]'}{note}")
    rep = V.verify(out, used, secrets, a.dpi)
    rep["boxes"] = report
    _print_report(rep, a.json)
    return 0 if rep["ok"] else 1


def cmd_verify(a) -> int:
    data = Path(a.file).read_bytes()
    boxes = None
    if a.box:
        if V.file_type(data) == "pdf":
            boxes = {}
            for b in a.box:
                p, x, y, w, h = (int(v) for v in _nums(b, 5))
                boxes.setdefault(p, []).append(X.Box(x, y, w, h))
        else:
            boxes = [X.Box(*(int(v) for v in _nums(b, 4))) for b in a.box]
    rep = V.verify(data, boxes, a.secret, a.dpi, a.tol)
    _print_report(rep, a.json)
    return 0 if rep["ok"] else 1


def cmd_attack(a) -> int:
    import numpy as np
    from PIL import Image
    from .attacks.search import Knowledge, Search
    img = np.asarray(Image.open(a.crop).convert("L"))
    guesses = Search(Knowledge(a.kind, a.font, a.size, a.op, a.param, a.jpeg), beam=a.beam).run(img)
    print("search (A1):", *guesses[:5], sep="\n  ")
    if a.weights:
        from .attacks.learned import Learned
        print("learned (A2):", *Learned(a.weights).run_batch([img], a.kind)[0], sep="\n  ")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pixelproof", description="Redact text safely, and verify that it does not leak.")
    ap.add_argument("--version", action="version", version=f"pixelproof {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("redact", help="redact boxes with a solid fill and verify the result")
    r.add_argument("input")
    r.add_argument("output")
    r.add_argument("--box", action="append", help="X,Y,W,H in pixels (image) or P,X,Y,W,H in points (PDF)")
    r.add_argument("--find", help="regex over a PDF's text layer: redact every match")
    r.add_argument("--secret", action="append", help="also check the output for this string")
    r.add_argument("--dpi", type=float, default=200)
    r.add_argument("--quantum", type=float, default=None, help="width padding quantum, pixels (default 2 x box height)")
    r.add_argument("--json", action="store_true")
    v = sub.add_parser("verify", help="check a file against the definition of safe")
    v.add_argument("file")
    v.add_argument("--box", action="append", help="X,Y,W,H in pixels, or P,X,Y,W,H in pixels at --dpi for a PDF")
    v.add_argument("--secret", action="append")
    v.add_argument("--dpi", type=float, default=200)
    v.add_argument("--tol", type=int, default=0)
    v.add_argument("--json", action="store_true")
    t = sub.add_parser("attack", help="try to read a pixelated or blurred crop (needs the font and setting)")
    t.add_argument("crop")
    t.add_argument("--kind", required=True, choices=("digits", "hex", "email", "name"))
    t.add_argument("--font", default="liberation_sans")
    t.add_argument("--size", type=int, required=True)
    t.add_argument("--op", required=True, choices=("mosaic", "blur"))
    t.add_argument("--param", type=float, required=True)
    t.add_argument("--jpeg", type=int, default=None)
    t.add_argument("--beam", type=int, default=32)
    t.add_argument("--weights", default=None)
    a = ap.parse_args(argv)
    try:
        return {"redact": cmd_redact, "verify": cmd_verify, "attack": cmd_attack}[a.cmd](a)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
