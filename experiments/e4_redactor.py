"""E4: the redactor and its verifier on held-out documents (PLAN.md E4; H9, H10).

    python -m experiments.e4_redactor --weights results/models/a2-mosaic.pt [--workers 15]

Part 1 (H9, detection): 14 leak classes x 50 documents; `verify` (given the file, the redaction boxes for
image classes, and the secret) must flag every one.
Part 2 (H9 false flags, rule 2, H10): 10 leak channels x 50 source documents, each redacted by pixelproof
(images: the user's slightly tight box; PDFs: --find on the secret); `verify` must pass every output, no
pixel of the secret's ink may lie outside the output boxes, and A1/A2 on each box crop must recover nothing
above A0.

Strings: held-out, offset 4 (a sub-stream no other experiment uses). Types and font sizes cycle over the
documents, so each class has every type and size.
"""

from __future__ import annotations

import argparse
import io
import multiprocessing as mp
import time

import numpy as np
from PIL import Image

from experiments import ledger
from experiments import e4_corpus as C
from pixelproof import metrics as M, redact as X, render as R, strings as S, verify as V
from pixelproof.attacks.prior import Prior
from pixelproof.attacks.search import Knowledge, Search

N_PER = 50
OFFSET = 4
SIZES = (12, 16, 20, 28)
SEED = 40_000
MARGIN = 4


def _doc_params(i: int) -> tuple[str, int]:
    return S.TYPES[i % 4], SIZES[(i // 4) % 4]


def _secrets(offset: int = OFFSET) -> dict[str, list[str]]:
    # enough held-out strings of each type for both parts (each part indexes its own range)
    return {k: S.stream(k, "heldout", 2 * len(C.LEAK_CLASSES) * N_PER // 4 + 50, offset=offset) for k in S.TYPES}


def leak_job(args) -> dict:
    cls, i, secret, kind, size = args
    rng = np.random.default_rng([SEED, C.LEAK_CLASSES.index(cls), i])
    case = C.leak_case(cls, kind, secret, size, rng)
    rep = V.verify(case["data"], case["boxes"], [secret], C.DPI, case["tol"])
    return {"class": cls, "i": i, "kind": kind, "size": size, "flagged": not rep["ok"],
            "failed_checks": [c["check"] for c in rep["checks"] if not c["ok"]]}


def source_job(args) -> dict:
    ch, i, secret, kind, size = args
    rng = np.random.default_rng([SEED + 1, C.SOURCE_CHANNELS.index(ch), i])
    src = C.source_doc(ch, kind, secret, size, rng)
    report: list = []
    if src["image"]:
        out, used = X.redact_image(src["data"], src["user_boxes"], report=report)
        boxes = {0: used}
        tol = X.JPEG_TOL if ch.startswith("jpeg") else 0
        out_px = np.asarray(Image.open(io.BytesIO(out)).convert("RGB"))
    else:
        out, boxes = X.redact_pdf(src["data"], X.find_text_boxes(src["data"], src["find"]), C.DPI, report=report)
        tol = 0
        out_px = V.pdf_rasters(out, C.DPI)[0]
    rep = V.verify(out, boxes if not src["image"] else boxes[0], [secret], C.DPI, tol)
    ink = (src["orig"].astype(int) != src["clean"].astype(int)).any(axis=2)
    inside = np.zeros(ink.shape, bool)
    for b in boxes.get(0, []):
        inside[b.y:b.y + b.h, b.x:b.x + b.w] = True
    # the crop an attacker gets: the first box of the secret's line, with a margin, grey
    b = boxes[0][0]
    gray = out_px.mean(axis=2).round().astype(np.uint8)
    crop = gray[max(b.y - MARGIN, 0):b.y + b.h + MARGIN, max(b.x - MARGIN, 0):b.x + b.w + MARGIN]
    return {"channel": ch, "i": i, "kind": kind, "size": size, "secret": secret, "ok": rep["ok"],
            "failed_checks": [c["check"] for c in rep["checks"] if not c["ok"]],
            "ink_pixels": int(ink.sum()), "ink_outside": int((ink & ~inside).sum()),
            "width_padded": all(r["width_padded"] for r in report), "crop": crop, "font_px": src["font_px"]}


def attack_crop(args) -> list[str]:
    crop, kind, font_px, i = args
    size = int(round(font_px))
    k = Knowledge(kind, R.MAIN_FONT, size, "mosaic", float(crop.shape[0]), None)
    return Search(k, beam=32, seed=SEED + i).run(crop)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="A2 mosaic model")
    ap.add_argument("--alpha", type=float, required=True, help="A2's prior weight, fixed on dev")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--offset", type=int, default=OFFSET, help="held-out sub-stream (E4b: 5, fresh)")
    ap.add_argument("--name", default="e4_redactor")
    ap.add_argument("--outputs-only", action="store_true", help="E4b: redactions only, no leak classes")
    a = ap.parse_args(argv)
    t0 = time.time()
    sec = _secrets(a.offset)
    leak_jobs, src_jobs = [], []
    for c, cls in enumerate(C.LEAK_CLASSES):
        for i in range(N_PER):
            kind, size = _doc_params(i)
            leak_jobs.append((cls, i, sec[kind][(c * N_PER + i) // 4], kind, size))
    base = len(C.LEAK_CLASSES) * N_PER // 4
    for c, ch in enumerate(C.SOURCE_CHANNELS):
        for i in range(N_PER):
            kind, size = _doc_params(i)
            src_jobs.append((ch, i, sec[kind][base + (c * N_PER + i) // 4], kind, size))
    with mp.Pool(a.workers) as pool:
        leaks = [] if a.outputs_only else pool.map(leak_job, leak_jobs, chunksize=4)
        outs = pool.map(source_job, src_jobs, chunksize=4)
        a1 = pool.map(attack_crop, [(o["crop"], o["kind"], o["font_px"], j) for j, o in enumerate(outs)], chunksize=4)
    from pixelproof.attacks.learned import Learned
    a2m = Learned(a.weights, alpha=a.alpha)
    per_class = {}
    for cls in C.LEAK_CLASSES if leaks else ():
        rows = [r for r in leaks if r["class"] == cls]
        per_class[cls] = {"n": len(rows), "flagged": sum(r["flagged"] for r in rows),
                          "checks": sorted({c for r in rows for c in r["failed_checks"]})}
    per_channel = {}
    for ch in C.SOURCE_CHANNELS:
        rows = [o for o in outs if o["channel"] == ch]
        per_channel[ch] = {"n": len(rows), "passed": sum(o["ok"] for o in rows),
                           "ink_outside_docs": sum(o["ink_outside"] > 0 for o in rows),
                           "width_padded": sum(o["width_padded"] for o in rows),
                           "failed_checks": sorted({c for o in rows for c in o["failed_checks"]})}
    attacks = {}
    for kind in S.TYPES:
        idx = [j for j, o in enumerate(outs) if o["kind"] == kind]
        truths = [outs[j]["secret"] for j in idx]
        p0 = [Prior(kind, SEED + j).run() for j in idx]
        p1 = [a1[j] for j in idx]
        p2 = a2m.run_batch([outs[j]["crop"] for j in idx], kind, seed=SEED)
        s0, s1, s2 = M.score(p0, truths), M.score(p1, truths), M.score(p2, truths)
        v1, v2 = M.cell_verdict(s1, s0), M.cell_verdict(s2, s0)
        # control (post hoc, PLAN.md amendment 2026-11-24): the same guesses scored against the type's secrets in a
        # shuffled order. A box that carries nothing gives the same lift against the true and the shuffled secrets.
        perm = np.random.default_rng([SEED, S.TYPES.index(kind)]).permutation(len(truths))
        shuffled = [truths[k] for k in perm]
        null = {}
        for name, p in (("a1", p1), ("a2", p2)):
            sn = M.score(p, shuffled)
            null[name] = {"char_acc_vs_shuffled": sn["char_acc"],
                          "lift_true_minus_shuffled": float(np.mean(np.array(M.score(p, truths)["per_string"])
                                                                    - np.array(sn["per_string"]))),
                          "lift_true_minus_shuffled_ci": M.bootstrap_mean_ci(
                              np.array(M.score(p, truths)["per_string"]) - np.array(sn["per_string"]))}
        attacks[kind] = {"n": len(idx), "a0": _brief(s0), "a1": _brief(s1), "a2": _brief(s2),
                         "a1_verdict": v1, "a2_verdict": v2, "verdict": M.combine(v1["verdict"], v2["verdict"]),
                         "shuffled_control": null}
    data = {"heldout_strings_sha256": {k: ledger.sha256_strings(v) for k, v in sec.items()},
            "a2_weights_sha256": ledger.sha256_file(a.weights)}
    ledger.record(a.name, {"n_per_class": N_PER, "offset": a.offset, "seed": SEED, "dpi": C.DPI,
                           "a2_alpha": a.alpha, "a1_beam": 32, "outputs_only": a.outputs_only,
                           "lossy_margin": X.LOSSY_MARGIN},
                  {"leak_classes": per_class, "outputs": per_channel, "attacks": attacks,
                   "outputs_total": len(outs), "outputs_passed": sum(o["ok"] for o in outs),
                   "ink_outside_docs": sum(o["ink_outside"] > 0 for o in outs),
                   "a2_fallbacks": a2m.fallbacks, "wall_seconds": round(time.time() - t0)}, data)
    print({k: (v["flagged"], v["n"]) for k, v in per_class.items()} if per_class else "outputs only")
    print({k: (v["passed"], v["n"], v["ink_outside_docs"]) for k, v in per_channel.items()})
    print({k: v["verdict"] for k, v in attacks.items()})


def _brief(s: dict) -> dict:
    return {k: s[k] for k in ("n", "char_acc", "exact1", "exact5")} | {"per_string": s["per_string"]}


if __name__ == "__main__":
    main()
