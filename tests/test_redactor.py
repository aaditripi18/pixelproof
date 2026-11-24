import io
import re

import numpy as np
import pytest
from PIL import Image

from experiments import e4_corpus as C
from pixelproof import cli, redact as X, render as R, strings as S, verify as V
from pixelproof.pdfwrite import PDF, image_pdf


def _doc(kind="name", text=None, size=20, theme="light", tail=""):
    secret = text or S.stream(kind, "dev", 1, offset=3)[0]
    rng = np.random.default_rng(0)
    d = C.image_doc(kind, secret, size, rng, theme=theme)
    return d, secret


def test_png_output_holds_pixels_only():
    d, secret = _doc()
    out, used = X.redact_image(C.png(d.rgb), [d.box])
    assert [n for n, _ in V.png_chunks(out)] == [b"IHDR", b"IDAT", b"IEND"]
    px = np.asarray(Image.open(io.BytesIO(out)))
    b = used[0]
    assert (px[b.y:b.y + b.h, b.x:b.x + b.w] == 0).all()


def test_growth_covers_descenders_and_padding_uses_the_quantum():
    d, secret = _doc("name", "Peggy Gray", 28)
    tight = X.Box(d.box.x, d.box.y + 4, d.box.w, d.box.h - 10)  # cuts off the descenders of g and y
    used = X.place(d.rgb, [tight])[0]
    ink = (d.rgb != d.clean).any(axis=2)
    inside = np.zeros_like(ink)
    inside[used.y:used.y + used.h, used.x:used.x + used.w] = True
    assert ink.sum() > 0 and not (ink & ~inside).any()
    assert used.w % int(round(X.QUANTUM_PER_HEIGHT * used.h)) == 0


def test_padding_never_covers_a_following_word():
    def page(text):
        img = np.full((60, 500, 3), 250, np.uint8)
        line = R.render(text, "liberation_sans", 20, "light", R.Layout(0, 0, 0, 0))
        img[10:10 + line.shape[0], 10:10 + line.shape[1]] = line[..., None]
        return img, line.shape[0]
    img, h = page("Name: Ann Lee  ref")
    without_ref, _ = page("Name: Ann Lee")
    x0 = 10 + int(R.font("liberation_sans", 20).getlength("Name: "))
    box = X.Box(x0, 10, R.text_width("Ann Lee", "liberation_sans", 20), h)
    rep = []
    used = X.place(img, [box], report=rep)[0]
    ref_ink = (img != without_ref).any(axis=2)
    assert ref_ink.sum() > 0 and not ref_ink[used.y:used.y + used.h, used.x:used.x + used.w].any()
    assert rep[0]["width_padded"] is False and rep[0]["ink_cleared"]


def test_flattening_alpha_and_palette():
    rgba = np.zeros((10, 10, 4), np.uint8)
    rgba[..., 3] = 0
    out = X.to_rgb(Image.fromarray(rgba, "RGBA"))
    assert (out == 255).all()  # transparent -> white, not the hidden colour channels


@pytest.mark.parametrize("cls", C.LEAK_CLASSES)
def test_verify_flags_every_leak_class(cls):
    rng = np.random.default_rng(1)
    for kind, size in (("digits", 12), ("email", 28)):
        secret = S.stream(kind, "dev", 2, offset=5)[1]
        case = C.leak_case(cls, kind, secret, size, rng)
        assert not V.verify(case["data"], case["boxes"], [secret], C.DPI, case["tol"])["ok"], (cls, kind)


@pytest.mark.parametrize("ch", C.SOURCE_CHANNELS)
def test_redacting_each_channel_passes_verify_and_covers_the_ink(ch):
    rng = np.random.default_rng(2)
    kind, size = ("hex", 16) if ch.startswith(("png", "jpeg")) else ("name", 20)
    secret = S.stream(kind, "dev", 2, offset=6)[1]
    src = C.source_doc(ch, kind, secret, size, rng)
    if src["image"]:
        out, used = X.redact_image(src["data"], src["user_boxes"])
        boxes, tol = {0: used}, (X.JPEG_TOL if ch.startswith("jpeg") else 0)
        rep = V.verify(out, used, [secret], C.DPI, tol)
    else:
        out, boxes = X.redact_pdf(src["data"], X.find_text_boxes(src["data"], src["find"]), C.DPI)
        rep = V.verify(out, boxes, [secret], C.DPI)
    assert rep["ok"], rep
    ink = (src["orig"].astype(int) != src["clean"].astype(int)).any(axis=2)
    inside = np.zeros(ink.shape, bool)
    for b in boxes[0]:
        inside[b.y:b.y + b.h, b.x:b.x + b.w] = True
    assert ink.sum() > 0 and not (ink & ~inside).any()


def test_pdfwrite_is_minimal_and_exact():
    rgb = np.random.default_rng(0).integers(0, 256, (37, 53, 3), dtype=np.uint8)
    data = image_pdf([rgb, rgb[::-1]], 150)
    meta, hidden = V.pdf_problems(data)
    assert meta == [] and hidden == [] and data.count(b"%%EOF") == 1
    pages = V.pdf_rasters(data, 150)
    assert np.array_equal(pages[0], rgb) and np.array_equal(pages[1], rgb[::-1])


def test_secret_encodings_are_found():
    s = "Ann (Lee)"
    for form in V.encodings(s):
        assert V.secret_problems(b"xx" + form + b"yy", "other", [s])
    p = PDF()
    p.stream(b"<" + "Ann (Lee)".encode("utf-16-be").hex().encode() + b"> Tj")
    assert V.secret_problems(p.write(), "pdf", [s])
    assert not V.secret_problems(b"nothing here", "other", [s])


def test_jfif_thumbnail_and_comment_flagged():
    buf = io.BytesIO()
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(buf, "JPEG")
    j = buf.getvalue()
    assert V.metadata_problems(j, "jpeg") == []
    with_comment = j[:2] + b"\xff\xfe\x00\x06hi!!" + j[2:]
    assert any("comment" in p for p in V.metadata_problems(with_comment, "jpeg"))


def test_cli_redact_and_verify(tmp_path, capsys):
    d, secret = _doc("digits", None, 16)
    src = tmp_path / "in.png"
    src.write_bytes(C.png(d.rgb))
    b = d.box
    out = tmp_path / "out.png"
    assert cli.main(["redact", str(src), str(out), "--box", f"{b.x},{b.y},{b.w},{b.h}", "--secret", secret]) == 0
    assert "verified: safe" in capsys.readouterr().out
    # the source itself fails: the secret's region is not solid
    assert cli.main(["verify", str(src), "--box", f"{b.x},{b.y},{b.w},{b.h}"]) == 1
    assert cli.main(["redact", str(src), str(out)]) == 2  # no box
    pdf = tmp_path / "in.pdf"
    doc = C.pdf_doc("email", "ann.lee@example.org", 16, np.random.default_rng(0))
    pdf.write_bytes(C.pdf_text(doc))
    assert cli.main(["redact", str(pdf), str(tmp_path / "out.pdf"), "--find", re.escape("ann.lee@example.org")]) == 0
    assert b"ann.lee" not in (tmp_path / "out.pdf").read_bytes()


def test_jpeg_sources_leave_no_ink_outside():
    """Regression (E4): faint anti-aliased ink within the JPEG tolerance stayed 1 px outside the box."""
    rng = np.random.default_rng(7)
    for i, (kind, size) in enumerate([("digits", 20), ("hex", 20), ("name", 12), ("email", 16), ("digits", 12),
                                      ("email", 28), ("digits", 16), ("hex", 28)]):
        secret = S.stream(kind, "dev", 10, offset=12)[i]
        src = C.source_doc("jpeg_exif_thumbnail", kind, secret, size, rng)
        out, used = X.redact_image(src["data"], src["user_boxes"])
        ink = (src["orig"].astype(int) != src["clean"].astype(int)).any(axis=2)
        inside = np.zeros(ink.shape, bool)
        for b in used:
            inside[b.y:b.y + b.h, b.x:b.x + b.w] = True
        assert not (ink & ~inside).any(), (kind, size)
