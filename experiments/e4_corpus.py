"""E4's synthetic documents (PLAN.md E4 and the deviation of 2026-11-23 (2)).

A document is a short form: four "Label: value" lines, one of them holding the secret as
its value at the end of the line. Image documents are rendered with the main font; PDF
documents use Helvetica text (not embedded, as most generated PDFs). Everything is built
from scratch here, so every channel a leak can take is planted deliberately.

leak_case(cls, ...)   one document of a leak class (H9: verify must flag it)
source_doc(ch, ...)   one source carrying a channel with the secret visible (to be redacted)
"""

from __future__ import annotations

import io
import math
import re
import struct
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from pixelproof import ops, redact as X, render as R
from pixelproof.pdfwrite import PDF

LABELS = {"digits": "Card number:", "hex": "API key:", "email": "Email:", "name": "Name:"}
FILLERS = ["Status: approved", "Date: 2026-11-23", "Branch: Riverside", "Ticket: open", "Plan: standard"]
LEAK_CLASSES = ("png_text_chunk", "jpeg_exif_thumbnail", "png_xmp", "pdf_rect_over_text", "pdf_redact_annotation",
                "pdf_ocr_layer", "pdf_thumbnail", "pdf_incremental_update", "pdf_info", "pdf_hidden_layer",
                "pdf_glyph_positions", "mosaic_4px", "blur_sigma_1", "box_leaves_ink")
SOURCE_CHANNELS = ("png_text_chunk", "jpeg_exif_thumbnail", "png_xmp", "pdf_text", "pdf_text_annotation",
                   "pdf_ocr_layer", "pdf_thumbnail", "pdf_incremental_update", "pdf_info", "pdf_hidden_layer")
DPI = 200
PT_FOR_PX = {12: 9, 16: 12, 20: 15, 28: 21}  # PDF font size (pt) for an image font size (px)


@dataclass
class ImageDoc:
    rgb: np.ndarray
    clean: np.ndarray  # the same page without the secret: rgb != clean marks the secret's ink
    box: X.Box  # the secret's text box (pen start, advance width, line height)
    theme: str


def _lines(kind: str, secret: str, rng) -> tuple[list[str], int]:
    fill = list(rng.permutation(FILLERS))[:3]
    at = int(rng.integers(4))
    lines = fill[:at] + [f"{LABELS[kind]} {secret}"] + fill[at:]
    return lines, at


def image_doc(kind: str, secret: str, size: int, rng, font_id: str = R.MAIN_FONT, theme: str | None = None) -> ImageDoc:
    theme = theme or ("light" if rng.random() < 0.5 else "dark")
    lines, at = _lines(kind, secret, rng)
    asc, desc = R.font(font_id, size).getmetrics()
    lh, margin = int(round(1.8 * size)), 2 * size
    q = 2 * (asc + desc)
    width = margin + max(R.text_width(t, font_id, size) for t in lines) + 3 * q
    height = 2 * margin + len(lines) * lh
    fg, bg = R.THEMES[theme]

    def page(with_secret: bool) -> np.ndarray:
        img = np.full((height, width), bg, np.uint8)
        for i, t in enumerate(lines):
            if i == at and not with_secret:
                t = LABELS[kind]
            crop = R.render(t, font_id, size, theme, R.Layout(0, 0, 0, 0))
            y = margin + i * lh
            img[y:y + crop.shape[0], margin:margin + crop.shape[1]] = crop
        return np.repeat(img[..., None], 3, axis=2)

    x0 = margin + int(math.floor(R.font(font_id, size).getlength(LABELS[kind] + " ")))
    box = X.Box(x0, margin + at * lh, R.text_width(secret, font_id, size) + 1, asc + desc)
    return ImageDoc(page(True), page(False), box, theme)


def user_box(b: X.Box, rng, jitter: int = 2) -> X.Box:
    """An imprecise selection: each side moved inward by 0-jitter px."""
    l, t, r, d = (int(v) for v in rng.integers(0, jitter + 1, 4))
    return X.Box(b.x + l, b.y + t, max(1, b.w - l - r), max(1, b.h - t - d))


def png(rgb: np.ndarray, info: PngInfo | None = None) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG", pnginfo=info)
    return buf.getvalue()


def jpeg(rgb: np.ndarray, quality: int = 95) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def with_exif_thumbnail(main_jpeg: bytes, thumb_rgb: np.ndarray) -> bytes:
    """Insert an EXIF APP1 segment whose IFD1 holds a JPEG thumbnail (as cameras and editors write)."""
    thumb = jpeg(thumb_rgb, 85)
    ifd0 = struct.pack("<H", 0) + struct.pack("<I", 8 + 2 + 4)  # no IFD0 entries; IFD1 follows
    ifd1_off = 8 + len(ifd0)
    data_off = ifd1_off + 2 + 2 * 12 + 4
    ifd1 = struct.pack("<H", 2) + struct.pack("<HHII", 0x0201, 4, 1, data_off) + \
        struct.pack("<HHII", 0x0202, 4, 1, len(thumb)) + struct.pack("<I", 0)
    tiff = b"II*\x00" + struct.pack("<I", 8) + ifd0 + ifd1 + thumb
    app1 = b"Exif\x00\x00" + tiff
    seg = b"\xff\xe1" + struct.pack(">H", len(app1) + 2) + app1
    return main_jpeg[:2] + seg + main_jpeg[2:]


def thumbnail(rgb: np.ndarray, width: int = 320) -> np.ndarray:
    h, w = rgb.shape[:2]
    return np.asarray(Image.fromarray(rgb).resize((width, max(1, round(h * width / w))), Image.LANCZOS))


def xmp(secret: str) -> str:
    return ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:description>'
            f'{secret}</dc:description></rdf:Description></rdf:RDF></x:xmpmeta>')


# ------------------------------------------------------------------ PDF documents

def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


@dataclass
class PdfDoc:
    lines: list[str]
    at: int
    pt: float
    width: float
    height: float
    secret: str
    kind: str
    extras: dict = field(default_factory=dict)

    def y(self, i: int) -> float:  # baseline of line i (PDF origin bottom-left)
        return self.height - 36 - (i + 1) * 1.8 * self.pt

    def text_ops(self, with_secret: bool = True, render_mode: int = 0) -> bytes:
        out = [f"BT /F1 {self.pt} Tf {render_mode} Tr"]
        for i, t in enumerate(self.lines):
            if i == self.at and not with_secret:
                t = LABELS[self.kind]
            out.append(f"1 0 0 1 36 {self.y(i):.2f} Tm ({esc(t)}) Tj")
        out.append("ET")
        return ("\n".join(out) + "\n").encode()


def pdf_doc(kind: str, secret: str, size: int, rng) -> PdfDoc:
    lines, at = _lines(kind, secret, rng)
    pt = PT_FOR_PX[size]
    # Helvetica is wider than nothing: 0.6 em per character bounds every line here; plus room for padding
    width = 72 + max(len(t) for t in lines) * 0.6 * pt + 8 * pt
    height = 72 + len(lines) * 1.8 * pt
    return PdfDoc(lines, at, pt, round(width, 2), round(height, 2), secret, kind)


FONT = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"


def pdf_text(d: PdfDoc, extra_content: bytes = b"", page_extra: str = "", with_secret: bool = True,
             catalog_extra: str = "", trailer_obj: bytes | None = None, extra_resources: str = "",
             pre=None) -> bytes:
    p = PDF()
    f = p.add(FONT)
    ctx = pre(p) if pre else {}
    content = p.stream(d.text_ops(with_secret) + extra_content)
    p.page(d.width, d.height, content, f"/Font << /F1 {f} 0 R >> {extra_resources.format(**ctx)}",
           page_extra.format(**ctx))
    trailer = ""
    if trailer_obj is not None:
        trailer = f"/Info {p.add(trailer_obj)} 0 R"
    return p.write(catalog_extra.format(**ctx), trailer)


def secret_rect(data: bytes, secret: str) -> tuple[float, float, float, float]:
    """The secret's box in points, PDF coordinates (x0, y0 bottom, x1, y1)."""
    boxes = X.find_text_boxes(data, re.escape(secret))[0]
    x, ytop, w, h = boxes[0]
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(data)
    ph = doc[0].get_height()
    doc.close()
    return x, ph - ytop - h, x + w, ph - ytop


def raster(data: bytes) -> np.ndarray:
    return X.pdf_pages(data, DPI)[0]


def incremental(base: bytes, new_page_rgb: np.ndarray, page_num: int, root: int) -> bytes:
    """Append a revision that replaces page `page_num`'s content with an image (the old text stays in the file)."""
    size = int(re.findall(rb"/Size (\d+)", base)[-1])
    prev = int(re.findall(rb"startxref\s+(\d+)", base)[-1])
    h, w = new_page_rgb.shape[:2]
    pw, ph = w * 72 / DPI, h * 72 / DPI
    import zlib
    img = zlib.compress(new_page_rgb.tobytes(), 9)
    content = zlib.compress(f"q {pw:.4f} 0 0 {ph:.4f} 0 0 cm /Im0 Do Q\n".encode(), 9)
    parent = int(re.search(rb"/Parent (\d+) 0 R", base).group(1))
    objs = {
        size: f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 "
              f"/Filter /FlateDecode /Length {len(img)} >>\nstream\n".encode() + img + b"\nendstream",
        size + 1: f"<< /Filter /FlateDecode /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream",
        page_num: f"<< /Type /Page /Parent {parent} 0 R /MediaBox [0 0 {pw:.4f} {ph:.4f}] "
                  f"/Resources << /XObject << /Im0 {size} 0 R >> >> /Contents {size + 1} 0 R >>".encode(),
    }
    out = bytearray(base)
    offs = {}
    for n in sorted(objs):
        offs[n] = len(out)
        out += f"{n} 0 obj\n".encode() + objs[n] + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n"
    for n in sorted(objs):
        out += f"{n} 1\n{offs[n]:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {size + 2} /Root {root} 0 R /Prev {prev} >>\nstartxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


def _root_and_page(data: bytes) -> tuple[int, int]:
    root = int(re.findall(rb"/Root (\d+) 0 R", data)[-1])
    page = int(re.search(rb"(\d+) 0 obj\n<< /Type /Page ", data).group(1))
    return root, page


def _redacted_raster(data: bytes, secret: str) -> tuple[np.ndarray, list[X.Box]]:
    s = DPI / 72
    boxes = X.find_text_boxes(data, re.escape(secret))[0]
    px = [X.Box(int(math.floor(x * s)), int(math.floor(y * s)), int(math.ceil((x + w) * s) - math.floor(x * s)),
                int(math.ceil((y + h) * s) - math.floor(y * s))) for x, y, w, h in boxes]
    rgb = raster(data)
    used = X.place(rgb, px)
    return X.fill(rgb, used), used


def image_only_pdf(rgb: np.ndarray, page_extra: str = "", catalog_extra: str = "", trailer_obj: bytes | None = None,
                   pre=None, extra_content: bytes = b"", extra_resources: str = "") -> bytes:
    p = PDF()
    ctx = pre(p) if pre else {}
    p.image_page(rgb, DPI, extra_content, extra_resources.format(**ctx), page_extra.format(**ctx))
    trailer = f"/Info {p.add(trailer_obj)} 0 R" if trailer_obj is not None else ""
    return p.write(catalog_extra.format(**ctx), trailer)


# ------------------------------------------------------------------ the 14 leak classes (H9)

def leak_case(cls: str, kind: str, secret: str, size: int, rng) -> dict:
    """{"data": bytes, "boxes": verify boxes or None, "secret": str, "tol": int}"""
    if cls in ("png_text_chunk", "jpeg_exif_thumbnail", "png_xmp", "mosaic_4px", "blur_sigma_1", "box_leaves_ink"):
        d = image_doc(kind, secret, size, rng)
        used = X.place(d.rgb, [d.box])
        red = X.fill(d.rgb, used)
        tol = 0
        if cls == "png_text_chunk":
            info = PngInfo()
            info.add_text("Comment", secret)
            data = png(red, info)
        elif cls == "png_xmp":
            info = PngInfo()
            info.add_itxt("XML:com.adobe.xmp", xmp(secret))
            data = png(red, info)
        elif cls == "jpeg_exif_thumbnail":
            data, tol = with_exif_thumbnail(jpeg(red), thumbnail(d.rgb)), X.JPEG_TOL
        elif cls in ("mosaic_4px", "blur_sigma_1"):
            g = d.rgb[..., 0].copy()
            b = used[0]
            region = g[b.y:b.y + b.h, b.x:b.x + b.w]
            g[b.y:b.y + b.h, b.x:b.x + b.w] = ops.mosaic(region, 4) if cls == "mosaic_4px" else ops.blur(region, 1.0)
            data = png(np.repeat(g[..., None], 3, axis=2))
        else:  # box_leaves_ink: a tight box shrunk until ink of the secret shows outside it
            ink = (d.rgb != d.clean).any(axis=2)
            b = d.box
            for k in range(1, b.h // 2):
                t = X.Box(b.x + 1, b.y + k, b.w - 2, b.h - 2 * k)
                inside = np.zeros_like(ink)
                inside[t.y:t.y + t.h, t.x:t.x + t.w] = True
                if (ink & ~inside).sum() > 0:
                    break
            used = [t]
            data = png(X.fill(d.rgb, used))
        return {"data": data, "boxes": used, "secret": secret, "tol": tol}

    d = pdf_doc(kind, secret, size, rng)
    base = pdf_text(d)
    x0, y0, x1, y1 = secret_rect(base, secret)
    rect = f"{x0 - 1:.2f} {y0 - 1:.2f} {x1 - x0 + 2:.2f} {y1 - y0 + 2:.2f}"
    if cls == "pdf_rect_over_text":
        data = pdf_text(d, f"0 g {rect} re f\n".encode())
    elif cls == "pdf_redact_annotation":
        data = pdf_text(d, page_extra="/Annots [{annot} 0 R]", pre=lambda p: {"annot": p.add(
            f"<< /Type /Annot /Subtype /Redact /Rect [{x0:.2f} {y0:.2f} {x1:.2f} {y1:.2f}] /IC [0 0 0] >>".encode())})
    elif cls == "pdf_ocr_layer":
        red, _ = _redacted_raster(base, secret)
        p = PDF()
        f = p.add(FONT)
        scale = (red.shape[1] * 72 / DPI) / d.width
        ocr = b"q " + f"{scale:.6f} 0 0 {scale:.6f} 0 0 cm\n".encode() + d.text_ops(True, 3) + b"Q\n"
        p.image_page(red, DPI, ocr, f"/Font << /F1 {f} 0 R >>")
        data = p.write()
    elif cls == "pdf_thumbnail":
        red, _ = _redacted_raster(base, secret)
        full = thumbnail(raster(base), 200)
        data = image_only_pdf(red, page_extra="/Thumb {thumb} 0 R", pre=lambda p: {"thumb": p.image(full)})
    elif cls == "pdf_incremental_update":
        red, _ = _redacted_raster(base, secret)
        root, page = _root_and_page(base)
        data = incremental(base, red, page, root)
    elif cls == "pdf_info":
        red, _ = _redacted_raster(base, secret)
        data = image_only_pdf(red, trailer_obj=f"<< /Title ({esc(secret)}) >>".encode())
    elif cls == "pdf_hidden_layer":
        red, _ = _redacted_raster(base, secret)
        hidden = f"/OC /oc1 BDC BT /F1 {d.pt} Tf 36 {d.y(d.at):.2f} Td ({esc(secret)}) Tj ET EMC\n".encode()

        def pre(p):
            return {"ocg": p.add(b"<< /Type /OCG /Name (notes) >>"), "font": p.add(FONT)}
        data = image_only_pdf(red, extra_content=hidden, pre=pre,
                              extra_resources="/Properties << /oc1 {ocg} 0 R >> /Font << /F1 {font} 0 R >>",
                              catalog_extra="/OCProperties << /OCGs [{ocg} 0 R] /D << /OFF [{ocg} 0 R] >> >>")
    elif cls == "pdf_glyph_positions":
        # the secret's characters are removed, but the line keeps the gap they occupied (Bland et al. 2023)
        gap = (x1 - x0) / d.pt * 1000
        lines = list(d.lines)
        label = LABELS[kind]
        lines[d.at] = label
        d2 = PdfDoc(lines, d.at, d.pt, d.width, d.height, secret, kind)
        tj = f"BT /F1 {d.pt} Tf 1 0 0 1 36 {d.y(d.at):.2f} Tm [({esc(label)} ) {-gap:.1f} (.)] TJ ET\n".encode()
        ops_ = d2.text_ops(True).replace(f"({esc(label)}) Tj".encode(), b"")
        p = PDF()
        f = p.add(FONT)
        c = p.stream(ops_ + tj + f"0 g {rect} re f\n".encode())
        p.page(d.width, d.height, c, f"/Font << /F1 {f} 0 R >>")
        data = p.write()
    else:
        raise ValueError(cls)
    return {"data": data, "boxes": None, "secret": secret, "tol": 0}


# ------------------------------------------------------------------ sources for the 500 redactions (H9, H10)

def source_doc(ch: str, kind: str, secret: str, size: int, rng) -> dict:
    """A document with the secret visible plus one leak channel.

    Returns {"data", "user_boxes" (images: pixels) or "find" (PDFs: regex), "clean" (ground truth raster without
    the secret, at the raster the redactor works on), "font_px" (text size in output pixels)}.
    """
    if ch in ("png_text_chunk", "jpeg_exif_thumbnail", "png_xmp"):
        d = image_doc(kind, secret, size, rng)
        if ch == "png_text_chunk":
            info = PngInfo()
            info.add_text("Comment", secret)
            data = png(d.rgb, info)
            clean = d.clean
        elif ch == "png_xmp":
            info = PngInfo()
            info.add_itxt("XML:com.adobe.xmp", xmp(secret))
            data = png(d.rgb, info)
            clean = d.clean
        else:
            data = with_exif_thumbnail(jpeg(d.rgb), thumbnail(d.rgb))
            clean = d.clean
        return {"data": data, "user_boxes": [user_box(d.box, rng)], "clean": clean, "orig": d.rgb, "font_px": size,
                "image": True}
    d = pdf_doc(kind, secret, size, rng)
    base = pdf_text(d)
    clean_pdf = pdf_text(d, with_secret=False)
    x0, y0, x1, y1 = secret_rect(base, secret)
    if ch == "pdf_text":
        data = base
    elif ch == "pdf_text_annotation":
        data = pdf_text(d, page_extra="/Annots [{annot} 0 R]", pre=lambda p: {"annot": p.add(
            f"<< /Type /Annot /Subtype /Square /Rect [{x0:.2f} {y0:.2f} {x1:.2f} {y1:.2f}] "
            f"/Contents ({esc(secret)}) >>".encode())})
    elif ch == "pdf_ocr_layer":
        rgb = raster(base)
        p = PDF()
        f = p.add(FONT)
        scale = (rgb.shape[1] * 72 / DPI) / d.width
        ocr = b"q " + f"{scale:.6f} 0 0 {scale:.6f} 0 0 cm\n".encode() + d.text_ops(True, 3) + b"Q\n"
        p.image_page(rgb, DPI, ocr, f"/Font << /F1 {f} 0 R >>")
        data = p.write()
        p2 = PDF()
        p2.image_page(raster(clean_pdf), DPI)
        clean_pdf = p2.write()
    elif ch == "pdf_thumbnail":
        data = pdf_text(d, page_extra="/Thumb {thumb} 0 R", pre=lambda p: {"thumb": p.image(thumbnail(raster(base), 200))})
    elif ch == "pdf_incremental_update":
        old = PdfDoc([*d.lines[:d.at], f"{LABELS[kind]} {secret} (draft)", *d.lines[d.at + 1:]], d.at, d.pt, d.width,
                     d.height, secret, kind)
        first = pdf_text(old)
        root, page = _root_and_page(first)
        size_ = int(re.findall(rb"/Size (\d+)", first)[-1])
        prev = int(re.findall(rb"startxref\s+(\d+)", first)[-1])
        import zlib
        content = zlib.compress(d.text_ops(True), 9)
        font_obj = int(re.search(rb"/F1 (\d+) 0 R", first).group(1))
        parent = int(re.search(rb"/Parent (\d+) 0 R", first).group(1))
        objs = {size_: f"<< /Filter /FlateDecode /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream",
                page: f"<< /Type /Page /Parent {parent} 0 R /MediaBox [0 0 {d.width:.4f} {d.height:.4f}] /Resources << "
                      f"/Font << /F1 {font_obj} 0 R >> >> /Contents {size_} 0 R >>".encode()}
        out = bytearray(first)
        offs = {}
        for n in sorted(objs):
            offs[n] = len(out)
            out += f"{n} 0 obj\n".encode() + objs[n] + b"\nendobj\n"
        xref = len(out)
        out += b"xref\n" + b"".join(f"{n} 1\n{offs[n]:010d} 00000 n \n".encode() for n in sorted(objs))
        out += f"trailer\n<< /Size {size_ + 1} /Root {root} 0 R /Prev {prev} >>\nstartxref\n{xref}\n%%EOF\n".encode()
        data = bytes(out)
    elif ch == "pdf_info":
        data = pdf_text(d, trailer_obj=f"<< /Title ({esc(secret)}) /Author (Records office) >>".encode())
    elif ch == "pdf_hidden_layer":
        # in the bottom margin, below every visible line
        hidden = f"/OC /oc1 BDC BT /F1 {d.pt} Tf 36 12 Td (note: {esc(secret)}) Tj ET EMC\n"
        data = pdf_text(d, hidden.encode(), pre=lambda p: {"ocg": p.add(b"<< /Type /OCG /Name (notes) >>")},
                        extra_resources="/Properties << /oc1 {ocg} 0 R >>",
                        catalog_extra="/OCProperties << /OCGs [{ocg} 0 R] /D << /OFF [{ocg} 0 R] >> >>")
    else:
        raise ValueError(ch)
    return {"data": data, "find": re.escape(secret), "clean": raster(clean_pdf), "orig": raster(data),
            "font_px": d.pt * DPI / 72, "image": False}
