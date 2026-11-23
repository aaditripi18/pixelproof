"""Check a redacted file against pixelproof's definition of safe (PLAN.md, rules 1-5).

    report = verify(data, boxes=[...], secrets=["4111 ..."], dpi=200)
    report["ok"]  -> True only if every check passes

Checks (each reported with what it found):
  format      a PNG, JPEG or PDF (others are flattened by `redact`, not verified)
  metadata    PNG: only IHDR/PLTE/tRNS/IDAT/IEND chunks. JPEG: no APPn other than a bare JFIF APP0, no
              comment, no JFIF or EXIF thumbnail. PDF: no Info dictionary, XMP, thumbnails, attachments
  hidden_pdf  PDF: no text operators, fonts, annotations, forms, optional content (layers), scripts,
              and a single revision (no incremental update keeps an older version)
  secret      each given secret absent from the bytes, raw and inside every decompressed stream, in UTF-8,
              UTF-16 LE/BE, Latin-1, PDF hex strings and PDF literal strings
  regions     each given box is one solid colour, and the one-pixel ring around it is uniform
              (no ink of the secret left outside the box)
"""

from __future__ import annotations

import io
import re
import struct
import zlib

import numpy as np
from PIL import Image

from .redact import Box, _ring, background

PNG_SIG = b"\x89PNG\r\n\x1a\n"
PNG_ALLOWED = {b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND"}
PDF_FORBIDDEN = {
    "/Info": "Info dictionary (title, author and other metadata)",
    "/Metadata": "XMP metadata stream",
    "/Thumb": "page thumbnail image",
    "/EmbeddedFiles": "attached files",
    "/Annots": "annotations (e.g. an unapplied redaction mark over live text)",
    "/AcroForm": "form fields",
    "/OCProperties": "optional content (hidden layers)",
    "/JavaScript": "scripts",
    "/OpenAction": "an action run when the file opens",
    "/Font": "fonts (text drawn on the page)",
    "/Prev": "an earlier revision kept by an incremental update",
}
TEXT_OPS = re.compile(rb"(?:^|[\s\]\)>])(?:BT|Tj|TJ|Tf)(?=[\s\[\(<]|$)", re.M)


def _check(name: str, problems: list[str]) -> dict:
    return {"check": name, "ok": not problems, "detail": problems}


def file_type(data: bytes) -> str:
    if data.startswith(PNG_SIG):
        return "png"
    if data.startswith(b"\xff\xd8"):
        return "jpeg"
    if data.lstrip()[:5] == b"%PDF-":
        return "pdf"
    return "other"


# ------------------------------------------------------------------ images

def png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    out, i = [], len(PNG_SIG)
    while i + 8 <= len(data):
        n, kind = struct.unpack(">I4s", data[i:i + 8])
        out.append((kind, data[i + 8:i + 8 + n]))
        i += 12 + n
        if kind == b"IEND":
            break
    if i < len(data):
        out.append((b"<trailing bytes after IEND>", data[i:]))
    return out


def jpeg_segments(data: bytes) -> list[tuple[int, bytes]]:
    out, i = [], 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        if marker == 0xD9:
            break
        n = struct.unpack(">H", data[i + 2:i + 4])[0]
        out.append((marker, data[i + 4:i + 2 + n]))
        if marker == 0xDA:  # start of scan: entropy-coded data follows; later segments are not metadata
            break
        i += 2 + n
    return out


def metadata_problems(data: bytes, kind: str) -> list[str]:
    probs = []
    if kind == "png":
        for name, body in png_chunks(data):
            if name not in PNG_ALLOWED:
                probs.append(f"PNG chunk {name.decode('latin-1')} ({len(body)} bytes)")
    elif kind == "jpeg":
        for marker, body in jpeg_segments(data):
            if marker == 0xE0 and body.startswith(b"JFIF\x00"):
                if len(body) >= 14 and (body[12] or body[13]):
                    probs.append("JFIF thumbnail")
            elif 0xE0 <= marker <= 0xEF:
                tag = body[:12].split(b"\x00")[0].decode("latin-1", "replace")
                probs.append(f"JPEG APP{marker - 0xE0} segment ({tag or 'unnamed'}, {len(body)} bytes)"
                             + (" with an EXIF thumbnail" if _exif_has_thumbnail(body) else ""))
            elif marker == 0xFE:
                probs.append(f"JPEG comment ({len(body)} bytes)")
    return probs


def _exif_has_thumbnail(app1: bytes) -> bool:
    if not app1.startswith(b"Exif\x00\x00"):
        return False
    t = app1[6:]
    try:
        bo = "<" if t[:2] == b"II" else ">"
        off0 = struct.unpack(bo + "I", t[4:8])[0]
        n = struct.unpack(bo + "H", t[off0:off0 + 2])[0]
        ifd1 = struct.unpack(bo + "I", t[off0 + 2 + 12 * n:off0 + 6 + 12 * n])[0]
        if not ifd1:
            return False
        m = struct.unpack(bo + "H", t[ifd1:ifd1 + 2])[0]
        tags = {struct.unpack(bo + "H", t[ifd1 + 2 + 12 * k:ifd1 + 4 + 12 * k])[0] for k in range(m)}
        return 0x0201 in tags or 0x0111 in tags  # JPEGInterchangeFormat or StripOffsets
    except struct.error:
        return True  # unparseable EXIF: treat as possibly holding a thumbnail


# ------------------------------------------------------------------ PDF

STREAM = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.S)


def pdf_streams(data: bytes) -> list[bytes]:
    """Every stream body, decompressed where it is Flate-compressed (undecodable ones as they are)."""
    out = []
    for m in STREAM.finditer(data):
        body = m.group(1)
        try:
            out.append(zlib.decompress(body))
        except zlib.error:
            out.append(body)
    return out


def pdf_problems(data: bytes) -> tuple[list[str], list[str]]:
    """(metadata problems, hidden-content problems)."""
    texts = [data] + [s for s in pdf_streams(data) if not _looks_binary_image(s)]
    meta, hidden = [], []
    for key, what in PDF_FORBIDDEN.items():
        pat = re.compile(re.escape(key.encode()) + rb"(?![A-Za-z])")
        if any(pat.search(t) for t in texts):
            (meta if key in ("/Info", "/Metadata", "/Thumb", "/EmbeddedFiles") else hidden).append(f"{key}: {what}")
    eofs = data.count(b"%%EOF")
    if eofs > 1:
        hidden.append(f"{eofs} %%EOF markers: incremental updates keep earlier revisions in the file")
    for s in pdf_streams(data):
        if not _looks_binary_image(s) and TEXT_OPS.search(s):
            hidden.append("text operators in a content stream (live or invisible text)")
            break
    return meta, hidden


def _looks_binary_image(s: bytes) -> bool:
    """Decompressed image samples are not page operators; content streams are mostly printable."""
    if not s:
        return False
    sample = s[:4096]
    printable = sum(32 <= b < 127 or b in (9, 10, 13) for b in sample)
    return printable / len(sample) < 0.85


# ------------------------------------------------------------------ secrets

def encodings(secret: str) -> list[bytes]:
    forms = {secret.encode("utf-8"), secret.encode("utf-16-le"), secret.encode("utf-16-be")}
    try:
        forms.add(secret.encode("latin-1"))
    except UnicodeEncodeError:
        pass
    for raw in (secret.encode("utf-8"), b"\xfe\xff" + secret.encode("utf-16-be"), secret.encode("utf-16-be")):
        forms.add(raw.hex().encode())
        forms.add(raw.hex().upper().encode())
    lit = secret.encode("utf-8").replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
    forms.add(lit)
    return [f for f in forms if f]


def secret_problems(data: bytes, kind: str, secrets: list[str]) -> list[str]:
    blobs = [("file bytes", data)]
    if kind == "pdf":
        blobs += [("a decompressed PDF stream", s) for s in pdf_streams(data)]
    elif kind == "png":
        for name, body in png_chunks(data):
            if name in (b"zTXt", b"iTXt", b"iCCP"):
                for k in range(len(body)):
                    try:
                        blobs.append((f"PNG {name.decode()} chunk", zlib.decompress(body[k:])))
                        break
                    except zlib.error:
                        continue
    probs = []
    for sec in secrets:
        for where, blob in blobs:
            if any(f in blob for f in encodings(sec)):
                probs.append(f"secret {sec[:4]}... found in {where}")
                break
    return probs


# ------------------------------------------------------------------ regions

def pdf_rasters(data: bytes, dpi: float) -> list[np.ndarray]:
    """Each page's pixels: an image-only page (one image object, as pixelproof writes) gives its image exactly;
    any other page is rendered at `dpi`."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(data)
    out = []
    try:
        for i in range(len(doc)):
            page = doc[i]
            objs = list(page.get_objects())
            if len(objs) == 1 and objs[0].type == pdfium.raw.FPDF_PAGEOBJ_IMAGE:
                a = objs[0].get_bitmap(render=False).to_numpy()
                if a.ndim == 2 or a.shape[2] == 1:
                    a = np.repeat(a.reshape(a.shape[0], a.shape[1], 1), 3, axis=2)
                else:
                    a = a[..., 2::-1]  # pdfium bitmaps are BGR(A)
                out.append(np.ascontiguousarray(a, dtype=np.uint8))
            else:
                out.append(np.asarray(page.render(scale=dpi / 72.0).to_pil().convert("RGB")).copy())
    finally:
        doc.close()
    return out


def raster(data: bytes, kind: str, dpi: float) -> list[np.ndarray]:
    if kind == "pdf":
        return pdf_rasters(data, dpi)
    with Image.open(io.BytesIO(data)) as im:
        return [np.asarray(im.convert("RGB")).copy()]


def region_problems(pages: list[np.ndarray], boxes: dict[int, list[Box]], tol: int) -> list[str]:
    probs = []
    for p, bs in boxes.items():
        img = pages[p]
        for b in bs:
            b = b.clip(img.shape[1], img.shape[0])
            region = img[b.y:b.y + b.h, b.x:b.x + b.w].reshape(-1, img.shape[2])
            if region.size == 0:
                probs.append(f"page {p} box {b}: empty or outside the image")
                continue
            if not (region == region[0]).all():
                probs.append(f"page {p} box {b}: not one solid colour ({len(np.unique(region, axis=0))} colours: "
                             f"pixelated, blurred or partly covered)")
            ring = _ring(img, b)
            if len(ring) and (np.abs(ring.astype(int) - background(ring)) > tol).any():
                probs.append(f"page {p} box {b}: ink touches the box edge (the secret may extend outside it)")
    return probs


def verify(data: bytes, boxes=None, secrets: list[str] | None = None, dpi: float = 200, tol: int = 0) -> dict:
    """`boxes`: list of Box (image) or {page: [Box]} in pixels of the image / of pages rendered at `dpi`."""
    kind = file_type(data)
    checks = [_check("format", [] if kind != "other" else ["not a PNG, JPEG or PDF"])]
    if kind == "pdf":
        meta, hidden = pdf_problems(data)
        checks += [_check("metadata", meta), _check("hidden_pdf", hidden)]
    else:
        checks.append(_check("metadata", metadata_problems(data, kind)))
    if secrets:
        checks.append(_check("secret", secret_problems(data, kind, secrets)))
    if boxes:
        per_page = boxes if isinstance(boxes, dict) else {0: boxes}
        checks.append(_check("regions", region_problems(raster(data, kind, dpi), per_page, tol)))
    return {"file_type": kind, "ok": all(c["ok"] for c in checks), "checks": checks}
