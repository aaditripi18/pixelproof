"""A minimal PDF writer: every byte of the output is written here, so nothing else can slip in.

pixelproof's redacted PDFs are image-only pages: one Flate-compressed RGB image per page,
drawn by a one-line content stream. No Info dictionary, no XMP, no fonts, no text, no
annotations, no thumbnails, no optional content, written in one revision. The same writer
builds the leaky test documents of E4 (with `raw` objects).
"""

from __future__ import annotations

import zlib

import numpy as np


class PDF:
    def __init__(self):
        self.objects: list[bytes] = []
        self.pages: list[int] = []

    def add(self, body: bytes) -> int:
        self.objects.append(body)
        return len(self.objects)  # object numbers start at 1

    def reserve(self) -> int:
        return self.add(b"")

    def set(self, num: int, body: bytes) -> None:
        self.objects[num - 1] = body

    def stream(self, data: bytes, extra: str = "", compress: bool = True) -> int:
        if compress:
            data = zlib.compress(data, 9)
            extra = "/Filter /FlateDecode " + extra
        return self.add(f"<< {extra}/Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream")

    def image(self, rgb: np.ndarray) -> int:
        h, w = rgb.shape[:2]
        return self.stream(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes(),
                           f"/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB "
                           f"/BitsPerComponent 8 ")

    def image_page(self, rgb: np.ndarray, dpi: float, extra_content: bytes = b"", resources: str = "",
                   page_extra: str = "") -> int:
        """A page showing `rgb` at `dpi`; extra_content is appended to the content stream (E4 leak classes)."""
        h, w = rgb.shape[:2]
        pw, ph = w * 72.0 / dpi, h * 72.0 / dpi
        img = self.image(rgb)
        content = f"q {pw:.4f} 0 0 {ph:.4f} 0 0 cm /Im0 Do Q\n".encode() + extra_content
        c = self.stream(content)
        return self.page(pw, ph, c, f"/XObject << /Im0 {img} 0 R >> {resources}", page_extra)

    def page(self, pw: float, ph: float, content: int, resources: str, page_extra: str = "") -> int:
        p = self.add(f"<< /Type /Page /Parent {{PAGES}} /MediaBox [0 0 {pw:.4f} {ph:.4f}] "
                     f"/Resources << {resources} >> /Contents {content} 0 R {page_extra}>>".encode())
        self.pages.append(p)
        return p

    def write(self, catalog_extra: str = "", trailer_extra: str = "") -> bytes:
        pages = self.add(b"")
        kids = " ".join(f"{p} 0 R" for p in self.pages)
        self.set(pages, f"<< /Type /Pages /Kids [{kids}] /Count {len(self.pages)} >>".encode())
        for p in self.pages:
            self.set(p, self.objects[p - 1].replace(b"{PAGES}", f"{pages} 0 R".encode()))
        root = self.add(f"<< /Type /Catalog /Pages {pages} 0 R {catalog_extra}>>".encode())
        out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for i, body in enumerate(self.objects, 1):
            offsets.append(len(out))
            out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(self.objects) + 1}\n0000000000 65535 f \n".encode()
        out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
        out += (f"trailer\n<< /Size {len(self.objects) + 1} /Root {root} 0 R {trailer_extra}>>\n"
                f"startxref\n{xref}\n%%EOF\n").encode()
        return bytes(out)


def image_pdf(pages: list[np.ndarray], dpi: float) -> bytes:
    pdf = PDF()
    for rgb in pages:
        pdf.image_page(rgb, dpi)
    return pdf.write()
