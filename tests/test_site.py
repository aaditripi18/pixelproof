import html
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


def _build():
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "build_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_is_deterministic_and_matches_the_committed_site():
    b = _build()
    d = json.loads((SITE / "data.json").read_text(encoding="utf-8"))
    assert b.build_index(d) == (SITE / "index.html").read_text(encoding="utf-8")
    assert b.build_redact(d) == (SITE / "redact.html").read_text(encoding="utf-8")
    assert b.vercel_json() == (SITE / "vercel.json").read_text(encoding="utf-8")


def test_every_page_has_the_csp_and_loads_nothing_external():
    for page in ("index.html", "redact.html"):
        text = (SITE / page).read_text(encoding="utf-8")
        assert "connect-src 'none'" in text and "default-src 'none'" in text
        for src in re.findall(r'<(?:script|link)[^>]+(?:src|href)="([^"]+)"', text):
            assert not src.startswith(("http:", "https:", "//")), src
        assert 'style="' not in text  # the CSP has no 'unsafe-inline'
    headers = json.loads((SITE / "vercel.json").read_text(encoding="utf-8"))["headers"][0]["headers"]
    csp = next(h["value"] for h in headers if h["key"] == "Content-Security-Policy")
    assert "frame-ancestors 'none'" in csp and "connect-src 'none'" in csp


def test_assets_referenced_by_pages_exist():
    for page in ("index.html", "redact.html"):
        text = (SITE / page).read_text(encoding="utf-8")
        for ref in re.findall(r'(?:src|href)="((?:assets|engine)/[^"]+)"', text):
            assert (SITE / ref).exists(), ref


def test_hero_images_are_made_by_pixelproof_and_match_the_committed_ones():
    b = _build()
    d = json.loads((SITE / "data.json").read_text(encoding="utf-8"))
    imgs = b.demo_images(d)
    assert set(imgs) == {name for name, _, _ in b.DEMO_ROWS}
    for name, png in imgs.items():
        assert b.same_pixels(png, (SITE / "assets" / f"demo-{name}.png").read_bytes()), name
        assert png.startswith(b"\x89PNG") and b"tEXt" not in png and b"eXIf" not in png
    assert b.demo_verified()  # the hero's solid-fill row passes pixelproof verify with the secret


def test_hero_secret_is_synthetic():
    b = _build()
    text = b.demo_text()
    digits = [int(c) for c in text if c.isdigit()][::-1]
    total = sum(x if i % 2 == 0 else (2 * x - 9 if 2 * x > 9 else 2 * x) for i, x in enumerate(digits))
    assert len(digits) == 16 and total % 10 != 0  # card-like, but fails the Luhn check


def test_fonts_are_served_locally_with_their_licences():
    css = (SITE / "assets" / "style.css").read_text(encoding="utf-8")
    for f in re.findall(r'url\("([^"]+)"\)', css):
        assert (SITE / "assets" / f).exists(), f
    for name in ("inter", "newsreader", "jetbrains-mono"):
        assert "SIL Open Font License" in (SITE / "assets" / "fonts" / f"OFL-{name}.txt").read_text(encoding="utf-8")
    headers = json.loads((SITE / "vercel.json").read_text(encoding="utf-8"))["headers"][0]["headers"]
    csp = next(h["value"] for h in headers if h["key"] == "Content-Security-Policy")
    assert "font-src 'self'" in csp


def test_every_number_on_the_index_comes_from_data():
    b = _build()
    d = json.loads((SITE / "data.json").read_text(encoding="utf-8"))
    page = b.build_index(d)
    assert f"{len(d['map'])} mosaic and blur settings" in page
    for h in d["hypotheses"]:
        assert html.escape(h["evidence"], quote=True) in page
    d2 = json.loads(json.dumps(d))
    d2["e4_redactor"]["flagged"] = 699  # a changed ledger changes the page
    assert b.build_index(d2) != page
