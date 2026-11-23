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
