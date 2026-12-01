"""Build the static site from site/data.json (written by scripts/report.py).

    python scripts/build_site.py

Every number on a page comes from data.json; nothing is typed in here. Writes site/index.html,
site/redact.html and site/vercel.json (security headers: a CSP with connect-src 'none', so the browser
redactor cannot send anything). Running it twice gives identical files (tested).
"""

from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
DATA = SITE / "data.json"
REPO_URL = "https://github.com/aaditripi18/pixelproof"
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'none'; "
       "form-action 'none'; base-uri 'none'; manifest-src 'self'")
HEADER_CSP = CSP + "; frame-ancestors 'none'"  # frame-ancestors only works as an HTTP header

PRIOR = [
    ("Hill, Zhou, Saul, Shacham", "On the (In)effectiveness of Mosaicing and Blurring as Tools for Document Redaction",
     "PoPETs 2016(4):403-417", "https://petsymposium.org/popets/2016/popets-2016-0047.php"),
    ("McPherson, Shokri, Shmatikov", "Defeating Image Obfuscation with Deep Learning", "arXiv:1609.00408, 2016",
     "https://arxiv.org/abs/1609.00408"),
    ("Mellema", "Depix", "2020", "https://github.com/spipm/Depixelization_poc"),
    ("Petro (Bishop Fox)", "Unredacter", "2022", "https://bishopfox.com/blog/unredacter-tool-never-pixelation"),
    ("Garske, Noack", "Recovering information from pixelized credentials", "GI Sicherheit 2022",
     "https://dl.gi.de/items/d8861544-22ae-4058-9fd9-f0a3bd8c7cb0"),
    ("Garske, Noack", "Revisiting the privacy of censored credentials", "INFORMATIK 2022",
     "https://dl.gi.de/items/2d29272a-dcee-4911-9b17-c14b9326e1af"),
    ("Trippe, Genzel, Macdonald, März", "Let's Enhance: A Deep Learning Approach to Extreme Deblurring of Text Images",
     "Inverse Problems and Imaging 17(5), 2023", "https://arxiv.org/abs/2211.10103"),
    ("Bland, Iyer, Levchenko", "Story Beyond the Eye: Glyph Positions Break PDF Text Redaction", "PoPETs 2023",
     "https://petsymposium.org/popets/2023/popets-2023-0069.php"),
    ("Beltrame et al.", "RedactBuster: Entity Type Recognition from Redacted Documents", "arXiv:2404.12991, 2024",
     "https://arxiv.org/abs/2404.12991"),
]


def e(x) -> str:
    return html.escape(str(x), quote=True)


def head(title: str, description: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{CSP}">
<meta name="referrer" content="no-referrer">
<meta name="color-scheme" content="light dark">
<meta name="description" content="{e(description)}">
<title>{e(title)}</title>
<link rel="icon" href="assets/icon.svg" type="image/svg+xml">
<link rel="stylesheet" href="assets/style.css">
<script src="assets/theme.js"></script>
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
"""


def nav(active: str) -> str:
    items = [("index.html", "Findings"), ("redact.html", "Redact an image"), (REPO_URL, "Code")]
    current = ' aria-current="page"'  # outside the f-string: Python 3.10 and 3.11 allow no backslash inside one
    links = "".join(f'<a href="{href}"{current if href == active else ""}>{e(label)}</a>' for href, label in items)
    return f"""<header class="top"><div class="wrap">
<a class="brand" href="index.html">pixel<span>proof</span></a>
<nav class="links" aria-label="Main">{links}<button class="theme-toggle" id="theme-toggle" type="button">Theme</button></nav>
</div></header>
"""


def footer(d: dict) -> str:
    commits = sorted({r["commit"] for r in d.get("runs", [])})
    return f"""<footer><div class="wrap">
<span>pixelproof {e(d.get("version", ""))} &middot; MIT licence &middot; every number generated from the
<a href="{REPO_URL}/blob/main/results/ledger.jsonl">experiment ledger</a></span>
<span><a href="{REPO_URL}/blob/main/PLAN.md">Pre-registration</a> &middot;
<a href="{REPO_URL}/blob/main/docs/RESULTS.md">Results</a> &middot;
<a href="{REPO_URL}/blob/main/docs/FINDINGS.md">Findings</a></span>
</div></footer>
</body>
</html>
"""


def verdict_class(v: str) -> str:
    return "v-" + v.replace(" ", "-")


def hypotheses_table(d: dict) -> str:
    rows = "".join(f'<tr><td>{e(h["id"])}</td><td class="verdict {verdict_class(h["verdict"])}">{e(h["verdict"])}</td>'
                   f'<td>{e(h["evidence"])}</td></tr>' for h in d["hypotheses"])
    return (f'<div class="table-wrap"><table><thead><tr><th scope="col">Hypothesis</th><th scope="col">Verdict</th>'
            f'<th scope="col">Evidence (generated from the ledger)</th></tr></thead><tbody>{rows}</tbody></table></div>')


def map_table(d: dict, op: str, size: int) -> str:
    cells = [c for c in d.get("map", []) if c["op"] == op and c["size"] == size]
    if not cells:
        return ""
    params = sorted({c["param"] for c in cells})
    kinds = ["digits", "hex", "email", "name"]
    by = {(c["param"], c["kind"]): c for c in cells}
    unit = "block (px)" if op == "mosaic" else "sigma (px)"
    head_row = "".join(f"<th scope=\"col\">{p:g}</th>" for p in params)
    body = ""
    for k in kinds:
        tds = ""
        for p in params:
            c = by[(p, k)]
            best = max(c["a1"], c["a2"])
            tds += (f'<td class="c-{c["verdict"]}" title="{e(k)}, {e(op)} {p:g} px: {e(c["verdict"])}; '
                    f'search {c["a1"]:.2f}, learned {c["a2"]:.2f}, chance {c["a0"]:.2f}">{best:.2f}</td>')
        body += f'<tr><th scope="row">{e(k)}</th>{tds}</tr>'
    return (f'<div class="table-wrap"><table class="map"><caption class="sr">{e(op)} at {size} px text</caption>'
            f'<thead><tr><th scope="col">{e(unit)}</th>{head_row}</tr></thead><tbody>{body}</tbody></table></div>')


def build_index(d: dict) -> str:
    parts = [head("pixelproof: when is pixelated text safe?",
                  "A pre-registered map of when pixelated or blurred text can be read back, and a local redactor that "
                  "verifies it does not leak."), nav("index.html"), '<main id="main"><div class="wrap">']
    parts.append("""<p class="kicker">Redaction, measured</p>
<h1>When is pixelated text safe?</h1>
<p class="lede">People hide card numbers, keys, emails and names by pixelating or blurring them. Both operations are
deterministic, so the text can often be read back. pixelproof measures where that stops working, with a learned
attack and a search attack on every setting, and redacts with a solid fill that it checks before handing back.</p>
""")
    if d.get("summary"):
        s = d["summary"]
        parts.append('<div class="tiles">' + "".join(
            f'<div class="tile"><b>{e(t["value"])}</b><span>{e(t["label"])}</span></div>' for t in s["tiles"]) + "</div>")
    if d.get("map"):
        parts.append('<h2 id="map">The safety map</h2>')
        parts.append(f'<p>{e(d["map_caption"])}</p>' if d.get("map_caption") else "")
        parts.append('<div class="legend"><span><i class="l"></i>leaky</span><span><i class="p"></i>partial</span>'
                     '<span><i class="s"></i>safe</span><span>number: the better attack\'s character accuracy</span></div>')
        for op in ("mosaic", "blur"):
            for size in (12, 16, 20, 28):
                parts.append(f"<h3>{'Mosaic' if op == 'mosaic' else 'Gaussian blur'}, {size} px text</h3>")
                parts.append(map_table(d, op, size))
    parts.append('<h2 id="hypotheses">Pre-registered hypotheses</h2>')
    parts.append(f'<p>Every decision rule was committed in <a href="{REPO_URL}/blob/main/PLAN.md">PLAN.md</a> before '
                 'the run it governs. Verdicts are computed from the ledger and never reworded.</p>')
    parts.append(hypotheses_table(d))
    parts.append(f"""<h2 id="redactor">The redactor</h2>
<p>A command-line tool and a <a href="redact.html">browser page</a>. Each box grows until no ink of the secret
touches its edge, is widened over background to a multiple of twice its height (so its width says less about the
length), and is filled with one solid colour. Images come back as fresh PNGs holding pixel data only; PDFs are
rasterised and written back as image-only pages, so no text layer, annotation, thumbnail, metadata or earlier
revision survives. Then the output is verified.</p>
<pre><code>pip install "pixelproof @ git+{REPO_URL}"
pixelproof redact scan.pdf scan-redacted.pdf --find "4[0-9 ]{{18}}"
pixelproof redact shot.png shot-redacted.png --box 120,40,230,24
pixelproof verify shot-redacted.png --box 120,40,240,24 --secret "4111 1111 1111 1111"</code></pre>
<h2 id="prior">Prior work</h2>
<p>The attack is not new. pixelproof adds a pre-registered map across every setting for a learned and a search
attack, and a redactor whose definition of safe is written down and tested.</p>
<ul>""")
    parts.append("".join(f'<li>{e(a)}. <a href="{u}">{e(t)}</a>. {e(v)}.</li>' for a, t, v, u in PRIOR))
    parts.append("</ul></div></main>")
    parts.append(footer(d))
    return "".join(parts)


def build_redact(d: dict) -> str:
    return "".join([
        head("pixelproof: redact an image in your browser",
             "Redact text in an image with a solid fill, in your browser. Nothing is uploaded."),
        nav("redact.html"),
        """<main id="main"><div class="wrap">
<p class="kicker">Runs entirely in this page</p>
<h1>Redact an image</h1>
<p class="lede">Open a screenshot or scan, drag a box over each secret, and download the redacted PNG. The page has
no server: its security policy blocks every network request, so the image never leaves your browser.</p>
<div class="tool">
<div class="row"><label for="file"><b>Image</b> (PNG, JPEG, WebP, GIF or BMP)</label>
<input id="file" type="file" accept="image/png,image/jpeg,image/webp,image/gif,image/bmp"></div>
<div id="editor" hidden>
<div class="canvas-box"><canvas id="canvas" width="1" height="1" aria-label="The image. Drag to draw a box over a secret."></canvas></div>
<ul class="boxes" id="boxes" aria-live="polite"></ul>
<div class="row"><button class="btn" id="redact" type="button" disabled>Redact and verify</button>
<button class="btn secondary" id="undo" type="button" disabled>Remove last box</button>
<a class="btn secondary" id="download" hidden>Download PNG</a></div>
</div>
<div class="report" id="report" role="status" aria-live="polite">No image loaded.</div>
</div>
<h2>What it does</h2>
<ul>
<li>Transparency is flattened onto white, and only the first frame of an animation is kept.</li>
<li>Each box grows until the one-pixel ring around it is background, so descenders and soft edges are covered.</li>
<li>Each box is widened over background to a multiple of twice its height; it never covers other text.</li>
<li>Boxes are filled black, and the canvas encodes a new PNG: pixel data only, no metadata.</li>
<li>Before the download appears, the page re-reads its own PNG and checks the chunks, that every box is one solid
colour, and that no ink touches a box's edge.</li>
</ul>
<p class="note">PDFs, and text found automatically in a PDF's text layer, are handled by the command-line tool
(<code>pixelproof redact in.pdf out.pdf --find REGEX</code>), which also checks text layers, thumbnails, annotations,
layers and earlier revisions.</p>
</div></main>
<script src="engine/redact.js"></script>
<script src="assets/redactor.js"></script>
""",
        footer(d)])


ICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#b4381e"/>'
        '<rect x="7" y="13" width="18" height="6" fill="#fff"/></svg>\n')


def vercel_json() -> str:
    headers = [{"key": "Content-Security-Policy", "value": HEADER_CSP},
               {"key": "X-Content-Type-Options", "value": "nosniff"},
               {"key": "Referrer-Policy", "value": "no-referrer"},
               {"key": "Permissions-Policy", "value": "camera=(), microphone=(), geolocation=()"}]
    return json.dumps({"framework": None, "installCommand": "", "buildCommand": "", "outputDirectory": ".",
                       "headers": [{"source": "/(.*)", "headers": headers}]}, indent=1) + "\n"


def main() -> None:
    d = json.loads(DATA.read_text(encoding="utf-8"))
    out = {"index.html": build_index(d), "redact.html": build_redact(d), "vercel.json": vercel_json(),
           "assets/icon.svg": ICON}
    for name, text in out.items():
        p = SITE / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
