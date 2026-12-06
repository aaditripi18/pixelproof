"""Build the static site from site/data.json (written by scripts/report.py).

    python scripts/build_site.py

Every number on a page comes from data.json, and the hero images are made by pixelproof's own rendering, redaction
operators and redactor; nothing is typed in here. Writes site/index.html, site/redact.html, the hero images and
site/vercel.json (security headers: a CSP with connect-src 'none', so the browser redactor cannot send anything, and
fonts served from the site itself). Running it twice gives identical files (tested).
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pixelproof import __version__  # noqa: E402

SITE = ROOT / "site"
DATA = SITE / "data.json"
REPO_URL = "https://github.com/aaditripi18/pixelproof"
BLOB = REPO_URL + "/blob/main/"
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data: blob:; "
       "connect-src 'none'; form-action 'none'; base-uri 'none'; manifest-src 'self'")
HEADER_CSP = CSP + "; frame-ancestors 'none'"  # frame-ancestors only works as an HTTP header
SIZES = (12, 16, 20, 28)
KINDS = ("digits", "hex", "email", "name")
KIND_NAMES = {"digits": "card-like digits", "hex": "hex keys", "email": "emails", "name": "names"}
OPS = {"mosaic": ("Mosaic", "block", "px"), "blur": ("Gaussian blur", "sigma", "px")}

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
    ("Bräunlein (Positive Security)", "Recovering redacted information from pixelated videos", "2022",
     "https://positive.security/blog/video-depixelation"),
    ("Beltrame et al.", "RedactBuster: Entity Type Recognition from Redacted Documents", "arXiv:2404.12991, 2024",
     "https://arxiv.org/abs/2404.12991"),
    ("Zhai, Wang, Naghavi, Hao, Wang", "Restoring Gaussian Blurred Face Images for Deanonymization Attacks",
     "arXiv:2506.12344, 2025", "https://arxiv.org/abs/2506.12344"),
]

# The hero: one synthetic card-like number (it fails the Luhn check) at 20 px, redacted four ways.
DEMO_SIZE, DEMO_KIND, DEMO_SCALE = 20, "digits", 3
DEMO_ROWS = [("plain", None, None), ("mosaic", "mosaic", 24), ("blur", "blur", 12), ("mosaic64", "mosaic", 64),
             ("pixelproof", None, None)]

SECTIONS = [("problem", "The problem"), ("map", "The safety map"), ("specialists", "Blur's last line"),
            ("tools", "Real tools' defaults"), ("redactor", "The redactor"), ("hypotheses", "Hypotheses"),
            ("caveats", "Every caveat"), ("reproduce", "Reproduce")]


def e(x) -> str:
    return html.escape(str(x), quote=True)


def num(x: float) -> str:
    return f"{x:g}"


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


# ------------------------------------------------------------------ data helpers

def cell(d: dict, op: str, size: int, kind: str, param: float) -> dict | None:
    for c in d.get("map", []):
        if c["op"] == op and c["size"] == size and c["kind"] == kind and float(c["param"]) == float(param):
            return c
    return None


def best(c: dict) -> float:
    return max(c["a1"], c["a2"])


def threshold(d: dict, op: str, size: int, kind: str):
    for t in d.get("thresholds", []):
        if t["op"] == op and t["size"] == size and t["kind"] == kind:
            return t["value"]
    return None


def hyp_counts(d: dict) -> dict:
    out = {"supported": 0, "not supported": 0, "not judged": 0}
    for h in d["hypotheses"]:
        out[h["verdict"]] = out.get(h["verdict"], 0) + 1
    return out


def pill(verdict: str) -> str:
    cls = {"leaky": "leaky", "partial": "partial", "safe": "safe", "supported": "ok", "not supported": "no",
           "not judged": "nd"}.get(verdict, "nd")
    return f'<span class="pill pill-{cls}">{e(verdict)}</span>'


# ------------------------------------------------------------------ demo images

def demo_images(d: dict) -> dict[str, bytes]:
    """PNG bytes per demo row, made by pixelproof's renderer, operators and redactor (deterministic)."""
    from pixelproof import ops, redact as X, render as R, strings as S
    text = demo_text()
    lay = R.Layout(8, 6, 8, 6)
    gray = R.render(text, R.MAIN_FONT, DEMO_SIZE, "light", lay)
    out = {}
    for name, op, param in DEMO_ROWS:
        if name == "pixelproof":
            ys, xs = np.nonzero(gray < 200)
            box = X.Box(int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
            png, _ = X.redact_image(X.png_bytes(np.stack([gray] * 3, -1)), [box])
            from PIL import Image
            import io
            with Image.open(io.BytesIO(png)) as im:
                img = np.asarray(im.convert("L")).copy()
        elif op == "mosaic":
            img = ops.mosaic(gray, int(param))
        elif op == "blur":
            img = ops.blur(gray, float(param))
        else:
            img = gray
        big = np.repeat(np.repeat(img, DEMO_SCALE, 0), DEMO_SCALE, 1)
        out[name] = X.png_bytes(np.stack([big] * 3, -1))
    del S
    return out


def demo_text() -> str:
    from pixelproof import strings as S
    return S.stream(DEMO_KIND, "heldout", 1, offset=99)[0]


def demo_verified() -> bool:
    """Run verify on the hero's redacted image, with its box and the secret."""
    from pixelproof import redact as X, render as R, verify as V
    text = demo_text()
    gray = R.render(text, R.MAIN_FONT, DEMO_SIZE, "light", R.Layout(8, 6, 8, 6))
    ys, xs = np.nonzero(gray < 200)
    box = X.Box(int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    png, used = X.redact_image(X.png_bytes(np.stack([gray] * 3, -1)), [box])
    return bool(V.verify(png, used, [text])["ok"])


def demo_figure(d: dict) -> str:
    rows = []
    for name, op, param in DEMO_ROWS:
        img = f'<img class="demo-img" src="assets/demo-{name}.png" alt="{e(alt(name, op, param))}" loading="eager">'
        if name == "plain":
            lab, val = "unredacted <em>· 20 px Liberation Sans</em>", '<span class="muted">the secret</span>'
        elif name == "pixelproof":
            lab = "pixelproof <em>· solid fill, then verify</em>"
            val = pill("safe") if demo_verified() else pill("leaky")
            val = f'<span>verify passed</span>{val}' if demo_verified() else f"<span>verify failed</span>{val}"
        else:
            c = cell(d, op, DEMO_SIZE, DEMO_KIND, param)
            unit = "block" if op == "mosaic" else "sigma"
            lab = f"{OPS[op][0].lower()} <em>· {unit} {num(param)} px</em>"
            val = (f'<span>{pct(best(c))} of characters read back</span>{pill(c["verdict"])}' if c
                   else '<span class="muted">not measured</span>')
        rows.append(f'<div class="demo">{img}<span class="demo-l">{lab}</span><span class="demo-v">{val}</span></div>')
    return (f'<figure class="hero-fig" aria-label="One card-like number redacted four ways">'
            f'<div class="hero-cap">One synthetic card number, four redactions</div>{"".join(rows)}'
            f'<p class="hero-foot">Character accuracy of the better attack on 20 px {e(KIND_NAMES[DEMO_KIND])}, measured '
            f'on held-out strings (the map below). The images are made by pixelproof\'s own operators.</p></figure>')


def alt(name, op, param) -> str:
    if name == "plain":
        return "A synthetic card-like number in plain text"
    if name == "pixelproof":
        return "The same number covered by a solid black box"
    return f"The same number after {OPS[op][0].lower()} at {num(param)} px"


# ------------------------------------------------------------------ page chrome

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
<link rel="preload" href="assets/fonts/newsreader.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="assets/style.css">
<script src="assets/site.js"></script>
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
"""


LOGO = ('<svg class="logo-mark" viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="7" fill="#6d28d9"/>'
        '<rect x="6" y="9" width="4" height="4" fill="#ede9fe"/><rect x="10" y="9" width="4" height="4" fill="#c4b5fd"/>'
        '<rect x="6" y="13" width="4" height="4" fill="#a78bfa"/><rect x="10" y="13" width="4" height="4" fill="#ede9fe"/>'
        '<rect x="15" y="12" width="11" height="8" rx="1" fill="#0b0712"/></svg>')
THEME_BTN = ('<button type="button" class="theme" id="theme" aria-label="Switch between light and dark">'
             '<svg class="i-sun" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/>'
             '<path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>'
             '</svg><svg class="i-moon" viewBox="0 0 24 24" aria-hidden="true"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/>'
             '</svg></button>')


def header(active: str) -> str:
    items = [("index.html#map", "Map"), ("index.html#specialists", "Specialists"), ("index.html#tools", "Tools"),
             ("redact.html", "Redactor"), ("index.html#hypotheses", "Hypotheses"), ("index.html#caveats", "Caveats"),
             ("index.html#reproduce", "Reproduce"), (REPO_URL, "GitHub &#8599;")]
    links = "".join(_navlink(h, label, active) for h, label in items)
    cta = ('<a class="btn btn-primary btn-sm" href="redact.html">Redact an image</a>' if active != "redact.html"
           else '<a class="btn btn-sm" href="index.html">Read the findings</a>')
    return (f'<header class="top"><div class="wrap top-in"><a class="logo" href="index.html">{LOGO}'
            f'<span class="word">pixelproof</span><span class="badge">REDACTION</span></a>'
            f'<nav class="nav" aria-label="Main">{links}</nav><div class="top-r">{THEME_BTN}{cta}</div></div></header>\n')


def _navlink(href: str, label: str, active: str) -> str:
    attrs = ' aria-current="page"' if href == active else ""
    if href.startswith("http"):
        attrs += ' rel="noopener"'
    return f'<a href="{href}"{attrs}>{label}</a>'


def footer(d: dict) -> str:
    return f"""<footer class="foot"><div class="wrap foot-in">
<div><a class="logo" href="index.html">{LOGO}<span class="word">pixelproof</span></a>
<p>pixelproof {e(__version__)} &middot; MIT licence &middot; synthetic data only. Every number on this site is generated
from the experiment ledger, and CI fails if a page and the ledger disagree.</p></div>
<nav class="foot-nav" aria-label="Project files"><a href="{BLOB}PLAN.md">PLAN.md</a><a href="{BLOB}docs/FINDINGS.md">FINDINGS.md</a>
<a href="{BLOB}docs/RESULTS.md">RESULTS.md</a><a href="{BLOB}results/ledger.jsonl">ledger.jsonl</a>
<a href="{BLOB}CHANGELOG.md">CHANGELOG</a><a href="{REPO_URL}" rel="noopener">GitHub</a></nav>
</div></footer>
</body>
</html>
"""


def sec(num_: int, sid: str, label: str, title: str, body: str, last: bool = False) -> str:
    return (f'<section class="sec{" sec-last" if last else ""}"><div class="sec-head" id="{sid}">'
            f'<div class="sec-label"><span class="sec-num">{num_:02d}</span><span class="sq"></span>{e(label)}</div>'
            f'<h2>{title}</h2></div>{body}</section>')


# ------------------------------------------------------------------ the map

def heat_bin(x: float) -> str:
    return "b1" if x < 0.25 else "b2" if x < 0.5 else "b3" if x < 0.8 else "b4"


def map_panel(d: dict, op: str) -> str:
    cells = [c for c in d.get("map", []) if c["op"] == op]
    e1p = sorted({float(c["param"]) for c in cells if c["grid"] == "e1"})
    e1bp = sorted({float(c["param"]) for c in cells if c["grid"] == "e1b"})
    name, unit, _ = OPS[op]
    hd = "".join(f'<th scope="col">{num(p)}</th>' for p in e1p)
    ext = ' class="ext"'
    hd += "".join(f'<th scope="col"{"" if i else ext}>{num(p)}</th>' for i, p in enumerate(e1bp))
    body = ""
    for size in SIZES:
        body += f'<tr class="grp"><th colspan="{len(e1p) + len(e1bp) + 2}" scope="rowgroup">{size} px text</th></tr>'
        for kind in KINDS:
            tds = ""
            for i, p in enumerate(e1p + e1bp):
                c = cell(d, op, size, kind, p)
                extra = " ext-first" if e1bp and p == e1bp[0] else ""
                if not c:
                    tds += f'<td class="{extra.strip()}">&ndash;</td>'
                    continue
                b = best(c)
                n = "200" if c["grid"] == "e1" else "100"
                tip = (f"{size} px {kind} &middot; {name.lower()} {unit} {num(p)} px: {c['verdict']}|search attack "
                       f"{c['a1']:.2f} &middot; learned {c['a2']:.2f} &middot; chance {c['a0']:.2f}|{n} held-out strings, "
                       f"{'E1' if c['grid'] == 'e1' else 'E1b'}")
                bin_ = f" {heat_bin(b)}" if c["verdict"] == "leaky" else ""
                tds += (f'<td class="v-{c["verdict"]}{bin_}{extra}" tabindex="0" data-tip="{tip}">'
                        f'{round(100 * b)}</td>')
            t = threshold(d, op, size, kind)
            top = d.get("ext_top", {}).get(op)
            thr = f"{num(t)}" if t is not None else f"&gt; {num(top)}"
            tds += f'<td class="thr{" has" if t is not None else ""}">{thr}</td>'
            body += f'<tr><th scope="row">{e(kind)}</th>{tds}</tr>'
    return (f'<div class="hm-wrap"><table class="hm"><caption class="sr">{e(name)}: verdict and the better attack\'s '
            f'character accuracy (%) for every text size and string type</caption><thead><tr><th scope="col">'
            f'{e(unit)} (px)</th>{hd}<th scope="col">threshold</th></tr></thead><tbody>{body}</tbody></table></div>')


def map_section(d: dict) -> str:
    n1 = sum(c["grid"] == "e1" for c in d["map"])
    n1b = sum(c["grid"] == "e1b" for c in d["map"])
    thr = {op: [t for t in d["thresholds"] if t["op"] == op and t["value"] is not None] for op in OPS}
    cnt = {op: (sum(c["op"] == op and c["verdict"] == "safe" for c in d["map"]), sum(c["op"] == op for c in d["map"]))
           for op in OPS}
    safe_blur = [c for c in d["map"] if c["op"] == "blur" and c["verdict"] == "safe"]
    body = f"""<p class="lead">Every cell is one redaction setting: an operator and its strength, a text size and a
kind of secret. {n1} cells were attacked on 200 held-out strings each (E1); because no mosaic and almost no blur came out
safe, the grid was then extended, before any of its cells ran, by {n1b} heavier settings on 100 strings each (E1b). A
cell is <b>safe</b> only if, for both attacks, the 95% upper bound of the gain over chance is at most 0.02 and no string is
fully right among the top five guesses; <b>leaky</b> if either attack's gain is above 0.05 with 95% confidence.</p>
<figure class="fig"><div class="fig-cap"><span class="fig-title">Fig. 1 &middot; The safety map</span>
<span class="fig-sub">Number: the better attack's character accuracy (%). Columns right of the violet line are the
extended grid. Threshold: the smallest value that is safe together with every heavier one.</span></div>
<div class="tabs" role="tablist" aria-label="Operator"><button class="tab" type="button" role="tab" id="tab-mosaic"
aria-selected="true" aria-controls="panel-mosaic" data-panel="panel-mosaic">Mosaic</button><button class="tab" type="button"
role="tab" id="tab-blur" aria-selected="false" aria-controls="panel-blur" data-panel="panel-blur" tabindex="-1">Gaussian
blur</button></div>
<div class="hm-panel" id="panel-mosaic" role="tabpanel" aria-labelledby="tab-mosaic">{map_panel(d, "mosaic")}</div>
<div class="hm-panel" id="panel-blur" role="tabpanel" aria-labelledby="tab-blur" hidden>{map_panel(d, "blur")}</div>
<div class="legend"><span class="lg"><i class="sw sw-lk"></i>leaky (darker: more read back)</span><span class="lg">
<i class="sw sw-pa"></i>partial</span><span class="lg"><i class="sw sw-sf"></i>safe</span></div></figure>
<div class="tiles"><div class="tile"><span class="tile-l">Mosaic</span><span class="tile-n">{cnt["mosaic"][0]} of {cnt["mosaic"][1]}</span>
<p>mosaic settings safe, at every block size up to {num(d["ext_top"]["mosaic"])} px. Names and emails stay leaky even at
the largest block.</p></div>
<div class="tile"><span class="tile-l">Gaussian blur</span><span class="tile-n">{cnt["blur"][0]} of {cnt["blur"][1]}</span>
<p>blur settings safe, all of them hex keys or 12 px emails at sigma {", ".join(sorted({num(c["param"]) for c in safe_blur}, key=float))} px.</p></div>
<div class="tile"><span class="tile-l">Thresholds</span><span class="tile-n">{len(thr["mosaic"])} + {len(thr["blur"])}</span>
<p>size and type rows that become safe and stay safe: none for mosaic; for blur {e(", ".join(f'{t["size"]} px {t["kind"]}' for t in thr["blur"]))}.
Section 03 attacks every one of them.</p></div></div>"""
    return body


# ------------------------------------------------------------------ E8

def e8_section(d: dict) -> str:
    e8 = d.get("e8")
    if not e8:
        return '<p class="lead">E8 has not been run.</p>'
    ts = e8["targets"]
    top = max(max(r["specialist"], r["general"]) for t in ts for r in t["rows"])
    scale = min(1.0, (int(top * 10) + 1) / 10)
    rows = ""
    for t in ts:
        r = t["rows"][0]
        x = lambda v: f"{1000 * v / scale:.1f}"  # noqa: E731
        svg = (f'<svg class="sp-svg" viewBox="0 0 1000 46" preserveAspectRatio="none" role="img" aria-label="'
               f'chance {r["a0"]:.3f}, general model {r["general"]:.3f}, specialist {r["specialist"]:.3f}">'
               + "".join(f'<line class="tk" x1="{1000 * k / 10 / scale:.1f}" x2="{1000 * k / 10 / scale:.1f}" y1="0" '
                         f'y2="46" vector-effect="non-scaling-stroke"/>' for k in range(1, int(scale * 10) + 1))
               + f'<rect class="g" x="0" y="5" width="{x(r["general"])}" height="15" rx="2"/>'
               f'<rect class="s" x="0" y="26" width="{x(r["specialist"])}" height="15" rx="2"/>'
               f'<line class="a0" x1="{x(r["a0"])}" x2="{x(r["a0"])}" y1="0" y2="46" vector-effect="non-scaling-stroke"/>'
               '</svg>')
        rows += (f'<div class="sp-row"><div class="sp-lab">{t["size"]} px {e(t["kind"])}<span>threshold sigma '
                 f'{num(t["star"])} px</span></div>{svg}<div class="sp-res" data-tip="{t["size"]} px {e(t["kind"])}, sigma '
                 f'{num(r["param"])}|chance {r["a0"]:.3f}|general model {r["general"]:.3f} ({r["general_verdict"]})|'
                 f'specialist {r["specialist"]:.3f} ({r["specialist_verdict"]})" tabindex="0">'
                 f'<b>{r["general"]:.3f}</b>{pill(r["general_verdict"])}<span>&rarr;</span><b>{r["specialist"]:.3f}</b>'
                 f'{pill(r["specialist_verdict"])}</div></div>')
    ticks = "".join(f"<span>{k / 10:.1f}</span>" for k in range(0, int(scale * 10) + 1))
    table = "".join(
        f'<tr><td>{t["size"]} px {e(t["kind"])}</td><td class="r">{num(r["param"])}'
        f'{" (threshold)" if r["param"] == t["star"] else ""}</td><td class="r">{r["a0"]:.3f}</td>'
        f'<td class="r">{r["general"]:.3f} {pill(r["general_verdict"])}</td>'
        f'<td class="r">{r["specialist"]:.3f} {pill(r["specialist_verdict"])}</td></tr>' for t in ts for r in t["rows"])
    safe = sum(t["rows"][0]["specialist_verdict"] == "safe" for t in ts)
    leaky = sum(t["rows"][0]["specialist_verdict"] == "leaky" for t in ts)
    h14 = next((h for h in d["hypotheses"] if h["id"] == "H14"), None)
    return f"""<p class="lead">The general learned attack was trained on sigma up to 13, so the blur thresholds in
the extended grid rest on a model that had never seen that much blur. Before training anything, the plan fixed every
row with a threshold as a target ({len(ts)}), and fixed the test: fine-tune the general model for
{e8["minutes"]} GPU-minutes on that one setting, then score it on {e8["n"]} fresh held-out strings.</p>
<figure class="fig"><div class="fig-cap"><span class="fig-title">Fig. 2 &middot; A specialist at every blur threshold</span>
<span class="fig-sub">Character accuracy at the threshold. Grey: the general model. Violet: the specialist. Dashed
line: chance (a random string of the same kind).</span></div>
<div class="sp-axis" aria-hidden="true"><span></span><div class="ticks">{ticks}</div><span>general &rarr; specialist</span></div>
<div class="sp">{rows}</div>
<div class="legend"><span class="lg"><i class="sw sw-gen"></i>general A2</span><span class="lg"><i class="sw sw-spec"></i>
specialist</span><span class="lg"><i class="sw sw-a0"></i>chance (A0)</span></div>
<details class="dt"><summary>Both scored values, at the threshold and one step below</summary><div class="tbl-wrap">
<table class="tbl"><thead><tr><th>Size, type</th><th class="r">Sigma</th><th class="r">Chance</th><th class="r">General</th>
<th class="r">Specialist</th></tr></thead><tbody>{table}</tbody></table></div></details></figure>
<p class="fig-after">The specialist left the threshold safe in <b>{safe} of {len(ts)}</b> targets and made {leaky}
leaky. {pill(h14["verdict"]) if h14 else ""} H14 needed safe in at least four and leaky in none. Every place where blur
became safe and stayed safe gave way to an attacker who trained for it. The only redaction that held everywhere is the
one that keeps no pixel of the text.</p>"""


# ------------------------------------------------------------------ E7

def tools_section(d: dict) -> str:
    rows = ""
    for t in d.get("tools", []):
        if t["op"]:
            on = f'{t["op"]} {num(t["grid_value"])} px'
            v = pill(t["summary"]) if t.get("summary") else ""
        else:
            on = f'<span class="muted">not on the map: {e(t["reason"])}</span>'
            v = ""
        rows += (f'<tr><td><b>{e(t["tool"])}</b><br><span class="muted">{e(t["feature"])}</span></td>'
                 f'<td>{e(t["how"])}</td><td>{on}</td><td>{v}</td></tr>')
    h13 = next((h for h in d["hypotheses"] if h["id"] == "H13"), None)
    mapped = [t for t in d.get("tools", []) if t["op"]]
    leaky = sum(t.get("summary") == "leaky" for t in mapped)
    return f"""<p class="lead">Each default was read from the tool's source code at a pinned commit (the ledger holds
file, line and commit), then looked up on the map at the largest grid value not above it, so the lookup is never
optimistic. {leaky} of {len(mapped)} mapped defaults are leaky for card-like digits at 16 px.
{pill(h13["verdict"]) if h13 else ""}</p>
<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Tool and feature</th><th>Default, from the source</th>
<th>On the map</th><th>16 px digits</th></tr></thead><tbody>{rows}</tbody></table></div>"""


# ------------------------------------------------------------------ redactor, hypotheses, caveats, reproduce

def redactor_section(d: dict) -> str:
    e4, e4b = d.get("e4_redactor", {}), d.get("e4b", {})
    return f"""<div class="cols2"><div class="prose"><p>Nothing about mosaic or blur can be fixed by choosing a
stronger setting, so the redactor does not offer one. It covers each secret with one solid colour and checks its own
work before handing anything back.</p><p>It runs as a command-line tool for images and PDFs, and as a
<a href="redact.html">page in your browser</a> whose security policy blocks every network request, so the image never
leaves the machine.</p></div>
<ol class="steps"><li><span class="step-n">1</span><span><b>Grow.</b> Each box grows until the one-pixel ring
around it is background, so descenders and anti-aliased edges are covered.</span></li>
<li><span class="step-n">2</span><span><b>Pad.</b> The width is rounded up over background to a multiple of twice the
box height, so the box says less about the secret's length.</span></li>
<li><span class="step-n">3</span><span><b>Strip.</b> Images come back as fresh PNGs with pixel data only. PDFs are
rasterised and rebuilt, so no text layer, annotation, thumbnail, metadata, hidden layer or earlier revision survives.</span></li>
<li><span class="step-n">4</span><span><b>Verify.</b> The output is re-read and checked against a written definition
of safe: file format, metadata, hidden PDF content, the secret's text anywhere in the file, and every box one solid
colour with no ink at its edge. Any failure makes the command fail.</span></li></ol></div>
<div class="tiles"><div class="tile"><span class="tile-l">Planted leaks caught (E4)</span>
<span class="tile-n">{e4.get("flagged", 0)} / {e4.get("planted", 0)}</span><p>documents with a planted leak in
{e4.get("classes", 0)} classes, from EXIF thumbnails and PDF incremental updates to glyph positions left behind:
verify flagged every one.</p></div>
<div class="tile"><span class="tile-l">Own outputs passed (E4)</span><span class="tile-n">{e4.get("outputs_passed", 0)} /
{e4.get("outputs_total", 0)}</span><p>redactions of documents that each carried one leak channel. The first run found
{e4.get("ink_outside", 0)} JPEG-sourced outputs leaving 1&ndash;10 edge pixels outside the box; the fix is in caveat 4.</p></div>
<div class="tile"><span class="tile-l">Fresh documents (E4b)</span><span class="tile-n">{e4b.get("outputs_passed", 0)} /
{e4b.get("outputs_total", 0)}</span><p>passed after the fix, with {e4b.get("ink_outside", 0)} leaving any ink of the
secret outside its box.</p></div></div>
<div class="term"><div class="term-bar"><div class="tdots"><i></i><i></i><i></i></div><span class="term-t">redact and
verify</span><button class="copy" type="button" data-copy="#cmd-redact">Copy</button></div><pre id="cmd-redact"><span class="c"># install from GitHub (Python 3.11 or newer)</span>
<span class="p">$ </span>pip install "pixelproof @ git+{REPO_URL}"
<span class="c"># an image: boxes in pixels, x,y,width,height</span>
<span class="p">$ </span>pixelproof redact shot.png shot-redacted.png --box 120,40,230,24
<span class="c"># a PDF: every match of a pattern in its text layer</span>
<span class="p">$ </span>pixelproof redact scan.pdf scan-redacted.pdf --find "4[0-9 ]{{18}}"
<span class="c"># check any file against the definition of safe</span>
<span class="p">$ </span>pixelproof verify shot-redacted.png --box 120,40,240,24 --secret "4196 6364 1285 0896"</pre></div>"""


def hypotheses_section(d: dict) -> str:
    counts = hyp_counts(d)
    chips = (f'<button class="chip" type="button" data-f="all" aria-pressed="true">All<b>{len(d["hypotheses"])}</b></button>'
             + "".join(f'<button class="chip" type="button" data-f="{k}" aria-pressed="false">{k.capitalize()}<b>{n}</b>'
                       f'</button>' for k, n in counts.items() if n))
    cards = "".join(
        f'<article class="h-card" data-v="{e(h["verdict"])}"><div class="h-top"><span class="h-id">{e(h["id"])}</span>'
        f'{pill(h["verdict"])}</div><p class="h-st">{e(h.get("title", ""))}</p><p class="h-ev">{e(h["evidence"])}</p>'
        '</article>' for h in d["hypotheses"])
    return f"""<p class="lead">Each hypothesis and its numeric decision rule was committed to
<a href="{BLOB}PLAN.md">PLAN.md</a> before the run that judges it; later ones were added by dated amendments, each
saying what had been seen. The verdicts below are computed from the ledger by those rules and never reworded:
{counts["supported"]} supported, {counts["not supported"]} not supported, {counts["not judged"]} not judged because the
data their rule needs never appeared.</p>
<div class="chips" role="group" aria-label="Filter by verdict">{chips}</div><div class="h-grid">{cards}</div>"""


def caveats(d: dict) -> list[tuple[str, str, str]]:
    """(title, what happened, what was done about it). Every entry is also in docs/FINDINGS.md."""
    e8, f = d.get("e8", {}), d.get("facts", {})
    return [
        ("The data is synthetic, and the attacker knows a lot",
         "Every string is generated (card-like numbers that fail the Luhn check, hex keys, emails on example.* domains, "
         "and names from US Census 1990 public-domain lists) and rendered in known fonts on a plain background. The "
         "attacker knows the operator, its strength, the font size and the kind of string (Kerckhoffs). A real "
         "screenshot has less known about it, so the map is a bound on what an informed attacker can do.",
         "Measured where it matters: E2a re-ran the map with the font unknown (8 fonts, 2 never seen in training) and "
         f"the learned attack kept {100 * f.get('h7_retained', 0):.1f}% of its lift (H7); E2b added JPEG at five "
         f"qualities, and {100 * f.get('h6_still_leaky', 0):.1f}% of leaky cells stayed leaky at quality 50 (H6)."),
        ("Safe is only safe against these two attacks",
         "A cell is safe when a beam search and a CRNN both fail to beat chance. A stronger attacker could break a safe "
         "cell; the map can show that a setting leaks, never prove that it does not.",
         f"Tested directly: E8 trained a specialist for each of the {len(e8.get('targets', []))} safe blur thresholds, "
         "and none stayed safe. That result is why the redactor uses a solid fill and no strength setting."),
        ("The learned attack was used outside its training range",
         "A2 was trained on blocks up to 24 px and sigma up to 12, so in the extended grid (E1b) it never saw the "
         "settings it was scored on, and a 'safe' there rested mostly on the search attack.",
         "Reported per attack in E1b (each cell shows both verdicts), and then tested by E8, whose specialists were "
         "trained on exactly those settings."),
        ("The first redactor left edge pixels outside its box",
         f"E4 found {d.get('e4_redactor', {}).get('ink_outside', 0)} of the 50 outputs redacted from JPEG sources leaving "
         "1-10 anti-aliased pixels of the secret just outside the box: within the 24-grey-level tolerance the growth "
         "step allowed for compression noise. The definition of safe allows none.",
         f"Fixed by adding 2 px on every side when growth had to tolerate noise, in the CLI and the browser engine, then "
         f"tested on fresh documents (E4b): {d.get('e4b', {}).get('outputs_passed', 0)} of "
         f"{d.get('e4b', {}).get('outputs_total', 0)} passed, {d.get('e4b', {}).get('ink_outside', 0)} left ink. E4's "
         "results stay as recorded."),
        ("A validation check failed, and is reported as failed",
         f"E0b built a cell meant to be impossible (16 px digits, one {f.get('e0b_block', '?')} px block per four "
         "characters) and expected both attacks within 0.02 of chance. The search attack reached "
         f"{f.get('e0b_a1', 0):.3f} against chance {f.get('e0b_a0', 0):.3f} (commit {f.get('e0b_commit', '?')}).",
         "Not a broken attack: each block still records the total ink of about four digits (E3 shows "
         f"{100 * f.get('h8_changed', 0):.1f}% of single-character changes still alter a {f.get('h8_block', '?')} px "
         "mosaic). An extra control on blank crops (E0d), added before it ran and labelled post hoc, passed, and only "
         "then did E1's final stage run."),
        ("Order of runs",
         "E1's search stage started at commit 2f3d8b5, before E0's validation was recorded at 3c7b01a.",
         "The attack and cell code are byte-identical at both commits (the git diff of pixelproof/, cells.py and "
         "grid.py is empty), so the rows E1 used are the ones E0 checked."),
        ("The learned attack was trained for longer than first planned",
         "Both CRNNs were continued from their saved weights (blur 200 min, mosaic 450 min) after their first schedules "
         "ended while dev accuracy was still rising.",
         "Declared in a dated deviation before any final stage used them, within the 20 GPU-hour budget, with the "
         "checkpoint chosen by a rule fixed in advance on dev data only. Earlier runs (E0, E0d, E4, E4b) keep the "
         "original model, whose hash the ledger records."),
        ("Thresholds were seen before the specialist experiments were written",
         "E8 was pre-registered after E1b's thresholds were known, so its targets were chosen knowing where safety "
         "appeared.",
         "The amendment says exactly what had been seen, takes every row with a threshold by rule (no choice of which), "
         "and scores on new held-out strings no earlier run had used. E5, written earlier, had no target on the "
         "extended map and is reported as not judged."),
        ("Some GPU training ran on a friend's Kaggle account",
         "The five E8 specialists were trained on another person's Kaggle account.",
         "Each notebook pins the code commit and the starting weights' hash; each returned training record was checked "
         "for commit, setting and starting model, and the weights' hashes are in the ledger. The 28 px target ran fewer "
         "steps in its 120 minutes because its images are larger; the budget was time, as registered."),
        ("A bug in specialist training, found before it mattered",
         "A specialist's one setting reached the data-loading workers through a patched module global, which "
         "spawned workers (Windows, macOS) never see.",
         "Found and fixed before any specialist was trained, with a test that pickles the dataset as a spawned "
         "worker does. Forked workers (Linux, Kaggle, where E8 ran) were never affected."),
        ("Three ledger lines needed a second look",
         "E6's first run crashed before it was recorded. E2a's final line was recorded while experiment code had "
         "uncommitted edits, so the ledger marked it dirty. A 4-string dev survey of the search beam is also "
         "recorded dirty.",
         "E6 was rerun whole. E2a was rerun at a clean commit: all 256 verdicts and every score came out identical, "
         "and the clean line is the one reported. No verdict reads the dev survey, and a test pins it as the only "
         "dirty line in the ledger."),
        ("CI was red and nobody noticed for eight days",
         "Every CI run after 23 November failed (a stale RESULTS.md, then an f-string older Pythons reject), and this "
         "went unseen until 1 December.",
         "Fixed, Python 3.10 dropped for Pillow security advisories, and the full test suite plus the generated-files "
         "check now run locally on Python 3.11 and 3.12 before every push, with the 3-OS matrix before release."),
    ]


def caveats_section(d: dict) -> str:
    items = "".join(
        f'<details class="cav"><summary><span class="cav-n">{i:02d}</span><span class="cav-t">{e(t)}</span>'
        f'<span class="cav-x"></span></summary><div class="cav-b"><p>{e(what)}</p><p class="remedy"><span>&rarr;</span> '
        f'{e(done)}</p></div></details>' for i, (t, what, done) in enumerate(caveats(d), 1))
    return f"""<p class="lead">Every weakness found along the way, what it could change, and what was done about it.
The full account, with commits, is in <a href="{BLOB}docs/FINDINGS.md">FINDINGS.md</a>; every deviation from the plan is
dated in <a href="{BLOB}PLAN.md">PLAN.md</a>.</p><div class="cavs">{items}</div>"""


def reproduce_section(d: dict) -> str:
    refs = "".join(f'<li>{e(a.rstrip("."))}. <a href="{u}" rel="noopener">{e(t)}</a>. {e(v)}.</li>' for a, t, v, u in PRIOR)
    return f"""<div class="term"><div class="term-bar"><div class="tdots"><i></i><i></i><i></i></div><span class="term-t">
regenerate every number on this page</span><button class="copy" type="button" data-copy="#cmd-repro">Copy</button></div>
<pre id="cmd-repro"><span class="p">$ </span>git clone {REPO_URL} &amp;&amp; cd pixelproof
<span class="p">$ </span>python -m venv .venv &amp;&amp; .venv/bin/python -m pip install -e ".[dev]"
<span class="c"># the tests, including the check that every generated file matches the ledger</span>
<span class="p">$ </span>.venv/bin/python -m pytest -q
<span class="c"># RESULTS.md and this site, from results/ledger.jsonl</span>
<span class="p">$ </span>.venv/bin/python scripts/report.py &amp;&amp; .venv/bin/python scripts/build_site.py
<span class="c"># rerun one experiment's stage (the ledger records commit, settings and data hashes)</span>
<span class="p">$ </span>.venv/bin/python -m experiments.e8_specialist plan</pre></div>
<p class="fine">Every run in the ledger records its commit, whether the tree was clean, its settings and the hashes of
its data and weights. The trained models and the training notebooks are attached to the release.</p>
<h3>Prior work</h3><p class="fine">The attacks are not new: these papers and tools showed pixelation and blur can be
reversed. pixelproof adds a pre-registered map across every setting for a learned and a search attack, the defaults of
real tools placed on it, a specialist test of its safest points, and a redactor whose idea of safe is written down and
tested.</p><ol class="refs">{refs}</ol>"""


# ------------------------------------------------------------------ pages

def build_index(d: dict) -> str:
    counts = hyp_counts(d)
    msafe = sum(c["op"] == "mosaic" and c["verdict"] == "safe" for c in d["map"])
    mall = sum(c["op"] == "mosaic" for c in d["map"])
    e8 = d.get("e8", {"targets": []})
    e8_safe = sum(t["rows"][0]["specialist_verdict"] == "safe" for t in e8["targets"])
    e4 = d.get("e4_redactor", {})
    toc = "".join(f'<a href="#{sid}" data-toc="{sid}"><span>{i:02d}</span>{e(t)}</a>'
                  for i, (sid, t) in enumerate(SECTIONS, 1))
    problem = f"""<div class="cols2"><div class="prose"><p>People hide card numbers, keys, emails and names in
screenshots by pixelating or blurring them. Both operations are deterministic: the same text always gives the same
pixels. So an attacker who can render candidate strings and redact them the same way can look for the one that matches,
and a model trained on redacted crops can learn to read them.</p><p>That much is known. What was missing is a map:
for every setting a tool offers, does the text come back? pixelproof answers that with two attacks against chance,
pre-registered decision rules, and {len(d["map"])} measured settings.</p></div>
<ol class="steps"><li><span class="step-n">A0</span><span><b>Chance.</b> A fresh random string of the same kind,
ignoring the image. Spaces and the <code>@</code> are part of the format, so chance is not zero.</span></li>
<li><span class="step-n">A1</span><span><b>Search.</b> Beam search left to right: render each prefix, redact it the
same way at every grid offset, keep the closest. Names and emails use the public lists as a dictionary.</span></li>
<li><span class="step-n">A2</span><span><b>Learned.</b> A CRNN with a CTC head, one for mosaic and one for blur, trained
on synthetic redacted crops across six fonts, all sizes and JPEG. It is not told the setting.</span></li></ol></div>"""
    parts = [
        head("pixelproof: can pixelated text be read back?",
             "A pre-registered map of when pixelated or blurred text can be read back by a search attack and a learned "
             "attack, the defaults of real tools placed on it, and a local redactor that verifies its own output."),
        header("index.html"),
        f'<main id="main"><div class="wrap"><div class="layout"><aside class="toc" aria-label="Contents">'
        f'<div class="toc-h">Contents</div><nav>{toc}</nav><div class="toc-note"><span class="dot"></span>Generated from '
        f'<code>results/ledger.jsonl</code>; CI fails on any difference.</div></aside><div class="content">',
        f"""<section class="hero" id="top"><div class="hero-text">
<div class="eyebrow"><span>Research report</span><span class="sep">&middot;</span><span>Pre-registered</span>
<span class="sep">&middot;</span><span>v{e(__version__)}</span></div>
<h1>Can pixelated text be read back?</h1>
<p class="lede">Usually, yes. pixelproof attacked {len(d["map"])} mosaic and blur settings with a search attack and a
learned one. No mosaic was safe, even with {num(d["ext_top"]["mosaic"])} px blocks. Blur became safe at
{len(e8["targets"])} thresholds, and a model trained on each one broke {len(e8["targets"]) - e8_safe} of them. Only a solid
box held, so that is what its redactor does, and checks.</p>
<div class="btns"><a class="btn btn-primary" href="redact.html">Redact an image</a>
<a class="btn" href="{BLOB}PLAN.md">Read the plan</a><a class="btn btn-ghost" href="#reproduce"><span class="acc">&gt;_</span>
Reproduce it</a></div></div>{demo_figure(d)}</section>
<div class="tiles4"><div class="stat"><span class="stat-n">{len(d["map"])}</span><span class="stat-t">redaction settings
attacked: 2 operators, 4 text sizes, 4 kinds of secret, up to 200 held-out strings each</span></div>
<div class="stat"><span class="stat-n bad">{msafe} of {mall}</span><span class="stat-t">mosaic settings safe, with
blocks up to {num(d["ext_top"]["mosaic"])} px</span></div>
<div class="stat"><span class="stat-n bad">{e8_safe} of {len(e8["targets"])}</span><span class="stat-t">blur thresholds
still safe against a specialist trained on that one setting</span></div>
<div class="stat"><span class="stat-n good">{e4.get("flagged", 0)} / {e4.get("planted", 0)}</span><span class="stat-t">
planted leaks caught by the redactor's verifier, across {e4.get("classes", 0)} leak classes</span></div></div>""",
        sec(1, "problem", "The problem", "Redaction that is a function of the secret can be inverted", problem),
        sec(2, "map", "E1 and E1b", "The safety map: almost nothing is safe", map_section(d)),
        sec(3, "specialists", "E8", "Blur's last line does not hold", e8_section(d)),
        sec(4, "tools", "E7", "Real tools' defaults, placed on the map", tools_section(d)),
        sec(5, "redactor", "E4 and E4b", "A redactor that checks itself", redactor_section(d)),
        sec(6, "hypotheses", "Pre-registration",
            f"{len(d['hypotheses'])} hypotheses, judged by rules fixed in advance", hypotheses_section(d)),
        sec(7, "caveats", "Every caveat", "Every caveat, measured", caveats_section(d)),
        sec(8, "reproduce", "Reproduce", "Every number, regenerated from one ledger", reproduce_section(d), last=True),
        "</div></div></div></main>\n",
        footer(d),
    ]
    del counts
    return "".join(parts)


def build_redact(d: dict) -> str:
    e4 = d.get("e4_redactor", {})
    return "".join([
        head("pixelproof: redact an image in your browser",
             "Redact text in an image with a solid fill, in your browser, and verify the result. Nothing is uploaded."),
        header("redact.html"),
        f"""<main id="main"><div class="wrap">
<section class="hero hero-tool"><div class="hero-text">
<div class="eyebrow"><span>Runs in this page</span><span class="sep">&middot;</span><span>Nothing is uploaded</span></div>
<h1>Redact an image</h1>
<p class="lede">Open a screenshot, drag a box over each secret, and download a PNG with the secrets under solid black.
The page's security policy blocks every network request, so the image cannot leave your browser.</p></div></section>
<div class="tool-grid"><div class="panel">
<label class="drop" for="file" id="drop"><b>Choose an image</b><span>or drop it here</span>
<small>PNG, JPEG, WebP, GIF or BMP</small>
<input id="file" type="file" accept="image/png,image/jpeg,image/webp,image/gif,image/bmp"></label>
<div id="editor" hidden><div class="canvas-box"><canvas id="canvas" width="1" height="1"
aria-label="The image. Drag to draw a box over a secret."></canvas></div>
<ul class="boxes" id="boxes" aria-live="polite"></ul>
<div class="row"><button class="btn btn-primary" id="redact" type="button" disabled>Redact and verify</button>
<button class="btn" id="undo" type="button" disabled>Remove last box</button>
<a class="btn" id="download" hidden>Download PNG</a></div></div>
<pre class="report" id="report" role="status" aria-live="polite">No image loaded.</pre></div>
<aside class="panel"><h3>What happens to your image</h3><ul class="kv">
<li><span class="step-n">1</span><span>Transparency is flattened onto white; an animation keeps its first frame.</span></li>
<li><span class="step-n">2</span><span>Each box grows until the one-pixel ring around it is background, so descenders
and soft edges are covered.</span></li>
<li><span class="step-n">3</span><span>Each box is widened over background to a multiple of twice its height, so its
width says less about the length. It never covers other text.</span></li>
<li><span class="step-n">4</span><span>Boxes are filled black and the canvas encodes a new PNG: pixel data only, no
metadata.</span></li>
<li><span class="step-n">5</span><span>The page re-reads its own PNG and checks the chunks, that every box is one
solid colour, and that no ink touches a box's edge. The download appears only if that passes.</span></li></ul>
<p class="fine">The same engine as the command-line tool, whose verifier caught {e4.get("flagged", 0)} of
{e4.get("planted", 0)} planted leaks (E4). PDFs, and text found automatically in a PDF's text layer, need the
command-line tool: <code>pixelproof redact in.pdf out.pdf --find REGEX</code>.</p>
<p class="fine">Why not blur or pixelate instead? <a href="index.html#map">The map</a> shows they can be read back.</p>
</aside></div></div></main>
<script src="engine/redact.js"></script>
<script src="assets/redactor.js"></script>
""",
        footer(d)])


ICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="7" fill="#6d28d9"/>'
        '<rect x="6" y="9" width="4" height="4" fill="#ede9fe"/><rect x="10" y="9" width="4" height="4" fill="#c4b5fd"/>'
        '<rect x="6" y="13" width="4" height="4" fill="#a78bfa"/><rect x="10" y="13" width="4" height="4" fill="#ede9fe"/>'
        '<rect x="15" y="12" width="11" height="8" rx="1" fill="#0b0712"/></svg>\n')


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
    for name, png in demo_images(d).items():
        path = SITE / "assets" / f"demo-{name}.png"
        if not (path.exists() and same_pixels(path.read_bytes(), png)):  # zlib builds differ; pixels do not
            path.write_bytes(png)


def same_pixels(a: bytes, b: bytes) -> bool:
    import io
    from PIL import Image
    with Image.open(io.BytesIO(a)) as x, Image.open(io.BytesIO(b)) as y:
        return x.mode == y.mode and x.size == y.size and x.tobytes() == y.tobytes()


if __name__ == "__main__":
    main()
