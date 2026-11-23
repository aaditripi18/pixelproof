import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from pixelproof import strings as S

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_committed_fonts_match_the_registry():
    fetch = _load("fetch")
    reg = json.loads((ROOT / "data" / "registry.json").read_text(encoding="utf-8"))
    fonts = [(t, d) for t, d in fetch.targets(reg) if t.startswith("pixelproof/fonts/")]
    assert len(fonts) == 14  # 8 fonts + 6 licence files
    for target, digest in fonts:
        assert fetch.sha256((ROOT / target).read_bytes()) == digest, target


def test_fetch_refuses_a_hash_mismatch(tmp_path):
    fetch = _load("fetch")
    reg = {"sources": [{"id": "x", "url": "https://example.org/x.ttf", "sha256": "0" * 64, "target": "x.ttf"}]}
    with pytest.raises(SystemExit, match="mismatch"):
        fetch.fetch(reg, root=tmp_path, get=lambda url: b"not the file")
    assert not (tmp_path / "x.ttf").exists()
    good = {"sources": [{"id": "x", "url": "https://example.org/x.ttf", "sha256": fetch.sha256(b"ok"), "target": "x.ttf"}]}
    fetch.fetch(good, root=tmp_path, get=lambda url: b"ok")
    assert (tmp_path / "x.ttf").read_bytes() == b"ok" and fetch.check(good, root=tmp_path) == []


def test_name_lists_regenerate_from_the_pinned_census_files(tmp_path):
    """CI fetches census1990_names first (scripts/fetch.py --only census1990_names)."""
    build = _load("build_names")
    build.build(raw=ROOT / "data" / "raw", out=tmp_path)
    for f in ("first.tsv", "last.tsv"):
        assert (tmp_path / f).read_bytes() == (ROOT / "pixelproof" / "names" / f).read_bytes()


def test_name_lists_format():
    first = S._read_names("first.tsv")
    last = S._read_names("last.tsv")
    assert len(last) == 1000 and 900 < len(first) <= 1000
    assert all(re.fullmatch(r"[A-Z][a-z]+", n) for n in [*first, *last])
    assert next(iter(last)) == "Smith" and next(iter(first)) == "James"


@pytest.mark.parametrize("kind", S.TYPES)
def test_generators_produce_grammar_strings(kind):
    g = S.grammar(kind)
    alpha = set(S.alphabet(kind))
    for s in S.stream(kind, "dev", 300):
        assert g.contains(s) and set(s) <= alpha
    assert not g.contains("")


def _logp(g, s):
    st, total = g.start(), 0.0
    for c in s:
        lp, st = g.next(st)[c]
        total += lp
    return total + g.final(st)


def test_grammar_probabilities_are_exact():
    assert math.isclose(math.exp(_logp(S.grammar("digits"), "4111 1111 1111 1111")), 0.25 * 1e-15, rel_tol=1e-9)
    assert math.isclose(math.exp(_logp(S.grammar("hex"), "0" * 32)), 16.0 ** -32, rel_tol=1e-9)
    first, last = S._read_names("first.tsv"), S._read_names("last.tsv")
    pn = first["Mary"] / sum(first.values()) * last["Smith"] / sum(last.values())
    assert math.isclose(math.exp(_logp(S.grammar("name"), "Mary Smith")), pn, rel_tol=1e-9)
    # email: "johnsmith@..." also parses as first "john" + "" + last "smith"; one parse only, as the lists hold
    fl = {k.lower(): v / sum(first.values()) for k, v in first.items()}
    ll = {k.lower(): v / sum(last.values()) for k, v in last.items()}
    pe = fl["john"] * (1 / 3) * ll["smith"] * 0.5 * (1 / 3)
    assert math.isclose(math.exp(_logp(S.grammar("email"), "john.smith@example.org")), pe, rel_tol=1e-9)


def test_ambiguous_email_prefix_keeps_both_parses():
    g = S.grammar("email")
    st = g.start()
    for c in "john":
        st = g.next(st)[c][1]
    nxt = g.next(st)
    # 'johnny' continues the first name; 'john' + surname 'n...' (Nelson) starts the surname
    assert "n" in nxt and len(nxt["n"][1]) >= 2


def test_email_domains_are_reserved():
    for s in S.stream("email", "heldout", 500):
        assert s.split("@")[1] in S.DOMAINS


def test_sample_frequencies_follow_the_prior():
    names = S.stream("name", "dev", 4000)
    smith = sum(n.endswith(" Smith") for n in names) / len(names)
    last = S._read_names("last.tsv")
    assert abs(smith - last["Smith"] / sum(last.values())) < 0.01
    assert len(set(np.array(names))) > 3000  # combinations are spread out
