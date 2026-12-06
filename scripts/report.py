"""Generate docs/RESULTS.md and site/data.json from results/ledger.jsonl.

Never edit RESULTS.md or data.json by hand: rerun this script. Running it twice gives byte-identical
output (tested), so a regenerated tree has no diff. Every hypothesis verdict is computed here, by the
decision rule PLAN.md fixed before the run (H1-H12, H11b and H9b from the amendments of 2026-11-23 and
2026-11-24, H13, H3b and H4b from those of 2026-11-29,
H12b from that of 2026-12-01, H14 from that of 2026-12-05).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import ledger as ledger_mod  # noqa: E402
from experiments.grid import BLOCKS, SIGMAS, SIZES, TYPES  # noqa: E402
from experiments.grid_ext import E1B_PARAMS, EXT  # noqa: E402
from pixelproof import metrics as M  # noqa: E402

LEDGER = ROOT / "results" / "ledger.jsonl"
OUT = ROOT / "docs" / "RESULTS.md"
SITE_DATA = ROOT / "site" / "data.json"
IDS = ["H1", "H2", "H3", "H3b", "H4", "H4b", "H5", "H6", "H7", "H8", "H9", "H9b", "H10", "H11", "H11b", "H12", "H12b", "H13", "H14"]
NOT_RUN = "its experiment has no ledger line yet"


def latest(ledger=None) -> dict[str, dict]:
    """The last ledger line for each experiment name (later runs supersede earlier ones)."""
    runs: dict[str, dict] = {}
    for line in ledger_mod.read(ledger or LEDGER):
        runs[line["experiment"]] = line
    return runs


def src(line: dict) -> str:
    g = line["git"]
    return f"`{g['commit']}`" + (" (dirty)" if g.get("dirty") else "")


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _verdict(ok: bool | None) -> str:
    return "not judged" if ok is None else ("supported" if ok else "not supported")


def cells(run: dict) -> list[dict]:
    return run["results"]["cells"]


def best_acc(c: dict) -> float:
    return max(c["a1"]["char_acc"], c["a2"]["char_acc"])


def thresholds(e1: dict, op: str = "mosaic", e1b: dict | None = None) -> dict:
    """b* (or sigma*) per (size, type): smallest grid value with it and all larger ones safe; None = beyond the grid.
    With e1b, on the extended grid (E1 and E1b together, amendment 2026-11-29 (2))."""
    grid = (BLOCKS if op == "mosaic" else SIGMAS) if e1b is None else EXT[op]
    pool = cells(e1) + (cells(e1b) if e1b else [])
    out = {}
    for size in SIZES:
        for t in TYPES:
            cs = {c["cell"]["param"]: c["verdict"] for c in pool
                  if c["cell"]["op"] == op and c["cell"]["size"] == size and c["cell"]["kind"] == t}
            out[(size, t)] = M.threshold([float(p) for p in grid], [cs[float(p)] for p in grid])
    return out


def _fmt_thr(v, op="mosaic", ext=False) -> str:
    top = (BLOCKS[-1] if op == "mosaic" else SIGMAS[-1]) if not ext else EXT[op][-1]
    return f"> {top:g}" if v is None else f"{v:g}"


# ------------------------------------------------------------------ hypotheses

def h1(runs):
    e1 = runs.get("e1")
    if not e1:
        return None, NOT_RUN
    sel = [c for c in cells(e1) if c["cell"]["op"] == "mosaic" and c["cell"]["param"] <= c["x_height"]]
    k = sum(c["verdict"] == "leaky" for c in sel)
    share = k / len(sel)
    return share >= 0.75, f"{k} of {len(sel)} mosaic cells with block <= x-height are leaky ({pct(share)}; rule >= 75%)"


def h2(runs):
    e1, e2b = runs.get("e1"), runs.get("e2b")
    if not (e1 and e2b):
        return None, NOT_RUN
    png = [c["a1"]["char_acc"] - c["a2"]["char_acc"] for c in cells(e1) if c["cell"]["size"] == 16]
    jp = [c["a1"]["char_acc"] - c["a2"]["char_acc"] for c in cells(e2b) if c["cell"]["jpeg"] <= 75]
    lo1, hi1 = M.bootstrap_mean_ci(np.array(png))
    lo2, hi2 = M.bootstrap_mean_ci(np.array(jp))
    ok = lo1 > 0 and hi2 < 0
    return ok, (f"A1 - A2 character accuracy: png {np.mean(png):+.3f} [{lo1:+.3f}, {hi1:+.3f}] over {len(png)} cells; "
                f"JPEG q <= 75 {np.mean(jp):+.3f} [{lo2:+.3f}, {hi2:+.3f}] over {len(jp)} cells "
                f"(rule: png interval above 0 and JPEG interval below 0)")


def h3(runs):
    e1 = runs.get("e1")
    if not e1:
        return None, NOT_RUN
    return _h3(thresholds(e1), e1)


def h3b(runs):
    e1, e1b = runs.get("e1"), runs.get("e1b")
    if not (e1 and e1b):
        return None, NOT_RUN
    return _h3(thresholds(e1, "mosaic", e1b), e1, "the extended grid")


def _h3(thr, e1, where="the grid"):
    xh = {c["cell"]["size"]: c["x_height"] for c in cells(e1)}
    parts, holds, judgeable = [], 0, 0
    for t in TYPES:
        ratios = [thr[(s, t)] / xh[s] for s in SIZES if thr[(s, t)] is not None]
        if len(ratios) < 3:
            parts.append(f"{t}: b* inside {where} at {len(ratios)} sizes (needs 3)")
            continue
        judgeable += 1
        f = max(ratios) / min(ratios)
        holds += f <= 1.5
        parts.append(f"{t}: b*/x-height {min(ratios):.2f}-{max(ratios):.2f}, factor {f:.2f}")
    if judgeable < 3:
        return None, "; ".join(parts) + f" -- only {judgeable} types have 3 sizes with b* in {where} (rule needs 3)"
    return holds >= 3, "; ".join(parts) + f" -- {holds} of 4 types within a factor 1.5 on {where} (rule: >= 3)"


def h4(runs):
    e1 = runs.get("e1")
    if not e1:
        return None, NOT_RUN
    return _h4(thresholds(e1))


def h4b(runs):
    e1, e1b = runs.get("e1"), runs.get("e1b")
    if not (e1 and e1b):
        return None, NOT_RUN
    return _h4(thresholds(e1, "mosaic", e1b), ext=True)


def _h4(thr, ext=False):
    def val(v):
        return math.inf if v is None else v
    wins = sum(val(thr[(s, "digits")]) > val(thr[(s, "hex")]) for s in SIZES)
    detail = ", ".join(f"{s}px {_fmt_thr(thr[(s, 'digits')], ext=ext)} vs {_fmt_thr(thr[(s, 'hex')], ext=ext)}"
                       for s in SIZES)
    return wins >= 3, f"b*(digits) vs b*(hex): {detail}; digits larger at {wins} of 4 sizes (rule: >= 3, ties against)"


def sigma_match(b: float) -> float:
    target = b / math.sqrt(12)
    return min(SIGMAS, key=lambda s: (abs(s - target), s))


def h5(runs):
    e1 = runs.get("e1")
    if not e1:
        return None, NOT_RUN
    by = {(c["cell"]["op"], c["cell"]["param"], c["cell"]["size"], c["cell"]["kind"]): c for c in cells(e1)}
    pairs = [(by[("blur", float(sigma_match(b)), s, t)], by[("mosaic", float(b), s, t)])
             for b in BLOCKS for s in SIZES for t in TYPES]
    k = sum(best_acc(bl) >= best_acc(mo) for bl, mo in pairs)
    return k / len(pairs) >= 0.75, (f"blur at matched variance >= mosaic (best attack) in {k} of {len(pairs)} pairs "
                                    f"({pct(k / len(pairs))}; rule >= 75%)")


def h6_counts(runs):
    """(cells leaky on png at 16 px, of those still leaky at JPEG q 50), or None without E1 and E2b."""
    e1, e2b = runs.get("e1"), runs.get("e2b")
    if not (e1 and e2b):
        return None
    leaky_png = {(c["cell"]["op"], c["cell"]["param"], c["cell"]["kind"]) for c in cells(e1)
                 if c["cell"]["size"] == 16 and c["verdict"] == "leaky"}
    q50 = {(c["cell"]["op"], c["cell"]["param"], c["cell"]["kind"]): c["verdict"] for c in cells(e2b)
           if c["cell"]["jpeg"] == 50}
    return len(leaky_png), sum(q50[x] == "leaky" for x in leaky_png)


def h6(runs):
    hc = h6_counts(runs)
    if hc is None:
        return None, NOT_RUN
    n, k = hc
    if not n:
        return None, "no cell at 16 px is leaky on png"
    return k / n >= 0.5, f"{k} of {n} cells leaky on png are still leaky at JPEG q 50 ({pct(k / n)}; rule >= 50%)"


def h7_lift(runs):
    """(held-out-font lift, dev-font lift, settings) for A2 in E2a, or None (no run, or no eligible setting)."""
    e2a = runs.get("e2a")
    if not e2a:
        return None
    from pixelproof import render as R
    lift: dict = {}
    for c in cells(e2a):
        k = (c["cell"]["op"], c["cell"]["param"], c["cell"]["kind"])
        lift.setdefault(k, {})[c["cell"]["font_id"]] = c["a2_verdict"]["lift"]
    eligible = [k for k, v in lift.items() if np.mean([v[f] for f in R.DEV_FONTS]) >= 0.05]
    if not eligible:
        return None
    dev = np.mean([np.mean([lift[k][f] for f in R.DEV_FONTS]) for k in eligible])
    held = np.mean([np.mean([lift[k][f] for f in R.HELDOUT_FONTS]) for k in eligible])
    return float(held), float(dev), len(eligible)


def h7(runs):
    if not runs.get("e2a"):
        return None, NOT_RUN
    hl = h7_lift(runs)
    if hl is None:
        return None, "no setting has a dev-font lift >= 0.05"
    held, dev, n = hl
    r = held / dev
    return r >= 0.7, (f"A2 lift on the held-out fonts {held:.3f} vs dev fonts {dev:.3f} over {n} settings: "
                      f"{pct(r)} retained (rule >= 70%)")


def h8_shares(runs):
    """Share of single-character substitutions that change the mosaic, per block size (E3), or None."""
    e3 = runs.get("e3_information")
    if not e3:
        return None
    rows = [c for c in e3["results"]["cells"] if c["cell"]["op"] == "mosaic"]
    shares = {}
    for b in BLOCKS:
        sel = [c for c in rows if c["cell"]["param"] == b]
        shares[b] = sum(c["changed"] for c in sel) / sum(c["substitutions"] for c in sel)
    return shares


def h8(runs):
    shares = h8_shares(runs)
    if shares is None:
        return None, NOT_RUN
    ok = all(v >= 0.9 for v in shares.values())
    return ok, ("share of single-character substitutions that change the mosaic: " +
                ", ".join(f"{b} px {pct(v)}" for b, v in shares.items()) + " (rule: >= 90% at every block size)")


def h9(runs):
    e4 = runs.get("e4_redactor")
    if not e4:
        return None, NOT_RUN
    r = e4["results"]
    missed = {k: v["n"] - v["flagged"] for k, v in r["leak_classes"].items() if v["flagged"] < v["n"]}
    ok = not missed and r["outputs_passed"] == r["outputs_total"]
    total = sum(v["n"] for v in r["leak_classes"].values())
    flagged = sum(v["flagged"] for v in r["leak_classes"].values())
    return ok, (f"verify flagged {flagged} of {total} planted leaks in {len(r['leak_classes'])} classes"
                + (f" (missed: {missed})" if missed else "") +
                f"; passed {r['outputs_passed']} of {r['outputs_total']} pixelproof outputs (rule: 100% and 100%)")


def h9b(runs):
    e4b = runs.get("e4b")
    if not e4b:
        return None, NOT_RUN
    r = e4b["results"]
    ok = r["outputs_passed"] == r["outputs_total"] and r["ink_outside_docs"] == 0
    return ok, (f"fresh documents: verify passed {r['outputs_passed']} of {r['outputs_total']} outputs; "
                f"{r['ink_outside_docs']} left ink of the secret outside their boxes (rule: all pass, none leave ink)")


def h10(runs):
    e4 = runs.get("e4_redactor")
    if not e4:
        return None, NOT_RUN
    at = e4["results"]["attacks"]
    ok = all(v["verdict"] == "safe" for v in at.values())
    return ok, "; ".join(f"{k}: A1 {v['a1']['char_acc']:.3f}, A2 {v['a2']['char_acc']:.3f} vs A0 {v['a0']['char_acc']:.3f}"
                         f" -> {v['verdict']}" for k, v in at.items()) + " (rule: safe for every type)"


def h11(runs):
    e6 = runs.get("e6_length")
    if not e6:
        return None, NOT_RUN
    acc = e6["results"]["accuracy"]
    ok = all(acc[k]["pooled"]["tight"] >= 0.8 and acc[k]["pooled"]["pixelproof"] <= 0.25 for k in ("email", "name"))
    return ok, "; ".join(f"{k}: exact length from tight boxes {pct(acc[k]['pooled']['tight'])}, from pixelproof's "
                         f"{pct(acc[k]['pooled']['pixelproof'])}" for k in ("email", "name")) + \
        " (rule: tight >= 80% and pixelproof <= 25% for both)"


def h11b(runs):
    e6 = runs.get("e6_length")
    if not e6:
        return None, NOT_RUN
    acc = e6["results"]["accuracy"]
    ok = all(acc[k]["pooled"]["tight_within1"] >= 0.8 and
             acc[k]["pooled"]["pixelproof_mae"] >= 2 * acc[k]["pooled"]["tight_mae"] for k in ("email", "name"))
    return ok, "; ".join(f"{k}: tight within one character {pct(acc[k]['pooled']['tight_within1'])}, mean length error "
                         f"{acc[k]['pooled']['tight_mae']:.2f} tight vs {acc[k]['pooled']['pixelproof_mae']:.2f} pixelproof"
                         for k in ("email", "name")) + " (rule: >= 80% within one, error at least doubled, both types)"


def h12(runs):
    e5 = runs.get("e5_specialist")
    if not e5:
        return None, NOT_RUN
    pairs = e5["results"]["pairs"]
    eligible = [p for p in pairs if p["b_star"] is not None]
    if not eligible:
        return None, "no pair has a safe block size inside the grid"
    turned = sum(p["specialist_verdict_at_b_star"] == "leaky" for p in eligible)
    return turned <= 1, (f"the specialist turned the threshold cell from safe to leaky in {turned} of {len(eligible)} "
                         f"pairs (rule: at most 1 of 4)")


def h12b(runs):
    e5 = runs.get("e5_specialist")
    if not e5:
        return None, NOT_RUN
    ts = e5["results"]["targets"]
    turned = sum(t["specialist_verdict"] == "leaky" for t in ts)
    detail = f"the specialist turned the threshold cell leaky in {turned} of {len(ts)} targets on the extended grid"
    if len(ts) < 4:
        return None, detail + " (rule needs at least 4 targets)"
    return turned <= len(ts) / 4, detail + " (rule: at most a quarter)"


def h13(runs):
    e7 = runs.get("e7_tools")
    if not e7:
        return None, NOT_RUN
    mapped = [t for t in e7["results"]["tools"] if t["op"]]
    leaky = [t for t in mapped if t["summary"] == "leaky"]
    row = e7["results"]["summary_row"].replace("|", " at ") + " px"
    return bool(leaky), ("; ".join(f"{t['tool']} {t['feature']} ({t['op']} {t['value']:g}, looked up at {t['grid_value']:g}): "
                                   f"{t['summary']}" for t in mapped) +
                         f" ({row}; rule: supported if at least one mapped default is leaky)")


def h14(runs):
    e8 = runs.get("e8_specialist")
    if not e8:
        return None, NOT_RUN
    ts = e8["results"]["targets"]
    if not ts:
        return None, "no row of the extended blur grid has a threshold"
    safe = sum(t["specialist_verdict"] == "safe" for t in ts)
    leaky = sum(t["specialist_verdict"] == "leaky" for t in ts)
    detail = "; ".join(f"{t['size']}px {t['kind']} at sigma {t['star']:g}: {t['specialist_verdict']}" for t in ts)
    return (len(ts) >= 5 and safe >= 4 and leaky == 0,
            f"{detail} -- safe in {safe} of {len(ts)}, leaky in {leaky} (rule: safe in at least 4 of 5, leaky in none)")


RULES = {"H1": h1, "H2": h2, "H3": h3, "H3b": h3b, "H4": h4, "H4b": h4b, "H5": h5, "H6": h6, "H7": h7, "H8": h8, "H9": h9, "H9b": h9b, "H10": h10,
         "H11": h11, "H11b": h11b, "H12": h12, "H12b": h12b, "H13": h13, "H14": h14}


def hypotheses(runs: dict) -> list[dict]:
    out = []
    for h in IDS:
        ok, evidence = RULES[h](runs)
        out.append({"id": h, "verdict": _verdict(ok), "evidence": evidence})
    return out


# ------------------------------------------------------------------ tables

def map_table(e1: dict, op: str) -> list[str]:
    grid = BLOCKS if op == "mosaic" else SIGMAS
    mark = {"leaky": "L", "partial": "p", "safe": "."}
    lines = [f"| size, type | " + " | ".join(f"{p:g}" for p in grid) + " | threshold |",
             "|---|" + "---|" * (len(grid) + 1)]
    by = {(c["cell"]["param"], c["cell"]["size"], c["cell"]["kind"]): c for c in cells(e1) if c["cell"]["op"] == op}
    thr = thresholds(e1, op)
    for s in SIZES:
        for t in TYPES:
            row = [f"{mark[by[(float(p), s, t)]['verdict']]} {best_acc(by[(float(p), s, t)]):.2f}" for p in grid]
            lines.append(f"| {s}px {t} | " + " | ".join(row) + f" | {_fmt_thr(thr[(s, t)], op)} |")
    return lines


def e1b_table(e1: dict, e1b: dict, op: str) -> list[str]:
    """E1b's cells (combined verdict, better accuracy, A1/A2 verdicts) and the thresholds on the extended grid."""
    grid = E1B_PARAMS[op]
    mark = {"leaky": "L", "partial": "p", "safe": "."}
    lines = [f"| size, type | " + " | ".join(f"{p:g}" for p in grid) + " | threshold (extended grid) |",
             "|---|" + "---|" * (len(grid) + 1)]
    by = {(c["cell"]["param"], c["cell"]["size"], c["cell"]["kind"]): c for c in cells(e1b) if c["cell"]["op"] == op}
    thr = thresholds(e1, op, e1b)
    for s in SIZES:
        for t in TYPES:
            row = []
            for p in grid:
                c = by[(float(p), s, t)]
                row.append(f"{mark[c['verdict']]} {best_acc(c):.2f} "
                           f"({mark[c['a1_verdict']['verdict']]}/{mark[c['a2_verdict']['verdict']]})")
            lines.append(f"| {s}px {t} | " + " | ".join(row) + f" | {_fmt_thr(thr[(s, t)], op, ext=True)} |")
    return lines


def results_md(runs: dict) -> str:
    L = ["# Results", "", "Generated by `scripts/report.py` from `results/ledger.jsonl`. Do not edit by hand.", "",
         "## Hypothesis verdicts", "", "| Hypothesis | Verdict | Evidence |", "|---|---|---|"]
    L += [f"| {h['id']} | {h['verdict']} | {h['evidence']} |" for h in hypotheses(runs)]
    e1 = runs.get("e1")
    if e1:
        L += ["", "## E1: the safety map", "",
              f"Held-out, {e1['config']['n']} strings per cell, Liberation Sans, png; run {src(e1)}. Each cell: "
              "verdict (L leaky, p partial, . safe) and the better attack's character accuracy. Threshold: the "
              "smallest value with it and every larger one safe.", "", "### Mosaic (block size, px)", ""]
        L += map_table(e1, "mosaic")
        L += ["", "### Gaussian blur (sigma, px)", ""]
        L += map_table(e1, "blur")
    e1b = runs.get("e1b")
    if e1 and e1b:
        L += ["", "## E1b: the map extended until safety appears", "",
              f"Held-out, {e1b['config']['n']} strings per cell (the first of E1's, same layouts); run {src(e1b)}. "
              "Each cell: verdict, the better attack's character accuracy, and (A1/A2) verdicts. A2 was trained "
              "on blocks up to 24 and sigma up to 12. Threshold on the E1 and E1b grids together.", "",
              "### Mosaic (block size, px)", ""]
        L += e1b_table(e1, e1b, "mosaic")
        L += ["", "### Gaussian blur (sigma, px)", ""]
        L += e1b_table(e1, e1b, "blur")
    e7 = runs.get("e7_tools")
    if e7:
        L += ["", "## E7: default settings of real tools on the map", "",
              f"Each default read from the tool's source at a pinned commit; looked up in E1 {src(e7)}. Verdict for "
              f"{e7['results']['summary_row'].replace('|', ' at ')} px; the ledger line holds every type and size.", "",
              "| Tool | Feature | Default | On the map | Verdict | Source |", "|---|---|---|---|---|---|"]
        for t in e7["results"]["tools"]:
            on = f"{t['op']} {t['grid_value']:g}" if t["op"] else "no: " + t["reason"]
            L.append(f"| {t['tool']} | {t['feature']} | {t['how']} | {on} | {t.get('summary', '-')} | {t['source']} |")
    e8 = runs.get("e8_specialist")
    if e8:
        L += ["", "## E8: a specialist at every safe blur threshold", "",
              f"Each target: the general blur A2 fine-tuned on that one setting; 200 fresh held-out strings at the "
              f"threshold and the next smaller sigma, scored by A0, the general A2 and the specialist ({src(e8)}). "
              "Character accuracy and verdict.", "",
              "| Size, type | Sigma | A0 | General A2 | Specialist |", "|---|---|---|---|---|"]
        for t in e8["results"]["targets"]:
            for r in t["rows"]:
                L.append(f"| {t['size']}px {t['kind']} | {r['param']:g}{' (threshold)' if r['param'] == t['star'] else ''} | "
                         f"{r['a0']['char_acc']:.3f} | {r['general']['char_acc']:.3f} {r['general']['verdict']} | "
                         f"{r['specialist']['char_acc']:.3f} {r['specialist']['verdict']} |")
    L += ["", "## Runs", ""]
    if runs:
        L += ["| Experiment | Commit | Time (UTC) |", "|---|---|---|"]
        L += [f"| {name} | {src(r)} | {r['time']} |" for name, r in sorted(runs.items())]
    else:
        L.append("The ledger has no runs.")
    return "\n".join(L) + "\n"


PLAN = ROOT / "PLAN.md"
EXTENDS = {"H3b": "H3", "H4b": "H4"}


def titles(plan: Path = PLAN) -> dict[str, str]:
    """Each hypothesis's one-line statement, as PLAN.md words it (`- **H1. Statement.** rule ...`)."""
    import re
    out = {}
    for m in re.finditer(r"^- \*\*(H\d+b?)\.(.*?)\*\*", plan.read_text(encoding="utf-8"), re.M):
        t = m.group(2).strip().rstrip(".")
        if t:
            out.setdefault(m.group(1), t)
    for h, base in EXTENDS.items():
        out.setdefault(h, f"{out.get(base, base)}, on the extended grid")
    return out


def _cell(c: dict, grid: str) -> dict:
    return {"op": c["cell"]["op"], "param": c["cell"]["param"], "size": c["cell"]["size"], "kind": c["cell"]["kind"],
            "verdict": c["verdict"], "a0": round(c["a0"]["char_acc"], 4), "a1": round(c["a1"]["char_acc"], 4),
            "a2": round(c["a2"]["char_acc"], 4), "grid": grid}


def site_data(runs: dict) -> dict:
    names = titles()
    hs = [{**h, "title": names.get(h["id"], "")} for h in hypotheses(runs)]
    data = {"hypotheses": hs,
            "runs": [{"experiment": n, "commit": r["git"]["commit"]} for n, r in sorted(runs.items())]}
    e1, e1b = runs.get("e1"), runs.get("e1b")
    if e1:
        data["map"] = [_cell(c, "e1") for c in cells(e1)] + ([_cell(c, "e1b") for c in cells(e1b)] if e1b else [])
        data["e1_commit"] = e1["git"]["commit"]
        data["thresholds"] = [{"op": op, "size": s, "kind": k, "value": v}
                              for op in ("mosaic", "blur")
                              for (s, k), v in sorted(thresholds(e1, op, e1b).items())]
        data["ext_top"] = {op: EXT[op][-1] if e1b else (BLOCKS if op == "mosaic" else SIGMAS)[-1]
                           for op in ("mosaic", "blur")}
    if e1b:
        data["e1b_commit"] = e1b["git"]["commit"]
    for name in ("e4_redactor", "e4b"):
        r = runs.get(name)
        if r:
            rr = r["results"]
            data[name] = {"planted": sum(v["n"] for v in rr["leak_classes"].values()),
                          "flagged": sum(v["flagged"] for v in rr["leak_classes"].values()),
                          "classes": len(rr["leak_classes"]), "outputs_passed": rr["outputs_passed"],
                          "outputs_total": rr["outputs_total"], "ink_outside": rr["ink_outside_docs"]}
    facts = {}
    hc = h6_counts(runs)
    if hc and hc[0]:
        facts["h6_still_leaky"] = round(hc[1] / hc[0], 4)
    hl = h7_lift(runs)
    if hl:
        facts["h7_retained"] = round(hl[0] / hl[1], 4)
    shares = h8_shares(runs)
    if shares:
        facts["h8_block"], facts["h8_changed"] = BLOCKS[-1], round(shares[BLOCKS[-1]], 4)
    e0 = runs.get("e0_validation")
    if e0:
        imp = e0["results"]["b"]["impossible"]
        facts.update({"e0b_block": e0["results"]["b"]["impossible_block"], "e0b_a1": round(imp["a1"]["char_acc"], 4),
                      "e0b_a0": round(imp["a0"]["char_acc"], 4), "e0b_commit": e0["git"]["commit"]})
    data["facts"] = facts
    e8 = runs.get("e8_specialist")
    if e8:
        data["e8"] = {"commit": e8["git"]["commit"], "n": e8["config"]["n"],
                      "minutes": e8["config"]["minutes_per_target"],
                      "targets": [{"size": t["size"], "kind": t["kind"], "star": t["star"],
                                   "rows": [{"param": r["param"], "a0": round(r["a0"]["char_acc"], 4),
                                             "general": round(r["general"]["char_acc"], 4),
                                             "general_verdict": r["general"]["verdict"],
                                             "specialist": round(r["specialist"]["char_acc"], 4),
                                             "specialist_verdict": r["specialist"]["verdict"]} for r in t["rows"]]}
                                  for t in e8["results"]["targets"]]}
    e7 = runs.get("e7_tools")
    if e7:
        data["tools"] = [{k: t.get(k) for k in ("tool", "feature", "op", "value", "how", "source", "reason", "grid_value",
                                                  "summary")} for t in e7["results"]["tools"]]
    return data


def main() -> None:
    runs = latest(LEDGER)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(results_md(runs), encoding="utf-8", newline="\n")
    SITE_DATA.parent.mkdir(parents=True, exist_ok=True)
    SITE_DATA.write_text(json.dumps(site_data(runs), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
