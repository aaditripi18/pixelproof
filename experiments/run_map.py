"""E1, E2a, E2b: the safety map on held-out strings (PLAN.md).

    python -m experiments.run_map e1 --stage a1 [--workers 15]          A0 and A1 (CPU, hours), resumable
    python -m experiments.run_map e1 --stage final --a2-mosaic M.pt --a2-blur B.pt --alpha A
    (e2a: 8 fonts, A1 does not know the font and tries each dev font; e2b: JPEG 95..30)

Every cell of a type uses the same held-out strings (E1: 200, E2a/E2b: the first 100 of those), each
string with the same theme and paddings in every cell. Stage a1 writes one line per finished cell to
results/a1/<exp>.jsonl, stamped with the commit that computed it (the tree must be clean); stage final
adds A2 (batched, in this process), computes every verdict and records the ledger line, naming both
commits. Per-string character accuracies are recorded, so every verdict can be recomputed from the ledger.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from experiments import ledger
from experiments.cells import Cell, run_a0, run_a1, samples
from experiments.grid import e1_cells, e2a_cells, e2b_cells
from pixelproof import metrics as M, render as R, strings as S

SEED = 10_000  # the same layouts per string across the three maps
N = {"e1": 200, "e2a": 100, "e2b": 100}
CELLS = {"e1": e1_cells, "e2a": e2a_cells, "e2b": e2b_cells}
BEAM = 32
A1_DIR = ledger.ROOT / "results" / "a1"


# every file the A0/A1 computation of a cell depends on: rows from commits that agree on all of them are equivalent
ATTACK_PATHS = ("pixelproof/attacks/search.py", "pixelproof/attacks/prior.py", "pixelproof/render.py",
                "pixelproof/ops.py", "pixelproof/strings.py", "pixelproof/metrics.py", "pixelproof/names",
                "pixelproof/fonts", "experiments/cells.py", "experiments/grid.py")


def same_attack_code(commits) -> bool:
    """True if git shows no change in ATTACK_PATHS between the first commit and each other one."""
    commits = sorted(commits)
    for c in commits[1:]:
        r = subprocess.run(["git", "diff", "--quiet", commits[0], c, "--", *ATTACK_PATHS], cwd=ledger.ROOT,
                           capture_output=True)
        if r.returncode != 0:  # 1: differs; 128: unknown commit
            return False
    return True


def a1_job(args):
    exp, cell, deadline = args
    if deadline and time.time() > deadline:
        return cell, None, None  # past the time budget: left for another session
    smp = samples(cell, "heldout", N[exp], SEED)
    fonts = R.DEV_FONTS if exp == "e2a" else None
    return cell, run_a0(cell, smp, SEED), run_a1(cell, smp, BEAM, SEED, fonts)


def _brief(s: dict) -> dict:
    out = {k: s[k] for k in ("n", "char_acc", "exact1", "exact5", "per_string") if k in s}
    if "fallbacks" in s:
        out["fallbacks"] = s["fallbacks"]
    if "seconds" in s:
        out["seconds"] = round(s["seconds"], 1)
    return out


def _load(path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out[r["key"]] = r
    return out


def stage_a1(exp: str, workers: int, shard: tuple[int, int] = (0, 1), out_dir=None,
             deadline_hours: float | None = None, cells_idx: list[int] | None = None, tag: str | None = None) -> None:
    """A0 and A1 on every cell not yet in the output file; with a shard i/n only cells i, i+n, ...; with a
    deadline, cells not started by then are left for another session (a Kaggle notebook stops at 12 h)."""
    git = ledger.git_state()
    if git["dirty"]:
        sys.exit("commit first: stage a1 rows are stamped with the commit that computed them")
    out = Path(out_dir) if out_dir else A1_DIR
    out.mkdir(parents=True, exist_ok=True)
    if tag:  # a named part (e.g. leftover cells rerun on Kaggle): merged like a shard
        path = out / f"{exp}.{tag}.jsonl"
    else:
        path = out / (f"{exp}.jsonl" if shard == (0, 1) else f"{exp}.shard{shard[0]}of{shard[1]}.jsonl")
    done = _load(path)
    commits = {r["commit"] for r in done.values()} | {git["commit"]}
    if not same_attack_code(commits):
        sys.exit(f"{path} holds rows from {sorted(commits - {git['commit']})}, and the attack code differs from HEAD "
                 f"{git['commit']} (move the file aside to restart)")
    every = CELLS[exp]()
    chosen = [every[i] for i in cells_idx] if cells_idx is not None else every[shard[0]::shard[1]]
    cells = [c for c in chosen if c.key() not in done]
    deadline = time.time() + 3600 * deadline_hours if deadline_hours else None
    print(f"{exp} a1 shard {shard[0]}/{shard[1]}: {len(done)} cells done, {len(cells)} to run at {git['commit']}",
          flush=True)
    with mp.Pool(workers) as pool:
        for cell, a0, a1 in pool.imap_unordered(a1_job, [(exp, c, deadline) for c in cells]):
            if a0 is None:
                print(f"{cell.key():44s} left for another session (time budget)", flush=True)
                continue
            row = {"key": cell.key(), "commit": git["commit"], "cell": asdict(cell), "a0": _brief(a0),
                   "a1": _brief(a1), "a1_top1": a1["top1"]}
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row) + "\n")
            print(f'{row["key"]:44s} a0 {a0["char_acc"]:.2f} a1 {a1["char_acc"]:.2f} {a1["seconds"]:.0f}s', flush=True)


def merge_shards(exp: str) -> None:
    """Shard files (pulled from Kaggle) into results/a1/<exp>.jsonl; the rows' commits must agree on the attack
    code (same_attack_code)."""
    rows = _load(A1_DIR / f"{exp}.jsonl")
    for p in sorted(A1_DIR.glob(f"{exp}.*.jsonl")):  # shards and named parts
        rows.update(_load(p))
    commits = {r["commit"] for r in rows.values()}
    if not same_attack_code(commits):
        sys.exit(f"rows from commits whose attack code differs: {sorted(commits)}")
    order = [c.key() for c in CELLS[exp]()]
    with open(A1_DIR / f"{exp}.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for k in order:
            if k in rows:
                f.write(json.dumps(rows[k]) + "\n")
    print(f"{exp}: {len(rows)} of {len(order)} cells merged")


def stage_final(exp: str, a2_mosaic: str, a2_blur: str, alpha: float) -> None:
    from pixelproof.attacks.learned import Learned
    a1rows = _load(A1_DIR / f"{exp}.jsonl")
    missing = [c.key() for c in CELLS[exp]() if c.key() not in a1rows]
    if missing:
        sys.exit(f"stage a1 has {len(missing)} cells left (e.g. {missing[0]})")
    a2 = {"mosaic": Learned(a2_mosaic, alpha=alpha), "blur": Learned(a2_blur, alpha=alpha)}
    t0 = time.time()
    rows = []
    for cell in CELLS[exp]():
        r = a1rows[cell.key()]
        smp = samples(cell, "heldout", N[exp], SEED)
        model = a2[cell.op]
        before = model.fallbacks
        s2 = M.score(model.run_batch([s.image() for s in smp], cell.kind, seed=SEED), [s.text for s in smp])
        s2["fallbacks"] = model.fallbacks - before
        v1, v2 = M.cell_verdict(r["a1"], r["a0"]), M.cell_verdict(s2, r["a0"])
        rows.append({"key": cell.key(), "cell": asdict(cell), "x_height": R.x_height(cell.font_id, cell.size),
                     "strings_sha256": ledger.sha256_strings([s.text for s in smp]), "a0": r["a0"], "a1": r["a1"],
                     "a2": _brief(s2), "a1_verdict": v1, "a2_verdict": v2,
                     "verdict": M.combine(v1["verdict"], v2["verdict"])})
        print(f'{cell.key():44s} a1 {r["a1"]["char_acc"]:.2f} a2 {s2["char_acc"]:.2f} {rows[-1]["verdict"]}', flush=True)
    data = {"heldout_strings_sha256": {k: ledger.sha256_strings(S.stream(k, "heldout", N[exp])) for k in S.TYPES},
            "a2_mosaic_sha256": ledger.sha256_file(a2_mosaic), "a2_blur_sha256": ledger.sha256_file(a2_blur),
            "a1_rows_sha256": ledger.sha256_file(A1_DIR / f"{exp}.jsonl")}
    a1_commit = sorted({r["commit"] for r in a1rows.values()})
    ledger.record(exp, {"n": N[exp], "seed": SEED, "a1_beam": BEAM, "a2_alpha": alpha, "a2_beam": a2["mosaic"].beam,
                        "split": "heldout", "a1_commit": a1_commit},
                  {"cells": rows, "final_seconds": round(time.time() - t0),
                   "a1_seconds": round(sum(r["a1"].get("seconds", 0) for r in a1rows.values()))}, data)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=tuple(CELLS))
    ap.add_argument("--stage", choices=("a1", "final"), required=True)
    ap.add_argument("--a2-mosaic")
    ap.add_argument("--a2-blur")
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--shard", default="0/1", help="i/n: only cells i, i+n, ... (Kaggle CPU notebooks)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--deadline-hours", type=float, default=None)
    ap.add_argument("--merge", action="store_true", help="merge results/a1/<exp>.*.jsonl into <exp>.jsonl")
    ap.add_argument("--cells", default=None, help="comma-separated cell indices (overrides --shard)")
    ap.add_argument("--tag", default=None, help="output part name: results/a1/<exp>.<tag>.jsonl")
    a = ap.parse_args(argv)
    if a.merge:
        merge_shards(a.exp)
        return
    if a.stage == "a1":
        i, n = (int(v) for v in a.shard.split("/"))
        idx = [int(x) for x in a.cells.split(",")] if a.cells else None
        stage_a1(a.exp, a.workers, (i, n), a.out_dir, a.deadline_hours, idx, a.tag)
    else:
        if not (a.a2_mosaic and a.a2_blur and a.alpha is not None):
            sys.exit("stage final needs --a2-mosaic, --a2-blur and --alpha")
        stage_final(a.exp, a.a2_mosaic, a.a2_blur, a.alpha)


if __name__ == "__main__":
    main()
