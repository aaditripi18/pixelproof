"""Append-only experiment ledger: one JSON line per run in results/ledger.jsonl.

Every number in docs/RESULTS.md traces to a ledger line, and every line names the
git commit (and whether the tree was dirty), the environment and the data hashes.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pixelproof

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "results" / "ledger.jsonl"
PACKAGES = ("numpy", "pillow", "torch")


def git_state() -> dict:
    def run(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:  # no git (a container built from an archive)
            return ""

    commit = run("rev-parse", "--short", "HEAD")
    if not commit and os.environ.get("PIXELPROOF_COMMIT"):
        # a Kaggle notebook: no git, code unpacked from `git archive` of that clean commit
        return {"commit": os.environ["PIXELPROOF_COMMIT"], "dirty": False, "where": "kaggle"}
    return {"commit": commit or "none", "dirty": bool(run("status", "--porcelain", "--", "pixelproof", "experiments"))}


def env() -> dict:
    out = {"python": platform.python_version(), "pixelproof": pixelproof.__version__}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            pass
    return out


def sha256_strings(strings: list[str]) -> str:
    """Hash of a string set, order included (one string per line, UTF-8)."""
    return hashlib.sha256("\n".join(strings).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record(experiment: str, config: dict, results: dict, data: dict | None = None, ledger: Path = LEDGER,
           git: dict | None = None) -> dict:
    """`git` overrides the local state for a run made elsewhere (a Kaggle notebook names its own commit)."""
    line = {
        "experiment": experiment,
        "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git": git or git_state(),
        "env": env(),
        "data": data or {},
        "config": config,
        "results": results,
    }
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a", encoding="utf-8", newline="\n") as f:  # LF on every OS (the file is committed)
        f.write(json.dumps(line, default=_jsonable, sort_keys=True) + "\n")
    return line


def read(ledger: Path = LEDGER) -> list[dict]:
    if not ledger.exists():
        return []
    with open(ledger, encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def _jsonable(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")
