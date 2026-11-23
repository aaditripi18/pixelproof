"""Download every source in data/registry.json, verify SHA-256, and write the targets.

    python scripts/fetch.py            # fetch all; refuses any mismatch (exit 1)
    python scripts/fetch.py --check    # offline: verify the targets already on disk
    python scripts/fetch.py --only census1990_names

Archives are read in memory; only the listed members are written, each checked
against its own hash.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data" / "registry.json"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def targets(reg: dict) -> list[tuple[str, str]]:
    """(target path, sha256) for every file the registry produces."""
    out = []
    for s in reg["sources"]:
        if "members" in s:
            out += [(m["target"], m["sha256"]) for m in s["members"].values()]
        else:
            out.append((s["target"], s["sha256"]))
    return out


def check(reg: dict, root: Path = ROOT) -> list[str]:
    bad = []
    for target, digest in targets(reg):
        p = root / target
        if not p.exists() or sha256(p.read_bytes()) != digest:
            bad.append(target)
    return bad


def _members(url: str, blob: bytes, names: list[str]) -> dict[str, bytes]:
    if url.endswith((".tar.gz", ".tgz")):
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as t:
            return {n: t.extractfile(n).read() for n in names}
    if url.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            return {n: z.read(n) for n in names}
    raise ValueError(f"unknown archive type: {url}")


def download(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("https only")
    req = urllib.request.Request(url, headers={"User-Agent": "pixelproof-fetch"})
    with urllib.request.urlopen(req, timeout=120) as r:  # nosec B310 - https only, hash-checked
        return r.read()


def fetch(reg: dict, root: Path = ROOT, get=download, only: str | None = None) -> None:
    for s in reg["sources"]:
        if only and s["id"] != only:
            continue
        blob = get(s["url"])
        if sha256(blob) != s["sha256"]:
            raise SystemExit(f"{s['id']}: SHA-256 mismatch, refusing ({sha256(blob)})")
        files = _members(s["url"], blob, list(s["members"])) if "members" in s else {None: blob}
        for name, data in files.items():
            spec = s["members"][name] if name else s
            if sha256(data) != spec["sha256"]:
                raise SystemExit(f"{s['id']}:{name}: SHA-256 mismatch, refusing")
            out = root / spec["target"]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
        print(f"ok {s['id']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", help="fetch one source id (CI fetches only the name lists)")
    a = ap.parse_args(argv)
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if a.check:
        bad = check(reg)
        print("\n".join(f"missing or changed: {b}" for b in bad) or "all targets match")
        return 1 if bad else 0
    fetch(reg, only=a.only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
