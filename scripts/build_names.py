"""Build the committed name lists from the pinned US Census 1990 files (scripts/fetch.py first).

pixelproof/names/first.tsv: the 500 most frequent male and 500 most frequent female first
names, weight = frequency (percent of the sex) / 2, summed for names on both lists.
pixelproof/names/last.tsv: the 1,000 most frequent surnames, weight = frequency (percent).
Names are written in title case ("SMITH" -> "Smith"). Deterministic: rerunning gives the
same bytes (tested).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "pixelproof" / "names"
N_FIRST_PER_SEX = 500
N_LAST = 1000


def read_census(path: Path, n: int) -> list[tuple[str, float]]:
    rows = []
    with open(path, encoding="ascii") as f:
        for line in f:
            name, freq, _cum, rank = line.split()
            rows.append((int(rank), name, float(freq)))
    rows.sort()
    return [(name.capitalize(), freq) for _rank, name, freq in rows[:n]]


def build(raw: Path = RAW, out: Path = OUT) -> None:
    first: dict[str, float] = {}
    for sex in ("male", "female"):
        for name, freq in read_census(raw / f"dist.{sex}.first", N_FIRST_PER_SEX):
            first[name] = first.get(name, 0.0) + freq / 2
    last = read_census(raw / "dist.all.last", N_LAST)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "first.tsv", sorted(first.items(), key=lambda kv: (-kv[1], kv[0])))
    _write(out / "last.tsv", last)


def _write(path: Path, rows: list[tuple[str, float]]) -> None:
    path.write_text("".join(f"{n}\t{w:.4f}\n" for n, w in rows), encoding="ascii", newline="\n")


if __name__ == "__main__":
    build()
