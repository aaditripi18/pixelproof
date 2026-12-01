"""Each experiment end to end on a tiny scale, into a temporary ledger (regression: E6 crashed at its ledger write
because the results mixed integer and string keys)."""

import json

from experiments import e6_length, ledger


def test_e6_small(tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    real = ledger.record
    monkeypatch.setattr(ledger, "record", lambda *a, **k: real(*a, **{**k, "ledger": path}))
    monkeypatch.setattr(e6_length, "SIZES", (16,))
    e6_length.main(["--n-dev", "30", "--n", "10"])
    line = json.loads(path.read_text(encoding="utf-8"))
    pooled = line["results"]["accuracy"]["email"]["pooled"]
    assert set(pooled) >= {"tight", "pixelproof", "tight_within1", "pixelproof_mae"}


def test_map_shards_merge(tmp_path, monkeypatch):
    """Stage a1 split into shards (Kaggle CPU notebooks) and merged back gives every cell once, in grid order."""
    import pytest
    from experiments import run_map
    from experiments.cells import Cell
    cells = [Cell("name", "mosaic", 6, 16), Cell("name", "mosaic", 8, 16), Cell("name", "blur", 2, 16)]
    monkeypatch.setitem(run_map.CELLS, "e1", lambda: cells)
    monkeypatch.setitem(run_map.N, "e1", 2)
    monkeypatch.setattr(run_map, "A1_DIR", tmp_path)
    monkeypatch.setattr(run_map.ledger, "git_state", lambda: {"commit": "abc1234", "dirty": False})
    run_map.stage_a1("e1", 1, (0, 2), tmp_path)
    run_map.stage_a1("e1", 1, (1, 2), tmp_path)
    run_map.merge_shards("e1")
    rows = [json.loads(s) for s in (tmp_path / "e1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["key"] for r in rows] == [c.key() for c in cells] and {r["commit"] for r in rows} == {"abc1234"}
    # rows from another commit are refused
    (tmp_path / "e1.shard9of9.jsonl").write_text(json.dumps({**rows[0], "commit": "zzz"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        run_map.merge_shards("e1")


def test_map_leftover_cells_rerun_as_parts(tmp_path, monkeypatch):
    """Regression: Kaggle's 12 h limit cancelled shards with cells still running. The missing cells are found,
    packed `per` to a notebook (slowest first), rerun as named parts, and merged with the shard rows."""
    import importlib.util
    from pathlib import Path
    from experiments import run_map
    from experiments.cells import Cell
    cells = [Cell("name", "mosaic", 6, 16), Cell("name", "mosaic", 8, 16), Cell("name", "blur", 2, 16),
             Cell("name", "blur", 3, 16)]
    monkeypatch.setitem(run_map.CELLS, "e1", lambda: cells)
    monkeypatch.setitem(run_map.N, "e1", 2)
    monkeypatch.setattr(run_map, "A1_DIR", tmp_path)
    monkeypatch.setattr(run_map.ledger, "git_state", lambda: {"commit": "abc1234", "dirty": False})
    run_map.stage_a1("e1", 1, (0, 4), tmp_path)  # a "cancelled" shard: only cell 0 finished
    spec = importlib.util.spec_from_file_location("kag_rest", Path(__file__).resolve().parents[1] / "scripts" / "kaggle.py")
    kag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kag)
    jobs = kag.rest_jobs("e1", per=2)
    assert [n for n, _ in jobs] == ["pixelproof-e1-a1-rest0", "pixelproof-e1-a1-rest1"]
    assert jobs[0][1][jobs[0][1].index("--cells") + 1] == "2,3"  # blur first
    for name, argv in jobs:
        a = argv[argv.index("--cells") + 1]
        tag = argv[argv.index("--tag") + 1]
        run_map.stage_a1("e1", 1, out_dir=tmp_path, cells_idx=[int(x) for x in a.split(",")], tag=tag)
    assert kag.rest_jobs("e1") == []
    run_map.merge_shards("e1")
    rows = [json.loads(s) for s in (tmp_path / "e1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["key"] for r in rows] == [c.key() for c in cells]


def test_rest_jobs_skip_running_shards(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    from experiments import run_map
    from experiments.cells import Cell
    cells = [Cell("name", "mosaic", b, 16) for b in (4, 6, 8, 10, 12, 16)]
    monkeypatch.setitem(run_map.CELLS, "e1", lambda: cells)
    monkeypatch.setattr(run_map, "A1_DIR", tmp_path)
    spec = importlib.util.spec_from_file_location("kag_skip", Path(__file__).resolve().parents[1] / "scripts" / "kaggle.py")
    kag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kag)
    jobs = kag.rest_jobs("e1", per=4, skip=(3, [1]))  # shard 1/3 holds cells 1 and 4
    idx = [int(x) for _, a in jobs for x in a[a.index("--cells") + 1].split(",")]
    assert sorted(idx) == [0, 2, 3, 5]


def _strip_time(r):
    a1 = {k: v for k, v in r["a1"].items() if k != "seconds"}
    return {"key": r["key"], "a0": r["a0"], "a1": a1, "a1_top1": r["a1_top1"]}


def test_string_pieces_join_to_the_whole_cell_row(tmp_path, monkeypatch):
    """A slow cell split into string pieces (Kaggle's 12 h limit) and joined gives exactly the row a whole-cell
    run gives: same per-string accuracies, counts, top-1 answers and A0, for a known font (E1) and the font
    search (E2a)."""
    from experiments import run_map
    from experiments.cells import Cell
    monkeypatch.setattr(run_map.ledger, "git_state", lambda: {"commit": "abc1234", "dirty": False})
    for exp, cell in (("e1", Cell("digits", "mosaic", 8, 16)), ("e2a", Cell("hex", "mosaic", 6, 16, "inter"))):
        monkeypatch.setitem(run_map.CELLS, exp, lambda c=cell: [c])
        monkeypatch.setitem(run_map.N, exp, 5)
        whole, parts = tmp_path / exp / "whole", tmp_path / exp / "parts"
        monkeypatch.setattr(run_map, "A1_DIR", whole)
        run_map.stage_a1(exp, 2, out_dir=whole)
        monkeypatch.setattr(run_map, "A1_DIR", parts)
        run_map.stage_a1(exp, 2, out_dir=parts, cells_idx=[0], tag="p0", pieces=3, piece_ids=[0, 2])
        run_map.stage_a1(exp, 2, out_dir=parts, cells_idx=[0], tag="p1", pieces=3, piece_ids=[1])
        run_map.merge_shards(exp)
        a = json.loads((whole / f"{exp}.jsonl").read_text(encoding="utf-8"))
        b = json.loads((parts / f"{exp}.jsonl").read_text(encoding="utf-8"))
        assert _strip_time(a) == _strip_time(b) and b["pieces"]["n"] == 3


def test_rest_jobs_split_slow_cells_into_pieces(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    from experiments import run_map
    from experiments.cells import Cell
    cells = [Cell("hex", "blur", 12, 16), Cell("hex", "mosaic", 8, 16), Cell("hex", "blur", 2, 16)]
    monkeypatch.setitem(run_map.CELLS, "e1", lambda: cells)
    monkeypatch.setattr(run_map, "A1_DIR", tmp_path)
    (tmp_path / "e1.x.jsonl").write_text(json.dumps({"key": cells[0].key() + "#1/8", "commit": "c"}) + "\n",
                                         encoding="utf-8")
    spec = importlib.util.spec_from_file_location("kag_pc", Path(__file__).resolve().parents[1] / "scripts" / "kaggle.py")
    kag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kag)
    jobs = kag.rest_jobs("e1", per=4, pieces=8)
    arg = lambda a, f: a[a.index(f) + 1]
    assert [arg(a, "--piece-ids") for _, a in jobs[:2]] == ["0,2,3,4", "5,6,7"]  # piece 1 already done
    assert arg(jobs[2][1], "--cells") == "2,1" and "--pieces" not in jobs[2][1]
    assert kag.rest_jobs("e1", skip_cells={0, 1, 2}) == []


def test_slow_covers_large_hex_mosaics():
    """Regression: only blur cells were split, so whole hex mosaic cells (16-24 px) hit Kaggle's 12 h limit."""
    import importlib.util
    from pathlib import Path
    from experiments.cells import Cell
    spec = importlib.util.spec_from_file_location("kag_slow", Path(__file__).resolve().parents[1] / "scripts" / "kaggle.py")
    kag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kag)
    assert all(kag.slow(Cell("hex", "mosaic", b, 16)) for b in (16, 20, 24))
    assert kag.slow(Cell("digits", "blur", 6, 16)) and not kag.slow(Cell("hex", "blur", 4, 16))
    assert not kag.slow(Cell("hex", "mosaic", 12, 16)) and not kag.slow(Cell("digits", "mosaic", 24, 16))
