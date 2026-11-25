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
