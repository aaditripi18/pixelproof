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
