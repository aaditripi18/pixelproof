# Changelog

## 1.0.0 (2026-12-06)

Results: every experiment in PLAN.md has run. 19 hypotheses: 8 supported, 7 not
supported, 4 not judged. See docs/FINDINGS.md.

- E1 (256 cells) and E1b (112 heavier cells): no mosaic cell is safe up to
  64 px blocks; blur has five thresholds on the extended grid.
- E2a (unknown fonts), E2b (JPEG), E3 (information kept), E4 and E4b (the
  redactor and its verifier), E6 (length), E7 (real tools' defaults).
- E8 (amendment 2026-12-05): a specialist fine-tuned at each of the five blur
  thresholds; 0 of 5 stay safe, 2 become leaky (H14 not supported). Trained on
  a friend's Kaggle account from pinned code; hashes in the ledger.
- docs/FINDINGS.md: what was found, every caveat with what was done about it,
  and data provenance.
- tests/test_results.py pins every verdict and headline number to the ledger.
- Site rebuilt in the leakcheck and Pedigree design: safety map, specialist
  chart, tools' defaults, hypotheses with filters, caveats, reproduce. Fonts
  (Inter, Newsreader, JetBrains Mono, SIL OFL) served from the site, so it still
  loads nothing from elsewhere. Hero images made by pixelproof's own operators
  and redactor. The browser redactor accepts dropped files.
- Prior work re-checked 2026-12-06; added Bräunlein (2022) and Zhai et al. (2025).

- Security: needs Python 3.11 or newer and Pillow 13 or newer. Python 3.10 can
  only get Pillow 12.3.0, which has 42 known advisories (pip-audit, 2026-12-01).
- CI: one Linux job on Python 3.11 per push (tests, generated files, pip-audit,
  bandit); the full matrix (3 OSes x Python 3.11-3.13) is started by hand before
  a release.
- Fixed: `scripts/build_site.py` did not parse on Python 3.11 and older.
- Fixed: an E5 specialist's one setting reached the training workers through a
  patched module global, which spawned workers (Windows, macOS) never see; it now
  travels with the dataset. Forked workers (Linux, Kaggle) behaved the same before.
- E5 hand-off: `scripts/kaggle.py handoff FRIEND` writes one private GPU notebook
  per E5 target for a friend's own Kaggle account, and `pull --owner` fetches it.
  The weights dataset now also holds the continued A2 checkpoints E5 starts from.

## 0.1.0 (2026-11-23)

- PLAN.md: problem, prior work, threat model, experiments E0-E6 and hypotheses
  H1-H12 with decision rules, pre-registered before any data is generated.
- Card-like (Luhn-failing) and hex string generators with disjoint train, dev
  and held-out streams.
- Redaction operators: mosaic with grid offset, Gaussian blur, JPEG.
- Ledger, generated RESULTS.md and site data, CI (3 OSes x Python 3.10-3.13,
  plus pip-audit and bandit).
