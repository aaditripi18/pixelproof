# Changelog

## Unreleased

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
