# Findings

pixelproof v1.0.0. Every number here is in `results/ledger.jsonl` and in the generated
[RESULTS.md](RESULTS.md); `tests/test_results.py` pins the verdicts and headline numbers, so a change to
a rule, the report or the ledger that moves any of them fails CI. The decision rules were committed to
[PLAN.md](../PLAN.md) before the runs they judge; later additions are dated amendments that say what had
been seen. Verdicts are reported as the rules computed them.

## What was found

1. **No mosaic setting is safe.** Of 192 mosaic cells (blocks of 4 to 64 px, text of 12 to 28 px, four
   kinds of secret), none was safe against the better of a beam search and a CRNN. Every cell with a block
   no larger than the font's x-height leaked (56 of 56, H1). At 64 px blocks, emails and names were still
   leaky at every text size, and card-like digits and hex keys partial (above chance, not fully read),
   except 28 px digits, still leaky.
2. **Blur is worse than mosaic of the same strength,** in 121 of 128 matched pairs (94.5%, H5), and only 9
   of 176 blur cells were safe, all of them hex keys or 12 px emails at sigma 12 or more. On the extended
   grid, five size-and-type rows became safe and stayed safe: hex at 12, 16, 20 and 28 px (sigma 32, 24,
   24, 32) and email at 12 px (sigma 32).
3. **None of those five survives an attacker who trains for it (H14 not supported).** For each threshold,
   the general blur CRNN was fine-tuned for 2 GPU-hours on that one setting and scored on 200 fresh
   held-out strings. The specialist left the threshold safe in 0 of 5 and made 2 leaky (12 px email: 0.430
   to 0.565 character accuracy against chance 0.422; 16 px hex: 0.115 to 0.186 against 0.112). The other
   three became partial.
4. **Real tools' defaults leak.** Read from source at pinned commits: GIMP 3 Pixelize (16 px) and Gaussian
   Blur (sigma 1.5), ksnip Pixelate (about 20 px) and Shutter Pixelize (10 px) are leaky for 16 px
   card-like digits; ShareX's blur (sigma 30) is partial (H13 supported). Five other defaults are not a
   mosaic or a Gaussian blur and are reported with the reason; Flameshot's pixelate reads no pixel inside
   the box.
5. **Pixelation hides information more than it destroys it.** At every block size from 4 to 24 px, at
   least 97.1% of single-character substitutions change the mosaicked image (H8), so a perfect attacker
   could tell almost every pair of strings apart.
6. **The attacks generalise.** With the font unknown and two fonts never seen in training, the learned
   attack kept 93.8% of its gain over chance (H7). JPEG did not rescue leaky cells: 95.2% of the cells
   leaky as PNG were still leaky at quality 50 (H6). The pre-registered guess that search wins on clean
   images and learning wins after JPEG was wrong: search was ahead on both (H2 not supported).
7. **A redactor can check itself.** `pixelproof verify` caught all 700 planted leaks across 14 classes
   (EXIF thumbnails, XMP, PDF live text under a rectangle, unapplied annotations, OCR layers, page
   thumbnails, incremental updates, hidden layers, glyph positions, light mosaic and blur, edge ink) and
   passed all 500 of the redactor's own outputs (H9). After the fix in caveat 4, 500 of 500 fresh outputs
   passed with no ink of the secret outside a box (H9b).
8. **Padding halves the length channel rather than closing it.** From tight boxes, the exact length of
   an email or a name was read 37.0% and 44.2% of the time; from pixelproof's padded boxes, 18.6% and 22.7%.
   H11 is not supported because its control assumed tight boxes give the exact length at least 80% of the
   time, and in a proportional font they do not. H11b (written after a dev check showed this, and labelled
   so) is not supported by a small margin: the control held (85.8% and 92.5% within one character), and the
   mean length error rose from 0.79 to 1.59 characters for emails (2.01 times) but from 0.63 to 1.23 for
   names (1.95 times, short of the 2 the rule needs).
9. **Solid boxes are judged by the same rule as everything else (H10 not supported).** On the redactor's
   boxes (E4), both attacks were safe for hex keys and names; for digits and emails the rule gave partial,
   because a gain over chance of at most 0.018 had an upper 95% bound above 0.02. A shuffled-secret control
   (E4b, post hoc and labelled so in PLAN.md) scores the same guesses against other secrets of the same
   kind. For every kind and both attacks, the 95% interval of the difference between true and shuffled
   accuracy includes zero (closest: the search on digits, -0.00001 to +0.029), so the boxes show no sign of
   carrying the secret; the gains come from the guesses themselves. H10's verdict is unchanged by this.

Not judged, because the data their rules need never appeared: H3 and H3b (no kind of secret has a mosaic
threshold at three sizes), H12 and H12b (E5's specialist pairs have no safe block size to move).

## Every caveat, measured

Each weakness found, what it could change, and what was done. Commits are in the git history and the
ledger.

1. **Synthetic data and an informed attacker.** Strings are generated (Luhn-failing card-like numbers, hex
   keys, emails on `example.*` domains, names from US Census 1990 public-domain lists) and rendered in
   known fonts on plain backgrounds; the attacker knows the operator, its strength, the size and the kind
   (Kerckhoffs). Measured where it matters: unknown fonts (E2a, H7) and JPEG (E2b, H6) above.
2. **Safe means safe against these two attacks.** A map can show leaks, not prove their absence. E8 tested
   every safe blur threshold with a stronger attacker, and none held: that result is why the redactor
   offers no strength setting.
3. **The learned attack was outside its training range on the extended grid.** It was trained on blocks
   up to 24 and sigma up to 12. E1b reports each attack's verdict separately for every cell, and E8's
   specialists were trained on exactly the threshold settings.
4. **The first redactor left edge pixels outside its box.** E4 (`bf042cb`) found 9 of 50 outputs from JPEG
   sources leaving 1-10 anti-aliased pixels exactly 1 px outside the box, inside the 24-grey-level growth
   tolerance. The fix adds 2 px on every side when growth tolerated noise, in the CLI and the browser
   engine; E4b on fresh documents: 500 of 500 passed, 0 left ink. E4's results stay as recorded.
5. **A validation check failed.** E0b's "impossible" cell (16 px digits, one 36 px block per four
   characters) was meant to keep both attacks within 0.02 of chance; the search reached 0.328 against
   0.252 (`3c7b01a`). The cell is not impossible: each block records the total ink of about four digits.
   A control on blank crops (E0d), added before it ran and labelled post hoc, passed before E1's final
   stage ran.
6. **Order of runs.** E1's search stage started at `2f3d8b5`, before E0 was recorded at `3c7b01a`. The
   package and cell code are identical at both (`git diff 2f3d8b5 3c7b01a -- pixelproof/
   experiments/cells.py experiments/grid.py` is empty).
7. **Longer training for the learned attack.** Both CRNNs were continued from saved weights (blur 200 min,
   mosaic 450 min) under a dated deviation written before any final stage used them, within the 20
   GPU-hour budget, with the checkpoint chosen on dev data by a rule fixed in advance. E0, E0d, E4 and E4b
   used the original mosaic model, whose hash the ledger records.
8. **E8 was written after the thresholds were known.** The amendment lists everything that had been seen,
   takes every row with a threshold (no selection), and scores on a new held-out sub-stream (offset 13,
   seed 130000) that no earlier run used.
9. **E8 trained on another person's Kaggle account.** Each notebook pins the code commit (`d76cc84`) and
   the starting weights; each returned training record was checked for commit, setting and starting
   model, and each specialist's hash is in the ledger. The 28 px target ran 9,954 steps in its 120 minutes
   (the others 23,000-31,000) because its images are larger; the registered budget was time.
10. **A spawned-worker bug in specialist training.** A specialist's one setting reached the data workers
    through a patched module global, which spawned workers (Windows, macOS) never see. It was found and
    fixed (`116034c`) before any specialist trained; forked workers (Linux, Kaggle, where E8 ran) were
    never affected.
11. **Ledger lines that needed a second look.** E6's first run crashed before recording (integer keys the
    ledger's sorted JSON could not order; fixed in `a06078a`) and was rerun whole. E2a's final line was
    first recorded while experiment code had uncommitted edits (dirty, at `192c352`); it was rerun at the
    clean `d76cc84`, all 256 verdicts and every score identical (`aa00b7a`), and the clean line is the one
    reported. One 4-string dev survey of the search beam (`dev_survey_beam32`, `64ffe8b`) is recorded
    dirty; no verdict reads it, and `tests/test_results.py` pins it as the only dirty line.
12. **CI was red for eight days.** Every run after 23 November failed (a stale RESULTS.md, then an
    f-string Python 3.10 and 3.11 reject), unnoticed until 1 December. Fixed; Python 3.10 dropped because
    it can only install Pillow 12.3.0 (42 advisories); the full suite and the generated-files check now run
    locally on Python 3.11 and 3.12 before each push, and the three-OS matrix runs before a release.

## Data provenance

- **Strings.** Generated by `pixelproof/strings.py`: train, dev and held-out splits are disjoint by a
  SHA-256 bucket of each string. Card-like numbers fail the Luhn check by construction; emails use the
  reserved `example.com`, `example.net` and `example.org`; names come from the US Census 1990
  name-frequency files (public domain) as distributed in PyPI `names` 0.3.0, archive pinned by SHA-256 in
  `data/registry.json`.
- **Fonts.** Liberation (SIL OFL 1.1), DejaVu (Bitstream Vera licence), Noto Sans, Roboto, Inter and IBM
  Plex Mono (SIL OFL 1.1); licences in `pixelproof/fonts/licences/`. The site serves Inter,
  Newsreader and JetBrains Mono (SIL OFL 1.1) from `site/assets/fonts/`.
- **Tools' defaults (E7).** Read from each project's public source at the commit, file and line in
  `experiments/e7_tools.py`.
- **Models.** Two general CRNNs and five E8 specialists, trained only on synthetic crops; hashes in the
  ledger, files attached to the release.

No real person's data, no real credential and no real document is used anywhere.
