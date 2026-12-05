# pixelproof: plan

Written 2026-11-23, before any data is generated or any attack is run. Everything
below the line "Pre-registration" is fixed. Any later change is a dated
**Deviation** or **Amendment** paragraph at the end of this file, committed before
the run it affects, and reported as post hoc.

## The problem

People hide account numbers, names, API keys and addresses in screenshots and
documents by pixelating (mosaicing) or blurring them. Both operations are
deterministic functions of the hidden text, so whoever knows the font and the
operation can search for the text that produces the same pixels, or train a model
to read it. Several attacks have shown this (see "Prior work"). None of them
answers the question a person redacting a screenshot actually has: **with this
block size or blur radius, at this font size, for this kind of string, after this
JPEG compression, is the text recoverable, and how much of it?**

There is a second, separate failure: a solid black box drawn over text in a PDF
often leaves the text layer underneath, the image's embedded thumbnail, its
metadata, or the positions of the surrounding glyphs (Bland et al. 2023).

## What this project adds

The attack itself is not new. pixelproof adds two things:

1. **A pre-registered safety map.** Recovery rates for a learned attack and a
   candidate-search attack, measured on fresh held-out data across every
   redaction setting in a fixed grid (mosaic block size, Gaussian blur radius,
   font, font size, JPEG quality, string type), with the decision rules for what
   counts as "safe" committed before the map is measured. The map gives, for each
   font size and string type, the smallest block size and blur radius that both
   attacks fail on, together with an attack-independent check (E3) of how much
   information each setting destroys.
2. **A redactor whose definition of "safe" is tested.** A local CLI and a browser
   page (fully client-side, no network) that redact with a solid fill, strip
   metadata, flatten layers, remove PDF text layers and thumbnails, pad boxes so
   their width does not give away the length, and then verify their own output:
   structural checks plus both Part 1 attacks run on the result. The definition of
   "safe" is written down here (H9-H11) and tested on a corpus of planted leaks.

Framed for what was modelled and measured: a CRNN text recogniser trained on
synthetic redacted crops, compared against a beam search that renders and redacts
candidate strings; recovery measured as character accuracy and exact-string
top-1/top-5 against a prior-only baseline, with string-level bootstrap intervals,
on 256 main-grid cells plus font, JPEG and specialist sweeps.

## Prior work (verified 2026-11-23 against the publisher or arXiv page)

| Work | What it showed | What it leaves open |
|---|---|---|
| Hill, Zhou, Saul, Shacham. "On the (In)effectiveness of Mosaicing and Blurring as Tools for Document Redaction". PoPETs 2016(4):403-417, doi:10.1515/popets-2016-0047 | Hidden Markov models recover mosaiced and blurred text across typefaces, sizes, grid offsets and noise; recommends solid bars | A pre-deep-learning attack; no map of where recovery stops across string types and JPEG; no tested redactor |
| McPherson, Shokri, Shmatikov. "Defeating Image Obfuscation with Deep Learning". arXiv:1609.00408 (2016) | CNNs classify mosaiced, blurred and P3-protected images (faces, digits, objects) well above chance | Closed-set classification, not free-text recovery |
| Depix (Sipke Mellema, December 2020), github.com/spipm/Depixelization_poc (the old `Depix` URL redirects there) | Recovers text pixelated with a linear box filter by matching blocks against a rendered De Bruijn search image | Needs pixel-aligned text and sRGB averaging; sensitive to noise; no measurement across settings |
| Unredacter (Dan Petro, Bishop Fox, 2022), bishopfox.com/blog/unredacter-tool-never-pixelation | Candidate search: render guesses, pixelate them the same way, keep the closest; assumes font and size are known | A tool and demonstration, not a measured boundary |
| Garske, Noack. "Recovering information from pixelized credentials". GI Sicherheit 2022, pp. 129-141 | CNN + LSTM + CTC trained on a synthetic pipeline; label error rate under 50% up to 8x8 blocks at 22 pt | One architecture, mosaic only, no comparison with search, no safety boundary |
| Garske, Noack. "Revisiting the privacy of censored credentials". INFORMATIK 2022 | Extends the learned approach to blur and JPEG-compressed screenshots | As above: recovery rates, not a pre-registered map or a redactor |
| Trippe, Genzel, Macdonald, März. "Let's Enhance: A Deep Learning Approach to Extreme Deblurring of Text Images". Inverse Problems and Imaging 17(5), 2023; arXiv:2211.10103 | Deep deblurring of heavily blurred text (Helsinki Deblur Challenge 2021 winner) | Natural optical blur, not redaction; no safety question |
| Bland, Iyer, Levchenko. "Story Beyond the Eye: Glyph Positions Break PDF Text Redaction". PoPETs 2023; arXiv:2206.02285 | 11 PDF redaction tools leak: some leave the text, the rest leave glyph positions that identify it | The PDF channel; pixelproof's redactor removes it by rasterising and its verifier checks for it |
| Beltrame et al. "RedactBuster: Entity Type Recognition from Redacted Documents". arXiv:2404.12991 (2024) | Infers the entity type behind a redaction from context | Type, not content; pixelproof's box padding limits the length side channel it relies on |

No code is copied from Depix (no licence stated) or Unredacter (GPL-3.0); A1 is
written from the method descriptions.

A search for 2025-2026 work on learned depixelation found no paper that maps
recovery across settings or tests a redactor; this is re-checked before the
README is finalised and any newer work is added to the table.

## Threat model

The attacker has one redacted crop: a single line of text (one secret string)
redacted over its whole width, as in a screenshot. Following Kerckhoffs, the
attacker knows the redaction method and its parameter, the JPEG quality, the font
size, the string type and the distribution strings are drawn from (for names, the
public name lists). The attacker does **not** know the mosaic grid offset or the
text's sub-block position. The font is known in the main grid and unknown in the
font sweep (E2a). This is the attacker of Unredacter and Hill et al.; it is the
right one for a "when is it safe" map, because a setting safe against this
attacker is safe against weaker ones.

## Data (all synthetic)

No real documents, faces or people. Every image is rendered by `pixelproof.render`
from strings drawn by `pixelproof.strings`:

| Type | Generator | Alphabet |
|---|---|---|
| `digits` | 16-digit card-like numbers in groups of four (`4xxx xxxx xxxx xxxx`), issuer-like first digit, **every one fails the Luhn check** (tested) | 0-9 |
| `hex` | 32 lowercase hex characters (API-key-like) | 0-9a-f |
| `email` | `local@domain` with a local part from the name lists plus digits/dots, domain from the reserved `example.com`, `example.org`, `example.net` (RFC 2606) | a-z0-9 . _ @ |
| `name` | "First Last", first name from the US SSA baby-name national list and surname from the US Census 2010 surname list (both US-government public domain), drawn by frequency; combinations are random, so no string targets a real person | letters, space |

Fonts (open licences, files pinned by SHA-256 in `data/registry.json` before
use): **dev** Liberation Sans, Liberation Serif, Liberation Mono, DejaVu Sans,
Noto Sans, Roboto; **held-out** (never seen in training or tuning) Inter and IBM
Plex Mono. Liberation Sans (metric-compatible with Arial) is the main-grid font.

Rendering: Pillow/FreeType, grayscale anti-aliasing, dark text on light
background and light on dark (half each), random left/right/top padding of 2-8
px, a random sub-pixel-free integer x offset of 0 to block-1 relative to the
mosaic grid.

Redaction operators (`pixelproof.ops`):

- **mosaic(b)**: average each b x b block in sRGB (what common editors do), grid
  anchored at the crop origin, then shifted by the sampled offset.
- **blur(σ)**: Gaussian, kernel radius ceil(3σ), edge-replicated.
- **jpeg(q)**: Pillow JPEG at quality q, 4:2:0 subsampling, applied after the
  redaction (the shared screenshot); `png` means lossless.

**Splits.** Three disjoint string streams from separate seeds: `train` (learned
attack training, generated on the fly), `dev` (all tuning: beam width, model
architecture, training length, metric code), `heldout` (generated once, used once
for judging). Exact-string overlap between heldout and train/dev is checked by
hash and must be zero; the held-out set's SHA-256 is written to the ledger.

## Attacks

- **A0, prior only.** Outputs a fresh draw from the string generator, ignoring
  the image. Its character accuracy is the chance level for each cell (separators
  such as spaces and `@` are part of the format, so chance is not 1/|alphabet|).
- **A1, candidate search.** Beam search left to right over the type's alphabet:
  render the prefix with the known font and size, apply the same operator,
  parameter and JPEG quality, and score the L2 distance on the pixel columns the
  prefix fully determines; all grid offsets are tried and the best kept. Names
  and emails use the public lists as a dictionary prior (as Unredacter does).
  Beam width and scoring window are tuned on `dev` only. Returns top-5 strings.
- **A2, learned.** A CRNN (CNN encoder, bidirectional LSTM, CTC head), one model
  for mosaic and one for blur, trained on `train` crops spanning the dev fonts,
  all four sizes, the whole parameter ranges of the grid and JPEG in {png,
  30-95}. It is not told the parameter. Architecture and training length are
  tuned on `dev`; total training budget at most 20 Kaggle GPU-hours. CTC beam
  search (width 10) gives top-5.
- **Both attacks together.** A cell's verdict is the worse of the A1 and A2 cell
  verdicts (see Metrics). Picking the better attack per string is not allowed,
  because choosing it would need the truth.

## Metrics

- **char accuracy** = max(0, 1 − Levenshtein(pred, truth) / len(truth)) for the
  top-1 prediction, averaged over a cell's strings.
- **exact@1, exact@5**: share of strings whose truth is the top-1 / among the top-5.
- **lift** = attack char accuracy − A0 char accuracy, on the same strings. 95%
  interval by bootstrap over strings (2,000 resamples, seed 0).
- **Cell verdict for one attack**:
  - **leaky** if the lift's lower 95% bound > 0.05, or exact@5 > 0 with its
    Wilson 95% lower bound above A0's exact@5;
  - **safe** if the lift's upper 95% bound ≤ 0.02 and exact@5 = 0;
  - **partial** otherwise.
- **Cell verdict for both attacks**: safe only if safe under A1 and A2; leaky if
  leaky under either; partial otherwise.
- **Safe threshold** b\*(size, type) (and σ\*): the smallest grid value such that
  it and every larger grid value are "safe" under both attacks. If no grid value
  is safe, b\* is reported as "> 24 px" (σ\* "> 12").
- x-height is measured from the rendered font (height of "x" in pixels).

## Pre-registration

### Experiments

- **E0, validation (dev data only).**
  (a) Operator tests: mosaic of a constant image is constant; mosaic(1) and
  blur(0) are identities; the generators' formats and the Luhn failure hold for
  10,000 draws. (b) Attack sanity: on `dev`, at the easiest cell (mosaic 4 px,
  28 px font, png, digits) A1 and A2 each reach char accuracy ≥ 0.95; at a cell
  built to be impossible (mosaic block covering the whole crop height and width
  of four characters) both are within 0.02 of A0. If (b) fails, the attack is
  fixed on dev before E1; E1 does not run on an attack that fails E0.
  (c) Reproduction, descriptive: A2 at Garske and Noack's reported setting (8x8
  blocks, a 22 pt font rendered at 96 dpi = 29 px, mosaic, png) next to their
  "label error rate under 50%".
- **E1, the main map (heldout).** Main font Liberation Sans, png. Mosaic b ∈ {4,
  6, 8, 10, 12, 16, 20, 24} px and blur σ ∈ {1, 1.5, 2, 3, 4, 6, 8, 12} px, × font
  size (em height) ∈ {12, 16, 20, 28} px, × type ∈ {digits, hex, email, name}:
  256 cells, 200 held-out strings each, A0, A1, A2 on every string.
- **E2a, font sweep (heldout).** All 8 fonts (6 dev + 2 held-out), size 16 px,
  digits and hex, both operators at all 8 parameter values, 100 strings per cell.
  A1 does not know the font: it searches with each of the 6 dev fonts and keeps
  the lowest-distance result.
- **E2b, JPEG sweep (heldout).** Liberation Sans, size 16 px, all 4 types, both
  operators at all 8 parameter values, q ∈ {95, 85, 75, 50, 30}, 100 strings per
  cell. The png column is E1's.
- **E3, information destroyed (attack-independent, heldout strings).** For every
  E1 cell, png: for 50 strings and every character position, substitute each
  other character of the alphabet, re-render, redact with the same offset, and
  record whether the redacted image changes at all (any pixel differs). Reports
  the share of substitutions that leave the image identical, and the implied
  per-character upper bound on recoverable bits, log2|alphabet| − E[log2|class|],
  where a class is the set of characters giving the identical image.
- **E4, the redactor (heldout corpus).** A corpus of synthetic documents with
  planted secrets: 14 leak classes, 50 documents each (below), plus 500 documents
  redacted by `pixelproof redact`. `pixelproof verify` runs on all of them, and A1
  and A2 run on the redacted regions of pixelproof's outputs.
  Leak classes: PNG text chunk with the secret; JPEG EXIF thumbnail of the
  unredacted image; JPEG/PNG XMP with the secret; PDF with a filled rectangle
  drawn over live text; PDF with an unapplied redaction annotation; PDF image
  with an invisible OCR text layer; PDF page thumbnail (/Thumb) of the unredacted
  page; PDF incremental update whose earlier revision holds the text; PDF Info
  dictionary with the secret; PDF hidden optional-content layer with the secret;
  PDF with the text removed but glyph positions of the line kept (Bland et al.);
  mosaic 4 px region; blur σ 1 region; solid box that leaves descender or
  anti-aliased ink of the secret outside it.
- **E5, specialist attacker (heldout).** Is the learned attack's map optimistic
  because one model covers every setting? For 4 (size, type) pairs chosen by a
  fixed rule (size 16 and 28 × digits and name), fine-tune A2 on `train` crops of
  exactly that setting at the E1 threshold b\* and at the next smaller grid value
  (2 GPU-hours budget each pair), then score on fresh heldout strings (200 per
  cell, new seed).
- **E6, length side channel (heldout).** For `email` and `name`, predict the
  string length from the redaction box width alone (nearest mean width per
  length, fitted on dev), for boxes drawn tight to the ink (control) and for
  pixelproof's padded boxes.

### Hypotheses and decision rules

- **H1. Mosaic at common block sizes is not safe.** In E1, at least 75% of mosaic
  cells with block size ≤ the font's x-height are leaky under at least one
  attack. Supported if the share ≥ 0.75.
- **H2. Search wins on clean images, learning wins after JPEG.** Paired over the
  E1/E2b cells (operator, parameter, type) at size 16: mean (A1 − A2) char
  accuracy on png has a bootstrap 95% interval (resampling cells) entirely above
  0, and on q ≤ 75 (pooled) entirely below 0. Supported only if both hold.
- **H3. The safe block size scales with the font.** In E1, for each type, b\*/x-height
  across the four font sizes varies by at most a factor of 1.5 (max/min), using
  only (size, type) pairs where b\* is inside the grid. Supported if this holds
  for at least 3 of the 4 types, each with at least 3 sizes inside the grid.
- **H4. Smaller alphabets leak at larger blocks.** In E1, b\*(digits) > b\*(hex)
  for at least 3 of the 4 font sizes ("> 24 px" counts as larger than any grid
  value; ties count against).
- **H5. Blur leaks further than mosaic.** Matching blur to mosaic by equal
  smoothing variance (σ = b/√12, nearest grid σ), the blur cell's best-attack
  char accuracy ≥ the mosaic cell's in at least 75% of the matched E1 pairs.
- **H6. JPEG does not make a leaky setting safe.** In E2b, of the cells leaky on
  png, at least 50% are still leaky at q = 50.
- **H7. The learned attack transfers to unseen fonts.** In E2a, A2's mean lift
  over the two held-out fonts is at least 70% of its mean lift over the six dev
  fonts, over cells where the dev-font lift is ≥ 0.05.
- **H8. Pixelation does not destroy the information; it hides it.** In E3, for
  every mosaic block size on png, at least 90% of single-character substitutions
  change the redacted image (so a safe block size is safe because no attack can
  exploit the remaining difference, not because the difference is gone).
  Supported if this holds at all 8 block sizes, pooled over sizes and types.
- **H9. verify catches every planted leak and passes pixelproof's own output.**
  In E4, `verify` flags 100% of the documents in each of the 14 leak classes and
  0% of the 500 pixelproof outputs.
- **H10. The redactor's output is safe by the map's own definition.** In E4, on
  pixelproof's outputs, the cell verdict (Metrics) for A1 and A2 is "safe" for
  each of the 4 types.
- **H11. Padding closes the length channel.** In E6, length is predicted exactly
  for ≥ 80% of tight boxes (control: the channel exists) and for ≤ 25% of padded
  boxes, for both `email` and `name`.
- **H12. A specialist does not move the boundary much.** In E5, the specialist
  turns the E1 threshold cell from safe to leaky in at most 1 of the 4 pairs.

Each hypothesis is reported as **supported**, **not supported**, or **not
judged** (with the numbers showing why the rule could not apply). Verdicts are
never reworded. A failed hypothesis is followed, if at all, by a new
pre-registered hypothesis on fresh data.

### The redactor's definition of "safe" (fixed now; tested by H9-H11)

An output file is safe if all of these hold, and `pixelproof verify` checks each:

1. Every redacted region is one solid colour, every pixel identical (no ink,
   no gradient, no anti-aliasing inside the box).
2. The box covers the secret's full ink: when the secret's text position is known
   (PDF text layer or user-supplied string with font), no pixel outside the box
   differs between a rendering with and without the secret.
3. The file holds no text the user cannot see: no PDF text operators, no OCR or
   invisible text layer, no annotations, no optional-content groups, no
   incremental-update history (the output is written fresh), no embedded fonts.
   PDF pages are rasterised at the chosen DPI and written as images only.
4. No metadata: no EXIF, XMP, IPTC, ICC profile text, PNG text chunks, or PDF Info
   dictionary; no embedded thumbnails or previews.
5. When the user supplies the secret strings, none of them occurs in the file's
   bytes in UTF-8, UTF-16 (LE and BE), Latin-1, PDF hex or PDF literal-string
   encoding, before or after decompressing every stream.
6. Box width is padded up to the next multiple of a quantum (default: 4 × the
   font's average character advance) so it does not give away the length (H11).
7. A1 and A2 run on each redacted region recover nothing above A0 (H10).

## Reproducibility discipline (as in leakcheck)

- Every run appends one line to `results/ledger.jsonl`: experiment, config,
  results, git commit and whether the tree was dirty, environment, SHA-256 of the
  font files and of the held-out string set. Code is committed before a run.
- `scripts/report.py` generates `docs/RESULTS.md` and `site/data.json` from the
  ledger; the site build generates every number on the page from `data.json`.
  Regenerating must give no diff. `docs/FINDINGS.md` is the narrative; its numbers
  must match RESULTS.
- Tests for every module, script and notebook, and a test for every bug fix.
  Results tests pin the verdicts the ledger gives.
- CI: fresh install on Linux, Windows and macOS × Python 3.10-3.13, plus a security
  job (pip-audit, bandit -ll, npm audit for the site).

## Compute

A1 and E3 run on this machine's CPU (16 cores). A2 trains on Kaggle (account
aadityae5545454, 30 GPU-hours a week); training and inference notebooks are
generated by a script, tested, and pinned to a clean commit. Budget: A2 ≤ 20
GPU-hours, E5 ≤ 8 GPU-hours.

## Timeline

| Week | Deliverable |
|---|---|
| 1 | Font registry, string generators, renderer, operators, ledger, report skeleton, CI; E0a |
| 2 | A1 search attack, tuned on dev; E0b for A1 |
| 3 | A2 learned attack on Kaggle, tuned on dev; E0b/E0c |
| 4 | E1 main map, E3 information check |
| 5 | E2a font sweep, E2b JPEG sweep, E5 specialist |
| 6 | Redactor CLI + verify, E4 corpus, E6 length channel |
| 7 | report.py → RESULTS + site data; FINDINGS; browser redactor page |
| 8 | Site deploy, release 1.0.0, completion checks |

## Deviation 2026-11-23 (before any recorded run; only dev-set probes so far)

1. **Name lists.** The SSA and Census 2010 download sites refuse scripted
   downloads (HTTP 403 and "Request Rejected"; the Census API needs a registered
   key), and they were not bypassed. Names come instead from the US Census 1990
   name-frequency files (US-government work, public domain), as distributed in the
   PyPI package `names` 0.3.0, whose archive is pinned by the SHA-256 PyPI
   publishes (`data/registry.json`). Their figures match the Census 1990
   publication (SMITH 1.006%, JAMES 3.318%). First names: the 500 most frequent
   male and 500 most frequent female names (973 distinct); surnames: the 1,000
   most frequent. `scripts/build_names.py` writes them to `pixelproof/names/`.
2. **Disjoint splits by construction.** Frequent names occur in any large draw,
   so the splits are made disjoint by hashing: a string belongs to the split its
   SHA-256 bucket (0-9) names (held-out 0-1, dev 2-3, train 4-9), and each stream
   rejects strings of other buckets. A0 and the attacks' priors use the full
   generator.
3. **Rendering details fixed.** All four paddings (including the bottom one) are
   drawn from 2-8 px. Crops are grayscale with two palettes known to the attacker
   (light: text 32 on 250; dark: text 230 on 30), so JPEG has no chroma
   subsampling. Pillow's BASIC layout engine is used on every platform.
4. **A1 implementation details** (none changes what A1 knows): the search
   advances in lockstep along x and compares hypotheses on the widest window all
   of them determine; hypotheses tied at the cut-off are kept up to 16 × the beam
   (a blank window ties them all exactly); left paddings that cannot fit any
   string of the type are not tried; if no complete string survives, A1 answers
   with draws from the prior and the count is recorded.

## Deviation 2026-11-23 (2): the redactor's padding and E4's sources (before any E4 or E6 run)

1. **Padding quantum.** An image carries no font, so the width quantum is 2 ×
   the box height (for Liberation Sans about 4.6 average character advances;
   rule 6 said 4). Padding extends only over background (to the right first, then
   left): padding over a following word would destroy it, and when text follows
   the secret on the same line its position shows the width anyway. The
   redactor reports per box whether the full padding was possible. E6 places
   secrets at the end of their line, as in a form field.
2. **Box growth.** Before padding, each box grows one pixel at a time on every
   side whose one-pixel ring is not background, up to half the box height, so the
   secret's descenders and anti-aliased edges are covered (rule 2). The verifier
   checks the same ring.
3. **E4's 500 pixelproof outputs** are made by redacting 500 source documents
   that each carry one leak channel with the secret visible (50 each of: PNG text
   chunk, JPEG with EXIF thumbnail, PNG XMP, PDF live text, PDF text with an
   annotation, PDF image with an OCR text layer, PDF page thumbnail, PDF with an
   incremental update, PDF Info dictionary, PDF hidden optional-content layer), so
   the outputs show that every channel is removed, not only that a clean input
   stays clean. Image boxes are the secret's text box with up to 2 px of random
   tightening per side (a user's imprecise selection); PDF boxes come from
   `--find` on the secret. Rule 2 is checked against ground truth: the pixels that
   differ between the source rendered with and without the secret must all lie
   inside the output's boxes.
4. **H10's attack input** is the crop of each output box with a 4 px margin; A1
   is run as a mosaic search with one block per box height, and A2 with the mosaic
   model, against A0 on the same strings, per type.

## Amendment 2026-11-23: H11b (before any E6 run on held-out documents)

A dev-set check of E6's mechanics (dev strings only, not recorded) showed that in a
proportional font a tight box gives the exact length only about 40% of the time
(characters differ in width), so H11's control condition (≥ 80% exact) is unlikely
to hold; H11 stays as written and will be judged by its rule. Padding roughly
doubled the length error on dev. This is added, chosen after that dev check and
reported as such:

- **H11b. Padding at least doubles the length error.** In E6, for both `email`
  and `name`, pooled over the four font sizes: the tight-box attack is within one
  character of the length for ≥ 80% of documents (control), and the mean
  absolute length error on pixelproof's boxes is at least twice that on tight
  boxes. Supported only if both hold for both types.

## Deviation 2026-11-24: E0b's "impossible" cell, and the order of E0 and E1 (before E1's final stage)

1. **E0b failed one check, as recorded** (ledger `e0_validation`, commit `3c7b01a`):
   at the cell built to be impossible (16 px digits, one 36 px block per four
   characters), A1 reached character accuracy 0.328 against A0's 0.252, more
   than 0.02 above it; A2 was within 0.02, and both easy-cell checks passed.
   This is not a broken attack: the cell is not impossible. Each 36 px block
   still records the total ink of about four digits, and E3 (recorded before
   this) measured that 97.1% of single-character substitutions still change a
   24 px mosaic. The failure is reported as a finding, unchanged.
2. **E0d, a control that is uninformative by construction** (added now, before
   it runs, and reported as post hoc): A1 and A2 on solid crops, every pixel the
   background value, of the same sizes as 100 dev samples of that cell. The
   pixels carry nothing about the string, so an attack that is not leaking the
   truth from somewhere else must be within 0.02 of A0's character accuracy.
   E1's final stage runs only if E0d passes.
3. **Order.** E1's stage a1 (A0 and A1 on held-out strings) was started at
   `2f3d8b5`, before E0 ran at `3c7b01a`. The package and the cell code are
   identical at both commits (`git diff 2f3d8b5 3c7b01a -- pixelproof/
   experiments/cells.py experiments/grid.py` is empty), so the A1 rows are those
   E0 checked.

## Amendment 2026-11-24 (2): E4b and H9b, the lossy-source margin (before E4b runs)

E4 (recorded at `bf042cb`) found 9 of the 50 outputs redacted from JPEG sources
leaving 1-10 pixels of the secret's ink outside the box: anti-aliased edge pixels
within the growth tolerance (24 grey levels) of the background, all exactly 1 px
outside. Rule 2 allows none. Fix (`pixelproof/redact.py`, and the browser engine):
when growth had to tolerate compression noise (tol > 0), the grown box gets
2 px more on every side. E4's results stay as recorded.

- **E4b.** E4's second part (10 channels × 50 source documents, redacted and
  verified, rule 2 checked against ground truth, both attacks on the boxes) on a
  fresh held-out sub-stream (offset 5), with the fix.
- **H9b. The fixed redactor passes on fresh documents.** In E4b, `verify` passes
  all 500 outputs and no output leaves any pixel of the secret's ink outside its
  boxes (0 of 500). Supported only if both hold.
- **Shuffled-secret control (descriptive, post hoc).** E4 gave H10 "partial" for
  digits and emails: lifts of +0.01 to +0.02 over A0 on boxes whose pixels are one
  solid colour. E4b also scores each attack's guesses against the same type's
  secrets in a shuffled order. A box that carries nothing gives the same accuracy
  against true and shuffled secrets; a lift over A0 that also appears against
  shuffled secrets comes from the guess (a fixed answer can score differently from
  A0's random draw under edit-distance accuracy), not from the image. H10's verdict
  is not changed by this.

## Deviation 2026-11-28: continued A2 training (before any E1, E2a or E2b final stage)

A2's training length is tuned on `dev` (Attacks); the total stays within the
20 GPU-hour budget. Two continuations, from the saved weights with a fresh
warmup and cosine schedule at learning rate 5e-4, on `train` crops as before:

- **Blur (already run, recorded now).** `a2-blur.pt` (240 min, dev greedy
  character accuracy 0.8151) continued for 200 min to `a2-blur-continued.pt`
  (dev 0.8528). Only `tune_a2` (on `dev`) has used it so far.
- **Mosaic (before it runs).** `a2-mosaic.pt` (240 min, dev 0.6154, still rising
  by about 0.004 an hour when its schedule ended) continued for 450 min. A2 then
  totals about 18.8 GPU-hours of training. E0, E0d, E4 and E4b used
  `a2-mosaic.pt` (the ledger records its hash); their results stay as recorded.

Selection rule, fixed now: for each operator the final stages of E1, E2a and E2b
use the checkpoint with the higher best dev greedy character accuracy, as logged
by its training run; the beam-search weight alpha stays at the value `tune_a2`
chose on `dev` (0) unless `tune_a2` is rerun on `dev` for the new checkpoint, in
which case its choice is used. No held-out string is scored by A2 before this
choice is made, and the final stages run once.

## Amendment 2026-11-29: E7 and H13, the default settings of real tools (before any E1, E2a or E2b verdict)

Prior work shows that pixelation and blur can be reversed; open bug reports on
tools say their defaults are unsafe (GNOME Obfuscate issue 45, "Default
obfuscation settings are not secure"; Greenshot FEATURE-1264). Nobody has placed
the defaults of real tools on a measured safety map. E7 does, with no new data
and no GPU: it reads each tool's default from its source code at a pinned commit
and looks the setting up in the E1 map (E2b for JPEG is not used: the tools
export PNG).

- **E7 tools and defaults** (`experiments/e7_tools.py` holds each value with its
  file, line and commit, read 2026-11-29):
  - GIMP 3 / GEGL Pixelize: block mean on a regular grid, 16 px. Mapped: mosaic 16.
  - GIMP 3 / GEGL Gaussian Blur: sigma 1.5. Mapped: blur 1.5.
  - ksnip / kImageAnnotator Pixelate: area-average downscale to width x 0.5 /
    factor, factor 10, so blocks of about 20 px. Mapped: mosaic 20.
  - Shutter Pixelize: GdkPixbuf "tiles" downscale x 0.1 (block mean), 10 px.
    Mapped: mosaic 10.
  - ShareX (new editor) Blur: Skia Gaussian, sigma 30. Mapped: blur above the
    grid (rule below).
  - Not on the map, reported with the reason: ShareX Pixelate (bilinear
    downscale without mipmaps by 20 samples a few pixels per block, not their
    mean); Greenshot Pixelize (block edges jittered at random by up to a third
    of the 5 px size); Greenshot Blur (box blur run twice, radius 6, plus noise);
    ksnip Blur (exponential blur, not Gaussian); Flameshot Pixelate (fills the
    box from the selection's fringe only, so nothing inside is used: safe by
    construction, reported as such and not tested).
- **Lookup rule.** A mapped default takes the E1 verdict of its operator at the
  largest grid value not above it (a weaker setting, so never optimistic); a
  default above the grid takes the largest grid value's verdict. Verdicts are
  given for every type and text size; the summary row is digits at 16 px.
- **H13. A widely used tool's default leaks.** At least one mapped default is
  "leaky" for digits at 16 px in E1. Supported if so; not supported if every
  mapped default is "partial" or "safe" there.

## Amendment 2026-11-29 (2): E1b, the grid extended until safety appears (after E1, before any E1b cell)

E1 (recorded at `761beb9`) found every mosaic cell leaky or partial up to 24 px
blocks and every blur cell leaky or partial up to sigma 12 except hex at sigma 12
(12 and 16 px). So the threshold b* lies beyond the grid in almost every row, and
H3 could not be judged. A descriptive check on the recorded rows (each cell's A1
answers scored against the same type's secrets in a shuffled order) gives chance
accuracy (equal to A0's) in every cell checked, so the lift comes from the image,
not from the shape of the guesses. E1's verdicts stand as recorded.

- **E1b.** E1's design (Liberation Sans, png, both attacks, the same models,
  alpha and beam widths) at mosaic blocks {32, 40, 48, 64} and blur sigma
  {16, 24, 32}, every type and size: 112 cells, on the first 100 of E1's held-out
  strings with the same layouts (seed and index as in E1). Cell verdicts by the
  same rule.
- **Extended thresholds.** b* and sigma* are then read on the union of the E1 and
  E1b grids: the smallest value with it and every larger value safe; "> 64"
  (">32") if none.
- **H3b.** H3's rule, unchanged, on the extended grid: a type is judgeable when
  its b* lies inside the extended grid at three or more of the four sizes; for
  each judgeable type, b*/x-height across those sizes stays within a factor 1.5;
  supported if at least three types are within the factor, not judged if fewer
  than three types are judgeable.
- **H4b.** H4's rule on the extended grid.
- **E7** looks defaults up on the union of the E1 and E1b grids (the same
  rule: the largest grid value not above the default). E7 runs after E1b.
- **A2 out of range, measured.** A2 was trained on blocks up to 24 and sigma up
  to 12, so in E1b it is outside its training range and a "safe" there rests
  mostly on A1. E1b reports each attack's verdict separately, and E5's
  specialists (fine-tuned at the thresholds, when GPU time is next available)
  test exactly the extended b* and sigma*.

## Amendment 2026-12-01: E5 on the extended grid, and H12b (before any specialist is trained and before E1b's final stage)

What had been seen when this was written: E1 and E2b in full; E1b's search stage
(A1 only) for all 64 mosaic cells, none of them safe, and for 15 of its 48 blur
cells, as verdict counts per sigma (sigma 16: 9 leaky, 3 partial; sigma 24:
2 leaky, 1 safe), plus the accuracies of a few of those cells in the run log. A
cell is safe only if both attacks say so, so no mosaic row has a b* on the E1
grid or the extended one. E5 as first written fine-tunes at E1's b*, which none
of its four pairs has. H12 stays as written, so it is "not judged", and no
mosaic specialist is trained. The extended sigma* values are not known yet.

- **E5 targets.** The same four (size, type) pairs (16 and 28 px, digits and
  name) for both operators. A pair is a target for an operator when its threshold
  lies inside the extended grid. One specialist per target: A2's final checkpoint
  for that operator, fine-tuned on `train` crops of exactly that setting
  (Liberation Sans, png) at the threshold and at the next smaller grid value. E5
  keeps its 8 GPU-hour total, split equally over the targets, at most 2 hours
  each. No target means no training.
- **E5 scoring.** 200 fresh held-out strings per target (sub-stream offset 12, seed
  120000), at the threshold and the next smaller value. A0, the general A2 and
  the specialist are scored on the same strings with alpha 0. Verdicts use the
  cell rule.
- **H12b. A specialist does not move the extended boundary much.** The specialist
  turns the threshold cell leaky in at most a quarter of the targets (H12's "1 of
  4"). Not judged with fewer than four targets; the numbers are reported anyway.

## Deviation 2026-12-01: CI runs one job per push, the full matrix by hand; Python 3.11 is the minimum

"Reproducibility discipline" promised the full matrix (three OSes, Python
3.10-3.13) and a security job in CI, and until now both ran on every push. The
repository is private, its jobs use a limited monthly allowance, and November's
ran out. No experiment, rule or verdict is affected.

- **Python 3.10 is dropped.** There pip can only install Pillow 12.3.0, with 42
  known advisories (pip-audit, 2026-12-01), all fixed in 13.0.0, which needs
  Python 3.11. The redactor opens untrusted images, so the minimum is now Python
  3.11 with Pillow 13.0. The old scan ran only on 3.12 and could not see this.
  The ledger's environments already use Pillow 13.0.0.

- **Each push to main, and each pull request:** one Linux job on Python 3.11, the
  oldest supported version: the test suite, the check that the generated files
  match the ledger, pip-audit and bandit. Changes only to PLAN.md, CHANGELOG.md
  or LICENSE skip it, and a newer run replaces an older one.
- **Before each push, on the development machine (Windows):** the full test suite
  on Python 3.11 and 3.12, and the generated-files check.
- **Before a release:** the full matrix (three OSes, Python 3.11-3.13: 9 jobs,
  `full.yml`, started by hand) must pass. Until then macOS and Python 3.13 are
  not tested.
- **What the old CI showed.** Every run after the last green one (`a06078a`,
  2026-11-23) failed, and this went unnoticed until 2026-12-01. Five of them
  failed on every Python version, with a stale RESULTS.md in the log read for
  each (Linux, 3.12). The others that started failed only on Python 3.10 and
  3.11; the Linux logs of the last (`c223dbc`) show an f-string in
  `scripts/build_site.py` that those versions reject (fixed in `18c4673`). The
  run at `2592bd0` never started (usage limit). Two earlier failures (`8aad333`,
  `42e95fc`) came before `a06078a` was green.

## Amendment 2026-12-05: E8 and H14, a specialist at every safe blur threshold (after E1b's final stage, before any E8 training)

What had been seen when this was written: E1, E1b, E2b and E7 in full, with
their verdicts, and E5's plan and ledger line (no targets). E2a's final stage was
running; none of its verdicts had been seen. On the extended blur grid (sigma up
to 32) five (size, type) rows have a threshold: hex at 12 px (sigma 32), 16 px
(24), 20 px (24) and 28 px (32), and email at 12 px (32). Digits stay partial and
names leaky up to sigma 32 at every size, so none of E5's four pairs is a target.
No mosaic row has one. The general A2 was trained on sigma up to 13 only, so
these "safe" verdicts rest on an attacker that never saw that much blur. E8 asks
whether they survive one that has.

- **E8 targets.** Every (size, type) row of the extended blur grid with a
  threshold, all of them, chosen by rule rather than by result: the five above.
  One specialist per target, exactly as E5: A2's final blur checkpoint fine-tuned
  on `train` crops of that one setting (Liberation Sans, png) at the threshold and
  at the next smaller grid value, its checkpoint chosen on `dev` crops of the same
  setting. 2 GPU-hours of training per target (10 in all), the E5 cap. The
  notebooks may run on another person's Kaggle account; the code version, the
  starting checkpoint's hash and the setting are fixed in the notebook and
  checked again when the weights come back.
- **E8 scoring.** 200 fresh held-out strings per target (sub-stream offset 13,
  seed 130000: new strings, not E5's), at the threshold and the next smaller
  value. A0, the general A2 and the specialist are scored on the same strings
  with alpha 0. Verdicts use the cell rule.
- **H14. The extended blur thresholds survive a specialist.** The specialist
  leaves the threshold cell safe in at least 4 of the 5 targets and turns none of
  them leaky. A target the specialist turns partial or leaky is reported with both
  scored values; nothing is dropped.
