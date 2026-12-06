# pixelproof
n**Live site and in-browser redactor: https://pixelproof-taupe.vercel.app**

People "redact" card numbers, keys, emails and names in screenshots by
pixelating or blurring them. Both operations are deterministic, so the text can
often be read back. pixelproof measures **when**, with a search attack and a
learned attack on every setting, and ships a redactor that uses a solid fill and
checks its own output.

## Results

368 redaction settings (mosaic and Gaussian blur, 4 text sizes, 4 kinds of
secret), each attacked on up to 200 held-out strings. Every number below is
generated from `results/ledger.jsonl` into [docs/RESULTS.md](docs/RESULTS.md);
the narrative and every caveat are in [docs/FINDINGS.md](docs/FINDINGS.md). The
decision rules were committed to [PLAN.md](PLAN.md) before the runs they judge.

- **No mosaic setting is safe.** 0 of 192 mosaic cells, with blocks up to
  64 px. Every block no larger than the font's x-height leaked (56 of 56).
- **Blur looked safe in five places, and none held.** On the extended grid,
  hex keys at every size and emails at 12 px became safe at sigma 24-32. A copy
  of the learned attack fine-tuned for 2 GPU-hours on each of those five
  settings turned 2 of them leaky and 3 partial (H14 not supported).
- **Real tools' defaults leak.** GIMP 3's Pixelize and Gaussian Blur, ksnip's
  Pixelate and Shutter's Pixelize, read from their source code, are leaky for
  16 px card-like digits; ShareX's blur is partial.
- **The attacks generalise.** With the font unknown, the learned attack kept
  93.8% of its gain over chance; 95.2% of leaky cells stayed leaky after JPEG
  at quality 50.
- **The redactor's verifier caught 700 of 700 planted leaks** in 14 classes
  (metadata, thumbnails, PDF text layers, incremental updates, glyph positions,
  edge ink and more) and passed 500 of 500 fresh redactions.

19 pre-registered hypotheses: 8 supported, 7 not supported, 4 not judged
(their rules need a threshold that never appeared). Verdicts are reported as
the rules computed them; `tests/test_results.py` pins them.

## Redact

```
pip install "pixelproof @ git+https://github.com/aaditripi18/pixelproof"     # Python 3.11+

pixelproof redact shot.png shot-redacted.png --box 120,40,230,24            # x,y,width,height in pixels
pixelproof redact scan.pdf scan-redacted.pdf --find "4[0-9 ]{18}"           # every regex match in the text layer
pixelproof verify shot-redacted.png --box 120,40,240,24 --secret "4196 6364 1285 0896"
```

`redact` grows each box until no ink of the secret touches its edge, pads its
width over background to a multiple of twice its height (so the width says less
about the length), fills it with one solid colour, and writes a fresh PNG with
pixel data only. A PDF is rasterised and rebuilt as image-only pages, so no text
layer, annotation, thumbnail, metadata, hidden layer or earlier revision
survives. Then it runs `verify` on its own output and exits non-zero if
anything fails.

The project site has the same redactor as a page that runs entirely in the
browser: its security policy blocks every network request.

## How it was measured

- **A0, chance:** a fresh random string of the same kind.
- **A1, search:** beam search left to right; each prefix is rendered, redacted
  the same way at every grid offset, and compared with the target.
- **A2, learned:** a CRNN with a CTC head, one per operator, trained on
  synthetic redacted crops across six fonts, all sizes and JPEG qualities.
- **A cell is safe** only if, for both attacks, the 95% upper bound of the gain
  over chance is at most 0.02 and no string is fully right in the top five;
  **leaky** if either gain is above 0.05 with 95% confidence; **partial**
  otherwise.

The attacker knows the operator, its strength, the size and the kind of secret
(Kerckhoffs), and not the grid offset. All data is synthetic: card-like numbers
fail the Luhn check, emails use the reserved `example.*` domains, and names come
from US Census 1990 public-domain lists.

## Reproduce

```
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"    # .venv/bin/python on Linux and macOS
.venv/Scripts/python -m pytest -q
.venv/Scripts/python scripts/report.py             # docs/RESULTS.md and site/data.json, from the ledger
.venv/Scripts/python scripts/build_site.py         # the site, from site/data.json
```

Every ledger line records its commit, whether the tree was clean, its settings
and the hashes of its data and weights. CI fails if a generated file differs
from what the ledger gives. The trained models are attached to the release.

| Path | What |
|---|---|
| `pixelproof/` | operators, renderer, string generators, attacks, redactor, verifier, CLI |
| `experiments/` | E0-E8 runners, the ledger, A2 training |
| `scripts/` | report, site build, Kaggle notebooks |
| `results/ledger.jsonl` | every recorded run |
| `site/` | the static site and the browser redactor (`site/engine/redact.js`, tested equal to the Python redactor) |

## Prior work

The attacks are not new. pixelproof adds a pre-registered map across every
setting for a learned and a search attack, the defaults of real tools placed on
it, a specialist test of every point where it looked safe, and a redactor whose
definition of safe is written down and tested.

- S. Hill, Z. Zhou, L. Saul, H. Shacham. *On the (In)effectiveness of Mosaicing
  and Blurring as Tools for Document Redaction.* Proceedings on Privacy Enhancing
  Technologies 2016(4):403-417. doi:10.1515/popets-2016-0047
- R. McPherson, R. Shokri, V. Shmatikov. *Defeating Image Obfuscation with Deep
  Learning.* arXiv:1609.00408, 2016.
- S. Mellema. *Depix* (2020). https://github.com/spipm/Depixelization_poc
- D. Petro, Bishop Fox. *Unredacter* (2022).
  https://bishopfox.com/blog/unredacter-tool-never-pixelation
- V. Garske, A. Noack. *Recovering information from pixelized credentials.* GI
  Sicherheit 2022, pp. 129-141.
- V. Garske, A. Noack. *Revisiting the privacy of censored credentials.*
  INFORMATIK 2022.
- T. Trippe, M. Genzel, J. Macdonald, M. März. *Let's Enhance: A Deep Learning
  Approach to Extreme Deblurring of Text Images.* Inverse Problems and Imaging
  17(5), 2023. arXiv:2211.10103
- M. Bland, A. Iyer, K. Levchenko. *Story Beyond the Eye: Glyph Positions Break
  PDF Text Redaction.* Proceedings on Privacy Enhancing Technologies 2023.
  arXiv:2206.02285
- F. Bräunlein, Positive Security. *Recovering redacted information from
  pixelated videos* (2022). https://positive.security/blog/video-depixelation
- M. Beltrame et al. *RedactBuster: Entity Type Recognition from Redacted
  Documents.* arXiv:2404.12991, 2024.
- H. Zhai, S. Wang, P. Naghavi, Q. Hao, G. Wang. *Restoring Gaussian Blurred
  Face Images for Deanonymization Attacks.* arXiv:2506.12344, 2025 (faces, with
  a diffusion model: blur reversal outside text).

Prior work was re-checked on 2026-12-06 (arXiv and web searches); they found no
2025-26 paper that maps text redaction settings or tests a redactor this way.

## Licence

MIT. See [LICENSE](LICENSE). Bundled fonts keep their own licences
(`pixelproof/fonts/licences/`, `site/assets/fonts/`).
