# pixelproof

People "redact" card numbers, names, keys and addresses in screenshots by
pixelating or blurring them. Both operations are deterministic, so the text can
often be read back. pixelproof measures **when** that works:

- **The attack (machine learning first).** A CRNN text recogniser trained on
  synthetic redacted crops, and a candidate search that renders every string,
  redacts it the same way and keeps the closest match. Both are measured across
  mosaic block size, blur radius, font, font size, JPEG quality and string type
  (card-like digits, hex keys, emails, names), giving a map of where recovery
  stops.
- **The redactor.** A local CLI and a browser page that runs entirely in the
  browser. It redacts with a solid fill, strips metadata, flattens layers,
  removes PDF text layers and thumbnails, pads boxes so their width does not give
  away the length, and then checks its own output, including running both
  attacks on it.

Every experiment, hypothesis and decision rule is pre-registered in
[PLAN.md](PLAN.md) before the run it governs. Every number is generated from
`results/ledger.jsonl` into [docs/RESULTS.md](docs/RESULTS.md).

All data is synthetic: strings rendered from open-licence fonts. Card-like
numbers fail the Luhn check, emails use the reserved `example.*` domains, and
names are random combinations from US-government public-domain name lists.

## Prior work

The attack is not new. pixelproof's contribution is a pre-registered safety map
across every redaction setting for a learned attack and a search attack, plus a
redactor whose definition of "safe" is tested.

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
- M. Beltrame et al. *RedactBuster: Entity Type Recognition from Redacted
  Documents.* arXiv:2404.12991, 2024.

## Develop

```
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"    # .venv/bin/python on Linux and macOS
.venv/Scripts/python -m pytest -q
.venv/Scripts/python scripts/report.py             # regenerates docs/RESULTS.md and site/data.json
```

## Licence

MIT. See [LICENSE](LICENSE).
