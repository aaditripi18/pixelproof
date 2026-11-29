"""E7: the default redaction settings of real tools, looked up in the E1 safety map (PLAN.md, amendment 2026-11-29).

    python -m experiments.e7_tools        (after the final stages of E1 and E1b; no new data, no GPU)

Each default was read from the tool's source code at the pinned commit below (2026-11-29). A mapped default takes
the verdict, on the E1 and E1b grids together (amendment 2026-11-29 (2)), of its operator at the largest grid value not above it (a weaker setting, so never optimistic); a
default above the grid takes the largest grid value's verdict. Tools whose default is not a block mean on a regular
grid or a Gaussian blur are listed with the reason and not looked up.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

from experiments import ledger
from experiments.grid import SIZES, TYPES
from experiments.grid_ext import EXT

SUMMARY = ("digits", 16)  # H13's row


@dataclass(frozen=True)
class Default:
    tool: str
    feature: str
    op: str | None          # "mosaic" / "blur" when it is on the map, else None
    value: float | None     # block size (px) or Gaussian sigma (px)
    how: str                # what the code does, in a line
    source: str             # repository @ commit, file:lines
    reason: str = ""        # why it is not on the map

    def mapped(self) -> bool:
        return self.op is not None


GEGL = "github.com/GNOME/gegl @ 8de190fde79d57842aa325f50ca0895f309cdd49"
KIA = "github.com/ksnip/kImageAnnotator @ ba5692e5c921026b7cf4052657744c6ab08a528d"
SHUTTER = "github.com/shutter-project/shutter @ cb78390f546e7ad93690ab64a8afb72a66e6128c"
SHAREX = "github.com/ShareX/ShareX @ 49ae7b19b2967cd02c7b29f9bd27e81a2e881e1f"
GREENSHOT = "github.com/greenshot/greenshot @ 2c1d38a3258ca71b063024ab2e6f5f4cbd43fa18"
FLAMESHOT = "github.com/flameshot-org/flameshot @ dcc3bd3175495e04832c4aac0868f1dd15aba2ca"

TOOLS = (
    Default("GIMP 3 (GEGL)", "Pixelize", "mosaic", 16, "block mean on a regular grid, 16 x 16 px",
            f"{GEGL}, operations/common/pixelize.c:35,43"),
    Default("GIMP 3 (GEGL)", "Gaussian Blur", "blur", 1.5, "Gaussian, std-dev 1.5 px",
            f"{GEGL}, operations/common/gaussian-blur.c:36,44"),
    Default("ksnip (kImageAnnotator)", "Pixelate", "mosaic", 20,
            "area-average downscale to width x 0.5 / factor, factor 10: blocks of about 20 px",
            f"{KIA}, src/backend/Config.cpp:669-671; src/annotations/items/AnnotationPixelate.cpp:45-49"),
    Default("Shutter", "Pixelize", "mosaic", 10, "GdkPixbuf 'tiles' downscale x 0.1 (block mean): 10 px blocks",
            f"{SHUTTER}, share/shutter/resources/modules/Shutter/Draw/DrawingTool.pm:2564-2569"),
    Default("ShareX (new editor)", "Blur", "blur", 30, "Skia Gaussian blur, sigma 30 px",
            f"{SHAREX}, ShareX.ImageEditor/Integration/ImageEditorOptions.cs:187; "
            "Core/Annotations/Effects/BlurAnnotation.cs:47,82; Presentation/Controllers/EditorInputController.cs:449"),
    Default("ShareX (new editor)", "Pixelate", None, 20,
            "bilinear downscale by 20 without mipmaps, then nearest upscale",
            f"{SHAREX}, ShareX.ImageEditor/Integration/ImageEditorOptions.cs:188; "
            "Core/Annotations/Effects/PixelateAnnotation.cs:47-59",
            "samples a few pixels per block instead of their mean: another operator"),
    Default("Greenshot", "Pixelize (default obfuscation)", None, 5,
            "blocks of 5 px whose edges are jittered at random by up to a third of the size",
            f"{GREENSHOT}, src/Greenshot.Editor/Drawing/Filters/PixelizationFilter.cs:43,120-128",
            "randomised block grid, not a regular one"),
    Default("Greenshot", "Blur", None, 6, "box blur run twice, radius 6, plus a noise pattern",
            f"{GREENSHOT}, src/Greenshot.Editor/Drawing/Filters/BlurFilter.cs:44,47,66",
            "box blur with noise, not a Gaussian"),
    Default("ksnip (kImageAnnotator)", "Blur", None, 10, "Qt exponential blur, alpha = |radius - 21| with radius 10",
            f"{KIA}, src/annotations/misc/ImageBlurrer.cpp:29-31,108-110",
            "exponential (recursive) blur, not a Gaussian"),
    Default("Flameshot", "Pixelate", None, None,
            "fills the box with colours sampled from the selection's fringe; the inside is never read",
            f"{FLAMESHOT}, src/tools/pixelate/pixelatetool.cpp:58-60,65,104; src/utils/confighandler.cpp:122,141",
            "uses no pixel inside the box: safe by construction (not tested)"),
)


def grid_value(op: str, value: float) -> float:
    """The largest grid value not above `value`. Below the grid there is none: a stronger grid setting would be
    optimistic, so that is an error (no tool's default is there)."""
    grid = sorted(EXT[op])
    below = [g for g in grid if g <= value]
    if not below:
        raise ValueError(f"{op} {value} is below the grid {grid}")
    return below[-1]


def lookup(e1_cells: list[dict], d: Default) -> dict:
    """Verdicts of a mapped default for every type and text size in E1."""
    g = grid_value(d.op, d.value)
    by = {(c["cell"]["kind"], c["cell"]["size"]): c for c in e1_cells
          if c["cell"]["op"] == d.op and float(c["cell"]["param"]) == float(g)}
    out = {}
    for kind in TYPES:
        for size in SIZES:
            c = by.get((kind, size))
            if c is None:
                raise KeyError(f"E1 has no cell {kind}|{d.op}|{g}|{size}")
            out[f"{kind}|{size}"] = {"verdict": c["verdict"], "a1": c["a1"]["char_acc"], "a2": c["a2"]["char_acc"],
                                     "a0": c["a0"]["char_acc"]}
    return {"grid_value": g, "verdicts": out, "summary": out[f"{SUMMARY[0]}|{SUMMARY[1]}"]["verdict"]}


def run(e1_line: dict, e1b_line: dict) -> dict:
    pool = e1_line["results"]["cells"] + e1b_line["results"]["cells"]
    rows = []
    for d in TOOLS:
        row = asdict(d)
        if d.mapped():
            row.update(lookup(pool, d))
        rows.append(row)
    return {"tools": rows, "summary_row": f"{SUMMARY[0]}|{SUMMARY[1]}"}


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    last = {}
    for line in ledger.read():
        last[line["experiment"]] = line
    if "e1" not in last or "e1b" not in last:
        raise SystemExit("E1 and E1b need ledger lines first (run their final stages)")
    e1, e1b = last["e1"], last["e1b"]
    res = run(e1, e1b)
    for r in res["tools"]:
        print(f'{r["tool"]:24s} {r["feature"]:31s} {r.get("summary", "not on the map: " + r["reason"])}')
    ledger.record("e7_tools", {"lookup": "largest grid value not above the default", "summary_row": res["summary_row"]},
                  res, {"e1_commit": e1["git"]["commit"], "e1_time": e1["time"], "e1b_commit": e1b["git"]["commit"],
                        "e1b_time": e1b["time"],
                        "tools_sha256": ledger.sha256_strings([json.dumps(asdict(d), sort_keys=True) for d in TOOLS])})


if __name__ == "__main__":
    main()
