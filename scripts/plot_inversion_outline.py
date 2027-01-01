#!/usr/bin/env python3
"""Error bars of the recovered bodies with and without an outline, in greyscale for print.

As ``plot_inversion_descriptions.py``, for the averages of ``measure_inversion_averaging.py`` (smooth, the three
parameters together) and of ``measure_inversion_outline.py`` (an outline that the data find).

Run:  PYTHONPATH=. python scripts/plot_inversion_outline.py
Writes LatexPDFs/reports/AdjointStateGradients/figures/fig_outline.pdf.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_interface_inversion import ROOT
from plot_inversion_descriptions import BODIES, draw

SMOOTH = ROOT / "scripts" / "measure_inversion_averaging.json"
OUTLINE = ROOT / "scripts" / "measure_inversion_outline.json"
OUT = ROOT / "LatexPDFs" / "reports" / "AdjointStateGradients" / "figures" / "fig_outline.pdf"


def main() -> None:
    smooth, outline = json.loads(SMOOTH.read_text()), json.loads(OUTLINE.read_text())
    draw(
        {body: outline[body]["truth_at_the_nodes"] for body in BODIES},
        {
            "Smooth": {b: (smooth[b]["together"]["model"], smooth[b]["together"]["sd"]) for b in BODIES},
            "With an outline": {b: (outline[b]["model"], outline[b]["sd"]) for b in BODIES},
        },
        OUT,
    )


if __name__ == "__main__":
    main()
