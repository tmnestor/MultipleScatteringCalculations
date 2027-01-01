#!/usr/bin/env python3
"""Error bars of the recovered bodies under two descriptions of a body, in greyscale for print.

For each body of ``measure_inversion_descriptions.py`` the change of mu over its value at the core, at the
nodes of the finer grid: above along the line y = z = 0, below with depth along x = y = 0. The bars are two
standard deviations each way, for the description ``first`` (neighbouring nodes differ at random) and for
``second together`` (smooth, and the three parameters may vary together).

Run:  PYTHONPATH=. python scripts/plot_inversion_descriptions.py
Writes LatexPDFs/reports/AdjointStateGradients/figures/fig_descriptions.pdf.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_inversion_angles_frequencies import GRID
from plot_interface_inversion import INK, INK2, MUTED, ROOT

RECORD = ROOT / "scripts" / "measure_inversion_descriptions.json"
OUT = ROOT / "LatexPDFs" / "reports" / "AdjointStateGradients" / "figures" / "fig_descriptions.pdf"
ACROSS, DEEP, SIDE = GRID
SHAPE = (DEEP - 1, ACROSS - 1, ACROSS - 1)  # the nodes: z, x, y
MU = 1
BODIES = ("moderate", "strong", "slow")
SHOWN = (("first", "Differences"), ("second together", "Smooth, together"))
MARKS = (("s", "white", MUTED), ("o", INK, INK))


def along(nodes: list, line: str) -> NDArray:
    """mu at the nodes of the line through the centre, along x or with depth."""
    mu = np.array(nodes)[:, MU].reshape(SHAPE)
    z, x, y = (n // 2 for n in SHAPE)
    return mu[z, :, y] if line == "x" else mu[:, x, y]


def draw(truth: dict, shown: dict, out: Path) -> None:
    """``truth``: body to nodal values; ``shown``: label to body to (model, standard deviations)."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK2,
            "axes.linewidth": 0.6,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, len(BODIES), figsize=(6.4, 4.6), sharey=True, constrained_layout=True)
    for row, line in zip(axes, ("x", "z"), strict=True):
        n = SHAPE[1] if line == "x" else SHAPE[0]
        place = (np.arange(n) - n // 2) * SIDE
        for ax, body in zip(row, BODIES, strict=True):
            ax.plot(place, along(truth[body], line), color=INK, lw=1.2, label="Truth")
            for (label, found), (mark, fill, ink), offset in zip(
                shown.items(), MARKS, (-0.03, 0.03), strict=True
            ):
                model, sd = found[body]
                ax.errorbar(
                    place + offset,
                    along(model, line),
                    2 * along(sd, line),
                    fmt=mark,
                    ms=3.5,
                    mfc=fill,
                    mec=INK,
                    mew=0.7,
                    color=ink,
                    elinewidth=0.9,
                    capsize=1.8,
                    label=label,
                )
            ax.axhline(0.0, color=MUTED, lw=0.5)
            ax.set_xlabel("x (km)" if line == "x" else "Depth z (km)")
            ax.spines[["top", "right"]].set_visible(False)
            if line == "x":
                ax.set_title(f"{body.capitalize()} body", fontsize=7.5, color=INK)
        row[0].set_ylabel("Change of μ over its\nvalue at the core")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncols=3, loc="outside lower center")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)
    print(out)


def main() -> None:
    record = json.loads(RECORD.read_text())
    of = {body: record[body]["descriptions"] for body in BODIES}
    draw(
        {body: record[body]["truth_at_the_nodes"] for body in BODIES},
        {label: {b: (of[b][name]["model"], of[b][name]["sd"]) for b in BODIES} for name, label in SHOWN},
        OUT,
    )


if __name__ == "__main__":
    main()
