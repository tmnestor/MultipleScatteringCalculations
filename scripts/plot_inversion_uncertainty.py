#!/usr/bin/env python3
"""The uncertainty of the recovered bodies, in greyscale for print.

The upper rows, one for each body of ``measure_inversion_uncertainty.py``, on the plane y = 0, all for the
change of mu over its value at the core and at the nodes of the inversion: the true body, the recovered one at
the most probable weight, the size of its actual error, and the standard deviation from the inverse of the
full Hessian.
The last row: the same change along the line y = z = 0 with two standard deviations each way, at the weight
chosen by the misfit and at the most probable one, against the true body.

Run:  PYTHONPATH=. python scripts/plot_inversion_uncertainty.py
Writes LatexPDFs/reports/AdjointStateGradients/figures/fig_uncertainty.pdf.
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
from measure_interface_inversion import COARSE, nodes_to_cells
from plot_interface_inversion import INK, INK2, MUTED, RAMP, ROOT

UNCERTAINTY = ROOT / "scripts" / "measure_inversion_uncertainty.json"
FOUND = ROOT / "scripts" / "measure_interface_inversion.json"
OUT = ROOT / "LatexPDFs" / "reports" / "AdjointStateGradients" / "figures" / "fig_uncertainty.pdf"
ACROSS, DEEP, SIDE = COARSE
SHAPE = (DEEP - 1, ACROSS - 1, ACROSS - 1)  # the nodes: z, x, y
MU = 1
BODIES = ("moderate", "strong", "slow")


def on_plane(nodes: list | NDArray) -> NDArray:
    """mu at the nodes of the plane y = 0, (z, x)."""
    return np.array(nodes)[:, MU].reshape(SHAPE)[:, :, SHAPE[2] // 2]


def main() -> None:
    record, found = json.loads(UNCERTAINTY.read_text()), json.loads(FOUND.read_text())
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
    fig = plt.figure(figsize=(6.4, 7.2), constrained_layout=True)
    grid = fig.add_gridspec(len(BODIES) + 1, 1, height_ratios=[1] * len(BODIES) + [1.5])
    x, z = SHAPE[1] * SIDE / 2, SHAPE[0] * SIDE / 2
    angle = np.linspace(0, 2 * np.pi, 200)
    for i, body in enumerate(BODIES):
        one = record[body]
        truth, model = on_plane(one["truth_at_the_nodes"]), on_plane(one["at_the_nodes"])
        shown = {
            "Truth": truth,
            "Recovered": model,
            "Actual error": np.abs(model - truth),
            "Standard deviation": on_plane(one["full"][-1]["sd"]),
        }
        row = grid[i].subgridspec(1, 4)
        axes, images = [], []
        for k, (title, values) in enumerate(shown.items()):
            ax = fig.add_subplot(row[0, k])
            top = 1.8 if k < 2 else 0.9
            images.append(
                ax.imshow(
                    values, extent=(-x, x, z, -z), cmap=RAMP, vmin=0, vmax=top, interpolation="nearest"
                )
            )
            ax.axhline(0.0, color=INK, lw=0.7, ls=(0, (4, 2)))
            ax.plot(1.2 * np.cos(angle), 0.8 * np.sin(angle), color=INK, lw=0.8)
            ax.set_xticks([-1, 0, 1])
            ax.set_yticks([-0.8, 0, 0.8])
            if i == 0:
                ax.set_title(title, fontsize=7.5, color=INK)
            if i == len(BODIES) - 1:
                ax.set_xlabel("x (km)")
            if k == 0:
                ax.set_ylabel(f"{body.capitalize()} body\nDepth z (km)")
            else:
                ax.set_yticklabels([])
            axes.append(ax)
        for part, image in ((axes[:2], images[0]), (axes[2:], images[2])):
            bar = fig.colorbar(image, ax=part, shrink=0.85, pad=0.02, extend="max")
            bar.outline.set_linewidth(0.4)

    to_cells = nodes_to_cells(ACROSS, DEEP)
    row = grid[len(BODIES)].subgridspec(1, len(BODIES))
    along = (np.arange(SHAPE[1]) - SHAPE[1] // 2) * SIDE
    first: plt.Axes | None = None
    for i, body in enumerate(BODIES):
        ax = fig.add_subplot(row[0, i], sharey=first)
        one, way = record[body], found[body]["ways"]["full"]
        cells = np.array(way["path"][way["chosen"]["discrepancy"]]["model"])
        by_misfit = np.linalg.lstsq(to_cells, cells.reshape(-1, 3), rcond=None)[0]
        middle = SHAPE[0] // 2
        ax.plot(along, on_plane(one["truth_at_the_nodes"])[middle], color=INK, lw=1.2, label="Truth")
        for nodes, sd, offset, style, label in (
            (by_misfit, one["by_the_misfit"]["sd"], -0.05, {"mfc": "white"}, "Weight by the misfit"),
            (one["at_the_nodes"], one["full"][-1]["sd"], 0.05, {"mfc": INK}, "Most probable weight"),
        ):
            ax.errorbar(
                along + offset,
                on_plane(nodes)[middle],
                2 * on_plane(sd)[middle],
                fmt="o" if style["mfc"] == INK else "s",
                ms=4,
                color=INK if style["mfc"] == INK else MUTED,
                mec=INK,
                mew=0.8,
                elinewidth=1.0,
                capsize=2,
                label=label,
                **style,
            )
        ax.axhline(0.0, color=MUTED, lw=0.5)
        ax.set_title(f"{body.capitalize()} body", fontsize=7.5, color=INK)
        ax.set_xlabel("x (km)")
        ax.set_xticks([-1, 0, 1])
        ax.spines[["top", "right"]].set_visible(False)
        if first is None:
            ax.set_ylabel("Change of μ over its value at the core")
            first = ax
        else:
            ax.tick_params(labelleft=False)
    assert first is not None  # there is at least one body
    handles, labels = first.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncols=3, loc="outside lower center")
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
