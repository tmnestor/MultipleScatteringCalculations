#!/usr/bin/env python3
"""More angles and higher frequencies in the small inversion, in greyscale for print.

Top: the change of mu over its value at the core of the moderate body, on the plane y = 0: the truth, and the
body as each of the four designs of ``measure_inversion_angles_frequencies.py`` recovers it.
Bottom: the expected error of the model by the linear theory, for the designs of ``measure_inversion_design.py``,
each with its control, the first design with as much less noise as the richer one has more data.

Run:  python scripts/plot_inversion_design.py
Writes LatexPDFs/reports/AdjointStateGradients/figures/fig_design.pdf.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_interface_inversion import FINE, INK, INK2, MUTED, RAMP, ROOT, section, shown

SOLVED = ROOT / "scripts" / "measure_inversion_angles_frequencies.json"
EXPECTED = ROOT / "scripts" / "measure_inversion_design.json"
OUT = ROOT / "LatexPDFs" / "reports" / "AdjointStateGradients" / "figures" / "fig_design.pdf"
SIDE = 0.8 / 3  # km, a cell of the inversion
TITLES = {
    "first": "10 waves\n6, 10 rad/s",
    "angles": "50 waves\n6, 10 rad/s",
    "frequency": "10 waves\n6, 10, 16 rad/s",
    "both": "50 waves\n6, 10, 16 rad/s",
}
NAMES = {
    "first": "First design: 10 waves, 32 receivers, 6 and 10 rad/s",
    "more and wider receivers": "64 receivers, up to 3.6 km out",
    "more angles of incidence": "50 waves",
    "both": "50 waves and 64 receivers",
    "higher frequency added": "16 rad/s added",
    "two higher frequencies added": "16 and 24 rad/s added",
    "only the higher frequencies": "16 and 24 rad/s alone",
    "angles and higher frequencies": "50 waves, 16 and 24 rad/s added",
    "everything": "50 waves, 64 receivers, 16 and 24 rad/s added",
}


def main() -> None:
    solved, expected = json.loads(SOLVED.read_text()), json.loads(EXPECTED.read_text())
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
    fig = plt.figure(figsize=(6.4, 4.6), constrained_layout=True)
    grid = fig.add_gridspec(2, 1, height_ratios=[1, 1.9])

    cells = np.array(solved["cells"])
    models = [("Truth\n", np.array(solved["truth"]))]
    models += [(TITLES[k], np.array(shown(d)["model"])) for k, d in solved["designs"].items()]
    sections = [(title, section(cells, m)) for title, m in models]
    top = max(1.0, *(float(v.max()) for _, v in sections))
    row, axes, image = grid[0].subgridspec(1, len(models)), [], None
    angle = np.linspace(0, 2 * np.pi, 200)
    for i, (title, values) in enumerate(sections):
        ax = fig.add_subplot(row[0, i])
        x, z = values.shape[1] / FINE / 2 * SIDE, values.shape[0] / FINE / 2 * SIDE
        image = ax.imshow(
            values, extent=(-x, x, z, -z), cmap=RAMP, vmin=0, vmax=top, interpolation="nearest"
        )
        ax.axhline(0.0, color=INK, lw=0.7, ls=(0, (4, 2)))
        ax.plot(1.2 * np.cos(angle), 0.8 * np.sin(angle), color=INK, lw=0.8)
        ax.set_title(title, fontsize=7.5, color=INK)
        ax.set_xlabel("x (km)")
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        if i == 0:
            ax.set_ylabel("Depth z (km)")
        else:
            ax.set_yticklabels([])
        axes.append(ax)
    bar = fig.colorbar(image, ax=axes, shrink=0.8, pad=0.01)
    bar.set_label("Change of μ over its\nvalue at the core")
    bar.outline.set_linewidth(0.4)

    ax = fig.add_subplot(grid[1])
    for i, name in enumerate(NAMES):
        one = expected["designs"][name]
        error, control = one["error"], one["control"]["error"]
        ax.plot([error, control], [i, i], color=MUTED, lw=0.9, zorder=1)
        if name != "first":
            ax.plot(
                control, i, "o", ms=5, mfc="white", mec=INK, mew=0.9, label="Control" if i == 1 else None
            )
        ax.plot(error, i, "o", ms=5, color=INK, label="Design" if i == 0 else None)
        ax.annotate(f"{error:.3f}", (error, i), xytext=(-6, 0), textcoords="offset points", ha="right",
                    va="center", color=INK2)  # fmt: skip
    ax.set_yticks(range(len(NAMES)), list(NAMES.values()))
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.27)
    ax.set_xlabel("Expected relative error of the model, linear theory")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="upper left")
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
