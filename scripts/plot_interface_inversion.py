#!/usr/bin/env python3
"""The small inversions of ``measure_interface_inversion.py``, in greyscale for print.

The upper rows: for the moderate, the strong and the slow body, the change of mu over its value at the
body's core on the plane y = 0: the truth in the inversion's cells, then each way of inverting at the
smoothing chosen by the discrepancy principle, or at the least model error where no fit is good enough. The
last row: for each body, the error of the model against the misfit, along the range of smoothing weights.

Run:  python scripts/plot_interface_inversion.py
Writes LatexPDFs/reports/AdjointStateGradients/figures/fig_inversion.pdf.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import SubplotSpec

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "scripts" / "measure_interface_inversion.json"
OUT = ROOT / "LatexPDFs" / "reports" / "AdjointStateGradients" / "figures" / "fig_inversion.pdf"
INK, INK2, MUTED = "#111111", "#444444", "#8a8a8a"
RAMP = LinearSegmentedColormap.from_list("change", ["#ffffff", "#cfcfcf", "#8c8c8c", "#303030"])
SIDE = 0.4  # km, a cell
FINE = 10  # points drawn across a cell
WAYS = (
    ("born", "Single scattering", (0, (1, 1.6)), "^"),
    ("born jacobian", "Single-scattering Jacobian", (0, (5, 2)), "s"),
    ("full", "Exact Jacobian", "-", "o"),
)


def shown(way: dict) -> dict:
    """The solution drawn: the discrepancy principle's, or the one of least model error where none fits."""
    i = way["chosen"]["discrepancy"]
    return way["path"][way["chosen"]["least_model_error"] if i is None else i]


def section(cells: np.ndarray, model: np.ndarray) -> np.ndarray:
    """The change of mu on the plane y = 0, rows by depth, FINE points to a cell each way."""
    at = cells[:, 2] == 0  # the cells with 0 < y < 0.4 km, whose face xi_y = -1 is the plane
    z, x = cells[at, 0] - cells[:, 0].min(), cells[at, 1] - cells[:, 1].min()
    xi = (2 * np.arange(FINE) + 1) / FINE - 1
    image = np.empty(((z.max() + 1) * FINE, (x.max() + 1) * FINE))
    for i, k, (mean, in_z, in_x, in_y) in zip(z, x, model[at, :, 1], strict=True):
        image[i * FINE : (i + 1) * FINE, k * FINE : (k + 1) * FINE] = (
            mean - in_y + in_z * xi[:, None] + in_x * xi[None, :]
        )
    return image


def draw_sections(
    fig: plt.Figure, cell: SubplotSpec, body: str, record: dict, top: float, last: bool
) -> None:
    """One row: the truth and the three recovered models."""
    cells, ways = np.array(record["cells"]), record["ways"]
    models = [("Truth", np.array(record["truth"]))]
    models += [(label, np.array(shown(ways[key])["model"])) for key, label, _, _ in WAYS]
    angle = np.linspace(0, 2 * np.pi, 200)
    grid, axes, image = cell.subgridspec(1, 4), [], None
    for i, (label, model) in enumerate(models):
        ax = fig.add_subplot(grid[0, i])
        values = section(cells, model)
        deep, across = values.shape[0] / FINE, values.shape[1] / FINE
        extent = (-across / 2 * SIDE, across / 2 * SIDE, deep / 2 * SIDE, -deep / 2 * SIDE)
        image = ax.imshow(values, extent=extent, cmap=RAMP, vmin=0.0, vmax=top, interpolation="nearest")
        ax.axhline(0.0, color=INK, lw=0.7, ls=(0, (4, 2)))
        ax.plot(1.2 * np.cos(angle), 0.8 * np.sin(angle), color=INK, lw=0.8)
        ax.set_title(label.replace(" Jac", "\nJac"), fontsize=7.5, color=INK)
        ax.set_xticks([-1, 0, 1])
        if last:
            ax.set_xlabel("x (km)")
        ax.set_yticks([-1, 0, 1])
        if i == 0:
            ax.set_ylabel(f"{body.capitalize()} body\nDepth z (km)")
        else:
            ax.set_yticklabels([])
        axes.append(ax)
    bar = fig.colorbar(image, ax=axes, shrink=0.75, pad=0.01)
    bar.set_label("Change of μ over its\nvalue at the core")
    bar.outline.set_linewidth(0.4)


def draw_paths(ax: plt.Axes, body: str, record: dict) -> None:
    """The error of the model against the misfit, for each way."""
    for key, label, style, marker in WAYS:
        way = record["ways"][key]
        x = [e["misfit_over_data"] for e in way["path"]]
        y = [e["model_error"] for e in way["path"]]
        ax.plot(x, y, color=INK, lw=1.1, ls=style, marker=marker, ms=4, mfc="white", mew=0.8, label=label)
        one = shown(way)
        size = 6.5 if marker == "s" else 4.5  # two of them nearly coincide
        face = "white" if marker == "o" else INK
        ax.plot(one["misfit_over_data"], one["model_error"], marker, ms=size, color=INK, mfc=face, zorder=5)
    reachable = record["misfit_of_the_truth"]
    ax.axvline(reachable, color=MUTED, lw=0.8, zorder=0)
    ax.annotate(
        "truth",
        (reachable, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(3, -9),
        textcoords="offset points",
        color=INK2,
    )
    ax.set_title(f"{body.capitalize()} body", fontsize=7.5, color=INK)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.set_xlim(0.8, 60)
    ax.minorticks_off()
    ax.set_xlabel("Misfit over the number of data")
    ax.set_ylim(0.2, 0.65)  # single scattering goes on rising with less smoothing
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    records = json.loads(RECORD.read_text())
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
    fig = plt.figure(figsize=(6.4, 7.6), constrained_layout=True)
    grid = fig.add_gridspec(len(records) + 1, 1, height_ratios=[1] * len(records) + [1.7])
    drawn = [
        section(np.array(r["cells"]), np.array(shown(way)["model"])).max()
        for r in records.values()
        for way in r["ways"].values()
    ]
    top = max(1.0, *(float(v) for v in drawn))  # one scale for both bodies
    panels = grid[len(records)].subgridspec(1, len(records))
    first: plt.Axes | None = None
    for i, (body, record) in enumerate(records.items()):
        draw_sections(fig, grid[i], body, record, top, last=i == len(records) - 1)
        ax = fig.add_subplot(panels[0, i], sharex=first, sharey=first)
        draw_paths(ax, body, record)
        if first is None:
            ax.set_ylabel("Relative error of the model")
            first = ax
        else:
            ax.tick_params(labelleft=False)
    assert first is not None  # the record holds at least one body
    handles, labels = first.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, handlelength=3.2, ncols=3, loc="outside lower center")
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
