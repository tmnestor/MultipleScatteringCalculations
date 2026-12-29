#!/usr/bin/env python3
"""The irregular body and its sections in three versions of the medium, for greyscale print.

Top: the shear modulus on the vertical section y = 0, the first body and the changed one, with the cells of
the model that produced the sections, and the difference that the change makes to the record. Bottom: the
upward displacement at the receivers in each version, on one scale: black up, white down.

Reads measure_irregular_body.npz (``measure_irregular_body.py sections``); writes
LatexPDFs/ExactCouplingIntegrals/figures/fig_irregular.pdf, and a PNG in scratch/taup for a quick look.

Run:  python scripts/plot_irregular_body.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import measure_irregular_body as body  # noqa: E402

GREY = LinearSegmentedColormap.from_list("seismic_grey", ["#ffffff", "#7f7f7f", "#000000"])
CLIP = 0.6
WINDOW = (4.0, 16.0)  # times shown, in a/beta


def modulus(lobes: tuple[body.Lobe, ...], n: int = 300) -> np.ndarray:
    """The relative contrast of the shear modulus on y = 0, z down the rows."""
    x = np.linspace(-1.0, 1.0, n) * body.A
    z, h = np.meshgrid(x, x, indexing="ij")
    points = np.stack([z.ravel(), h.ravel(), np.zeros(n * n)], axis=1)
    return sum(body.shape(lobe, points) * lobe.contrast[1] for lobe in lobes).reshape(n, n)


def main() -> int:
    data = np.load(ROOT / "scripts" / "measure_irregular_body.npz")
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 5.6), constrained_layout=True)
    for ax, name in zip(axes[0, :2], ("first", "changed"), strict=True):
        im = ax.imshow(
            modulus(body.VERSIONS[name][1]), extent=(-1, 1, 1, -1), cmap=GREY, vmin=-0.2, vmax=0.2
        )
        n = body.SECTION_GRID[1]
        for edge in np.linspace(-1.0, 1.0, n + 1):
            ax.axhline(edge, color="0.35", lw=0.25)
            ax.axvline(edge, color="0.35", lw=0.25)
        ax.set_title(f"{name}, y = 0")
        ax.set_xlabel("x / a")
        ax.set_ylabel("z / a (down)")
    fig.colorbar(
        im,
        ax=axes[0, :2],
        location="bottom",
        shrink=0.6,
        aspect=35,
        ticks=[-0.2, -0.1, 0.0, 0.1, 0.2],
        label="shear modulus, relative contrast",
    )
    t, x = data["time"], data["receivers"]
    keep = (t >= WINDOW[0]) & (t <= WINDOW[1])
    extent = (x[0], x[-1], WINDOW[1], WINDOW[0])
    peak = np.abs(data["first"][:, :, 0]).max()
    panels = [(axes[1, i], data[name][:, :, 0], name) for i, name in enumerate(body.VERSIONS)]
    panels.append((axes[0, 2], data["changed"][:, :, 0] - data["first"][:, :, 0], "changed minus first"))
    for ax, u, name in panels:
        ax.imshow(-u[keep] / peak, extent=extent, aspect="auto", cmap=GREY, vmin=-CLIP, vmax=CLIP)
        ax.set_title(name)
        ax.set_xlabel("receiver x / a")
        ax.set_ylabel(r"time (a / $\beta$)")
    fig.savefig(ROOT / "LatexPDFs" / "ExactCouplingIntegrals" / "figures" / "fig_irregular.pdf")
    fig.savefig(ROOT / "scratch" / "taup" / "irregular_body.png", dpi=150)
    return 0


if __name__ == "__main__":
    sys.exit(main())
