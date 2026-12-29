#!/usr/bin/env python3
"""The irregular body, in greyscale for print (``LatexPDFs/ExactCouplingIntegrals/figures/fig_body.pdf``).

The counterpart of ``plot_graded_sphere_diagram.py``. Left: the section y = 0 through the centre in the plane
of incidence, z down: the contrast of the shear modulus, the surfaces of the three lobes, the cells of the
8-across model, the plane P wave coming down at 20 degrees and the receivers 1.5 a above the centre. Right,
top: the same contrast on the other two sections through the centre. Right, bottom: the contrasts of lambda,
mu and rho along the line PQ of the left panel, which passes through the first two lobes.

The body is that of ``measure_irregular_body.py`` (its FIRST version); nothing about it is repeated here.

Run:  python scripts/plot_irregular_body_diagram.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import measure_irregular_body as body  # noqa: E402
from plot_taup_graded_sphere import INK, INK2, MUTED  # noqa: E402

GREY = LinearSegmentedColormap.from_list("contrast", ["#ffffff", "#a8a8a8", "#303030"])
LIMIT = 0.2  # the largest contrast shown, as a share of the background
LAMBDA, MU, RHO = 0, 1, 2
P, Q = np.array([0.40, -0.85, 0.0]), np.array([-0.45, 0.85, 0.0])  # (z, x, y) / a, through lobes 1 and 2


def contrast(points: NDArray, which: int) -> NDArray:
    """The relative contrast of one property at points (N, 3) = (z, x, y) in units of a."""
    lobes = body.FIRST
    return np.sum([body.shape(lobe, points * body.A) * lobe.contrast[which] for lobe in lobes], axis=0)


def reach(lobe: body.Lobe, points: NDArray) -> NDArray:
    """The distance from the lobe's centre as a share of the distance to its surface: 1 on the surface."""
    return np.linalg.norm((points - lobe.centre) @ body.rotation(lobe.tilt) / lobe.semi, axis=1)


def section(ax: Axes, across: int, down: int, n: int = 400) -> matplotlib.image.AxesImage:
    """The contrast of mu on the plane through the centre spanned by two axes, with the lobes' surfaces."""
    g = np.linspace(-1.0, 1.0, n)
    horizontal, vertical = np.meshgrid(g, g)
    points = np.zeros((n * n, 3))
    points[:, across], points[:, down] = horizontal.ravel(), vertical.ravel()
    image = np.where(np.hypot(horizontal, vertical) <= 1.0, contrast(points, MU).reshape(n, n), np.nan)
    drawn = ax.imshow(image, extent=(-1, 1, 1, -1), cmap=GREY, vmin=-LIMIT, vmax=LIMIT, zorder=1)
    for lobe in body.FIRST:
        surface = reach(lobe, points).reshape(n, n)
        if surface.min() < 1.0:
            ax.contour(g, g, surface, levels=[1.0], colors=INK, linewidths=0.7, zorder=3)
    ax.add_patch(Circle((0, 0), 1.0, fill=False, ec=INK2, lw=0.6, ls=(0, (3, 2)), zorder=3))
    ax.set_aspect("equal")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return drawn


def cells(n: int) -> list[tuple[float, float]]:
    """The corners (x, z) of the model's cells that touch the plane y = 0: those that overlap the sphere r < a."""
    w = 2.0 / n
    corners = [(-1.0 + i * w, -1.0 + k * w) for i in range(n) for k in range(n)]
    return [
        (x, z) for x, z in corners if np.hypot(max(x, -(x + w), 0.0), max(z, -(z + w), 0.0)) < 1.0 - 1e-12
    ]


def geometry(ax: Axes) -> matplotlib.image.AxesImage:
    """The left panel: the body among its cells, the incident wave and the receivers."""
    drawn = section(ax, across=1, down=0)
    n = body.SECTION_GRID[1]
    for corner in cells(n):
        ax.add_patch(Rectangle(corner, 2.0 / n, 2.0 / n, fill=False, ec=INK2, lw=0.3, zorder=2))
    for number, (x, z) in (("1", (-0.42, 0.62)), ("2", (0.20, -0.60)), ("3", (0.60, 0.52))):
        ax.text(x, z, number, color=INK, fontsize=9, ha="center", va="center", zorder=5,
                bbox={"boxstyle": "circle,pad=0.15", "fc": "white", "ec": INK, "lw": 0.5})  # fmt: skip
    ax.plot([P[1], Q[1]], [P[0], Q[0]], color=INK, lw=0.9, ls=(0, (5, 1.5, 1, 1.5)), zorder=4)
    ax.text(P[1] - 0.24, P[0] + 0.06, "P", color=INK, fontsize=7.5, ha="center", va="center", zorder=5)
    ax.text(Q[1] + 0.24, Q[0] - 0.06, "Q", color=INK, fontsize=7.5, ha="center", va="center", zorder=5)
    # receivers, and the incident plane P wave: its fronts lie across the direction it travels in
    top = body.RECEIVER_Z
    ax.plot([body.RECEIVERS[0], body.RECEIVERS[-1]], [top, top], color=INK, lw=0.8, zorder=3)
    ax.plot(body.RECEIVERS[::4], np.full(len(body.RECEIVERS[::4]), top), "v", ms=3.2, color=INK, zorder=4)
    down, right = body.INCIDENT[0], body.INCIDENT[1]
    middle = np.array([-0.55, -2.25])  # (x, z)
    for s in (-0.17, 0.0, 0.17):
        front = middle + s * np.array([right, down])
        ends = np.array([front - 0.75 * np.array([down, -right]), front + 0.75 * np.array([down, -right])])
        ax.plot(ends[:, 0], ends[:, 1], color=INK2, lw=0.7)
    tail, tip = middle - 0.33 * np.array([right, down]), middle + 0.52 * np.array([right, down])
    ax.annotate("", xy=tuple(tip), xytext=tuple(tail),
                arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 0.9, "mutation_scale": 8})  # fmt: skip
    ax.text(0.35, -2.42, "plane P wave,\n20\u00b0 from the vertical", color=INK2, va="center", fontsize=7)
    ax.text(2.0, top - 0.13, "receivers", color=INK, va="center", ha="right", fontsize=7)
    ax.annotate("", xy=(-1.45, 0.0), xytext=(-1.45, top),
                arrowprops={"arrowstyle": "<|-|>", "color": INK2, "lw": 0.6, "mutation_scale": 6})  # fmt: skip
    ax.text(-1.52, 0.5 * top, "$1.5a$", color=INK2, ha="right", va="center", fontsize=7)
    ax.plot([-1.5, 0.0], [0.0, 0.0], color=MUTED, lw=0.5, ls=(0, (2, 2)), zorder=2)
    ax.text(0.78, 0.86, "$r=a$", color=INK2, fontsize=7)
    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(1.1, -2.85)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-1.5, -1, 0, 1])
    ax.set_xlabel("$x/a$")
    ax.set_ylabel("$z/a$ (down)")
    ax.set_title("section $y=0$, plane of incidence", fontsize=7.5)
    return drawn


def profile(ax: Axes) -> None:
    """The contrasts along PQ, told apart by line style, since the figure has to read in grey."""
    t = np.linspace(0.0, 1.0, 500)
    points = P + t[:, None] * (Q - P)
    distance = t * np.linalg.norm(Q - P)
    for which, name, style, width in (
        (LAMBDA, "$\\lambda$", (0, (5, 2)), 0.9),
        (MU, "$\\mu$", "-", 1.3),
        (RHO, "$\\rho$", (0, (1, 1.2)), 1.2),
    ):
        ax.plot(distance, 100.0 * contrast(points, which), color=INK, ls=style, lw=width, label=name)
    ax.axhline(0.0, color=MUTED, lw=0.5)
    ax.set_xlim(0.0, distance[-1])
    ax.set_ylim(-1.0, 21.0)
    ax.set_xlabel("distance from P towards Q, in $a$")
    ax.set_ylabel("contrast (%)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right", handlelength=2.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> int:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlecolor": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42})  # fmt: skip
    fig = plt.figure(figsize=(7.1, 3.9), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=[2.05, 1, 1], height_ratios=[1.1, 1])
    left = fig.add_subplot(grid[:, 0])
    drawn = geometry(left)
    small = [fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[0, 2])]
    for ax, across, down, title, xlabel, ylabel in (
        (small[0], 2, 0, "section $x=0$", "$y/a$", "$z/a$ (down)"),
        (small[1], 1, 2, "section $z=0$, from above", "$x/a$", "$y/a$"),
    ):
        section(ax, across, down)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
    bar = fig.colorbar(
        drawn, ax=small, location="bottom", shrink=0.7, aspect=32, ticks=[-0.2, -0.1, 0, 0.1, 0.2]
    )
    bar.ax.set_xticklabels(["\u221220", "\u221210", "0", "10", "20"])
    bar.set_label("contrast of $\\mu$ (%)")
    profile(fig.add_subplot(grid[1, 1:]))
    out = ROOT / "LatexPDFs" / "ExactCouplingIntegrals" / "figures" / "fig_body.pdf"
    fig.savefig(out, dpi=300)
    fig.savefig(ROOT / "scratch" / "taup" / "fig_body.png", dpi=170)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
