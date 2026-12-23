"""How far the polynomial fit of the medium in a cell leaves the range of the medium it fits.

A cell of degree one or two holds the L2 projection of the profile onto its polynomials. Where the profile
is steep, or jumps, the projection overshoots: on the side of the cell outside a sharp sphere it is
negative, and inside it exceeds one. With a contrast that is s times the standard one the fitted medium
is background + s x contrast x fit, so a fit that reaches -u makes lambda negative once
s > lambda / (u Dlambda), and likewise the shear modulus, the bulk modulus and the density. This script
measures u on the two bodies of the strong-contrast sweep of ``measure_two_term_fft.py``, at the 27 points
of each cell at which the package tests the fitted medium (corners, edge midpoints, face centres and the
centre), and from it the multiple of the standard contrast at which each property first fails.

The bodies: the sharp uniform sphere (the indicator of the sphere of radius a; means of the indicator times
each contrast function, exact along z and by a midpoint rule of 128 x 128 points across, as in
``measure_two_term_fft.py`` but with half its points) and the thin-shell sphere (full contrast within
0.75 a, the quintic step outside; the package's own projection by a 6 x 6 x 6 Gauss rule).

Run:
    conda run -n seismic python -u scripts/measure_cut_cell_overshoot.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gate_sphere_cell_average_vs_mie import CONTRAST, REF  # noqa: E402
from pilot_graded_sphere_vs_exact import RADIUS  # noqa: E402

from cubic_scattering.graded_voxel.basis import (  # noqa: E402
    CONTRAST_BASIS,
    CONTRAST_NORMS,
    contrast_values,
)
from cubic_scattering.graded_voxel.octree import uniform_leaves  # noqa: E402

OUT = Path(__file__).with_suffix(".json")
GRIDS = (8, 16, 24, 32)
N_MID = 128
CORE = 0.75 * RADIUS
PROBES = np.array(
    [[s0, s1, s2] for s0 in (-1, 0, 1) for s1 in (-1, 0, 1) for s2 in (-1, 0, 1)], dtype=float
)
MEAN_SQUARE = np.array(CONTRAST_NORMS) / 8.0


def sharp_coefficients(centres: np.ndarray, h: float) -> np.ndarray:
    """The ten coefficients of the projection of the sphere's indicator in each cut cell: (N, 10)."""
    mid = (np.arange(N_MID) + 0.5) * 2.0 / N_MID - 1.0
    x, y = np.meshgrid(mid, mid, indexing="ij")
    out = np.empty((len(centres), 10))
    for i, c in enumerate(centres):
        half = np.sqrt(np.clip(RADIUS**2 - (c[0] + h * x) ** 2 - (c[1] + h * y) ** 2, 0.0, None))
        top = np.clip((np.minimum(c[2] + h, half) - c[2]) / h, -1.0, 1.0)
        bottom = np.clip((np.maximum(c[2] - h, -half) - c[2]) / h, -1.0, 1.0)
        inside = top > bottom
        z_power = [
            np.where(inside, (top ** (e + 1) - bottom ** (e + 1)) / (2.0 * (e + 1)), 0.0) for e in range(3)
        ]
        out[i] = [
            sum(float((coef * x ** e[0] * y ** e[1] * z_power[e[2]]).mean()) for e, coef in poly.items())
            for poly in CONTRAST_BASIS
        ]
    return out / MEAN_SQUARE


def shell_coefficients(centres: np.ndarray, h: float) -> np.ndarray:
    """The same for the thin-shell sphere, by the package's Gauss rule: (N, 10)."""
    g, w = np.polynomial.legendre.leggauss(6)
    xi = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    ww = np.einsum("i,j,k->ijk", w, w, w).ravel()
    pts = centres[:, None, :] + h * xi[None, :, :]
    s = np.clip((RADIUS - np.linalg.norm(pts, axis=-1)) / (RADIUS - CORE), 0.0, 1.0)
    f = s**3 * (10.0 - 15.0 * s + 6.0 * s**2)
    return f @ (contrast_values(xi) * ww).T / np.array(CONTRAST_NORMS)


def flat_cut_check() -> list[dict[str, float]]:
    """A plane parallel to a face, cutting the cell at local coordinate c (the medium on the side xi > c).

    The fit of degree one is phi + 3 m xi along the normal, with phi = (1 - c) / 2 and m = (1 - c^2) / 4,
    and its lowest value, at the far face xi = -1, is -(1 - c)(1 + 3 c) / 4: at most -1/3, at c = 1/3.
    Here that closed form is set against the projection computed by a midpoint rule of 200 000 points.
    """
    xi = (np.arange(200000) + 0.5) / 100000.0 - 1.0
    rows = []
    for c in (-0.5, 0.0, 1.0 / 3.0, 0.6, 0.9):
        chi = (xi > c).astype(float)
        measured = float(chi.mean() - 3.0 * (chi * xi).mean())
        closed = -(1.0 - c) * (1.0 + 3.0 * c) / 4.0
        if abs(measured - closed) > 1e-4:
            raise SystemExit(f"flat cut at c = {c}: measured {measured}, closed form {closed}")
        rows.append({"c": c, "lowest_fit_measured": measured, "lowest_fit_closed_form": closed})
    return rows


def first_failures(lowest: float) -> dict[str, float | None]:
    """The multiple of the standard contrast at which each property of the fitted medium reaches zero,
    for a fit whose lowest value is ``lowest`` (None when the fit is nowhere negative)."""
    if lowest >= 0.0:
        return {"lambda": None, "shear": None, "bulk": None, "density": None}
    bulk, d_bulk = REF.lam + 2.0 * REF.mu / 3.0, CONTRAST.Dlambda + 2.0 * CONTRAST.Dmu / 3.0
    return {
        "lambda": REF.lam / (CONTRAST.Dlambda * -lowest),
        "shear": REF.mu / (CONTRAST.Dmu * -lowest),
        "bulk": bulk / (d_bulk * -lowest),
        "density": REF.rho / (CONTRAST.Drho * -lowest),
    }


def main() -> int:
    values = contrast_values(PROBES)  # (10, 27)
    flat = flat_cut_check()
    print("flat cut, degree one: c, lowest fit (measured, closed form)")
    for r in flat:
        print(f"   {r['c']:+.4f}  {r['lowest_fit_measured']:+.5f}  {r['lowest_fit_closed_form']:+.5f}")
    rows = []
    print("body, degree, cells across | cut cells | lowest fit | highest fit | first multiple that fails:")
    print("   lambda, shear modulus, bulk modulus, density")
    for body in ("sharp", "shell"):
        for n in GRIDS:
            centres, hs = uniform_leaves(RADIUS, n)
            h = float(hs[0])
            farthest = np.linalg.norm(np.abs(centres) + h, axis=1)
            nearest = np.linalg.norm(np.clip(np.abs(centres) - h, 0.0, None), axis=1)
            if body == "sharp":
                cut = centres[(farthest > RADIUS) & (nearest < RADIUS)]
                coeff = sharp_coefficients(cut, h)
            else:
                cut = centres[(farthest > CORE) & (nearest < RADIUS)]
                coeff = shell_coefficients(cut, h)
            for degree in (1, 2):
                keep = (4, 10)[degree - 1]
                fit = coeff[:, :keep] @ values[:keep]  # (N, 27)
                lowest, highest = float(fit.min()), float(fit.max())
                fails = first_failures(lowest)
                rows.append(
                    {
                        "body": body,
                        "degree": degree,
                        "n": n,
                        "half_width": h,
                        "cut_cells": len(cut),
                        "lowest_fit": lowest,
                        "highest_fit": highest,
                        "first_multiple_that_fails": fails,
                    }
                )
                text = ", ".join("none" if v is None else f"{v:.1f}" for v in fails.values())
                print(
                    f"{body:5s} p={degree} n={n:2d} | {len(cut):5d} | {lowest:+.4f} | {highest:.4f} | {text}",
                    flush=True,
                )
    OUT.write_text(
        json.dumps(
            {
                "radius": RADIUS,
                "core": CORE,
                "midpoint_rule": N_MID,
                "background": {"lambda": REF.lam, "mu": REF.mu, "rho": REF.rho},
                "contrast": {"Dlambda": CONTRAST.Dlambda, "Dmu": CONTRAST.Dmu, "Drho": CONTRAST.Drho},
                "flat_cut_degree_one": flat,
                "rows": rows,
            },
            indent=1,
        )
    )
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
