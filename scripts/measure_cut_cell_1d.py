"""One-dimensional measurement: a constant cell cut by a jump in the modulus.

The question. On a sharp surface the voxel scheme is of first order at every degree. Is that loss a
property of the problem, or of the medium that a cut cell is given?

Model. (M u')' + rho w^2 u = 0. A slab [a, b] of (M1, rho1) sits in a background (M0, rho0) = (1, 1).
The volume integral equation uses the whole-space Green's function of the background. Each cell holds
one displacement and one independent strain, both constant, and the equation is tested by cell averages
(Galerkin). The cells are equal, of width d = 1/n on [0, 1], and the faces of the slab fall inside
cells.

The two cut cells. A cell cut by a face holds either
    arithmetic: the volume-weighted mean of the modulus (what projecting the medium onto constants
                gives), or
    harmonic:   the volume-weighted mean of the compliance (the laminate, or Backus, average for a
                normal along x).
The density is the volume-weighted mean in both.

Reference. The exact slab, by the propagator of (u, sigma).

Grids. With the faces at 1/3 and 2/3 and n = 4, 16, 64, ..., every grid cuts its cells in the same
proportions, so the order between grids is clean.

The results are written beside this script, in measure_cut_cell_1d.json. The script is written from
scratch and shares no code with the package.

Run: python scripts/measure_cut_cell_1d.py
"""

import json
from pathlib import Path
from typing import Any

import numpy as np

WAVENUMBER = 3.0
RULES = ("arithmetic", "harmonic")


def exact_reflection(k0: float, m1: float, rho1: float, a: float, b: float) -> complex:
    """Exact displacement reflection coefficient of the slab, phase referred to x = 0."""
    k1 = k0 * np.sqrt(rho1 / m1)
    length = b - a
    u_b, s_b = 1.0 + 0j, 1j * k0  # transmitted wave of unit amplitude at x = b
    u_a = u_b * np.cos(k1 * length) - s_b * np.sin(k1 * length) / (m1 * k1)
    s_a = u_b * m1 * k1 * np.sin(k1 * length) + s_b * np.cos(k1 * length)
    q = 1j * k0 * u_a / s_a
    return (q - 1.0) / (q + 1.0) * np.exp(2j * k0 * a)


def cell_media(
    n: int, m1: float, rho1: float, a: float, b: float, rule: str
) -> tuple[np.ndarray, np.ndarray]:
    """Modulus and density held by each cell; the rule sets the modulus of a cut cell."""
    d = 1.0 / n
    left = np.arange(n) * d
    fraction = np.clip(np.minimum(left + d, b) - np.maximum(left, a), 0.0, None) / d
    rho = 1.0 + fraction * (rho1 - 1.0)
    if rule == "arithmetic":
        modulus = 1.0 + fraction * (m1 - 1.0)
    elif rule == "harmonic":
        modulus = 1.0 / (1.0 + fraction * (1.0 / m1 - 1.0))
    else:
        raise ValueError(f"unknown rule {rule!r}: use one of {RULES}")
    return modulus, rho


def solve(n: int, k: float, modulus: np.ndarray, rho: np.ndarray) -> complex:
    """Reflection coefficient of the cell scheme (M0 = rho0 = 1, so omega = k)."""
    d = 1.0 / n
    x = (np.arange(n) + 0.5) * d
    form = 2.0 * np.sin(0.5 * k * d) / k  # integral of exp(i k s) over one cell about its centre
    distance = np.abs(x[:, None] - x[None, :])
    sign = np.sign(x[:, None] - x[None, :])
    pair = np.exp(1j * k * distance) * form**2 / d
    amplitude = 1j / (2.0 * k)
    a_mat = amplitude * pair
    np.fill_diagonal(a_mat, amplitude * 2.0 * (1j * d / k - (np.exp(1j * k * d) - 1.0) / k**2) / d)
    b_mat = -0.5 * sign * pair  # the diagonal vanishes by antisymmetry
    c_mat = -np.eye(n) - k**2 * a_mat
    d_rho, d_m = rho - 1.0, modulus - 1.0
    top = np.hstack([np.eye(n) - k**2 * a_mat * d_rho[None, :], -b_mat * d_m[None, :]])
    bottom = np.hstack([-(k**2) * b_mat * d_rho[None, :], np.eye(n) - c_mat * d_m[None, :]])
    u0 = np.exp(1j * k * x) * form / d
    solution = np.linalg.solve(np.vstack([top, bottom]), np.concatenate([u0, 1j * k * u0]))
    u, strain = solution[:n], solution[n:]
    return complex(np.sum((0.5j * k * d_rho * u + 0.5 * d_m * strain) * np.exp(1j * k * x)) * form)


def run(label: str, m1: float, rho1: float, a: float, b: float, grids: list[int]) -> dict[str, Any]:
    """Errors and orders of both cut cells on one sequence of grids."""
    k = WAVENUMBER
    reference = exact_reflection(k, m1, rho1, a, b)
    case: dict[str, Any] = {
        "case": label,
        "modulus_ratio": m1,
        "density_ratio": rho1,
        "slab": [a, b],
        "cells": grids,
        "exact_reflection_modulus": abs(reference),
    }
    step = np.log(grids[1] / grids[0])
    print(f"\n{label}: M1 = {m1}, rho1 = {rho1}, slab [{a:.4f}, {b:.4f}]")
    for rule in RULES:
        errors = []
        for n in grids:
            modulus, rho = cell_media(n, m1, rho1, a, b, rule)
            errors.append(float(abs(solve(n, k, modulus, rho) - reference) / abs(reference)))
        order = [float(np.log(errors[i] / errors[i + 1]) / step) for i in range(len(errors) - 1)]
        case[rule] = {"errors": errors, "orders": order}
        print(f"  {rule:10s} errors " + "  ".join(f"{v:.3e}" for v in errors))
        print(f"  {'':10s} orders " + "  ".join(f"{v:5.2f}" for v in order))
    return case


def main() -> None:
    """Run the six cases and store their results beside this script."""
    quads = [4, 16, 64, 256, 1024]
    third, two_thirds = 1.0 / 3.0, 2.0 / 3.0
    cases = [
        run("faces on cell faces (control)", 1.5, 1.2, 0.25, 0.75, quads),
        run("faces inside cells, modulus and density", 1.5, 1.2, third, two_thirds, quads),
        run("faces inside cells, modulus only", 1.5, 1.0, third, two_thirds, quads),
        run("faces inside cells, density only", 1.0, 1.2, third, two_thirds, quads),
        run("faces inside cells, fourfold modulus", 4.0, 1.0, third, two_thirds, quads),
        run("faces inside cells, other cut fractions", 1.5, 1.2, third, two_thirds, [8, 32, 128, 512]),
    ]
    record = {
        "description": "A constant cell cut by a jump in the modulus, in one dimension",
        "wavenumber": WAVENUMBER,
        "cases": cases,
    }
    out = Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(f"\nwrote {out.name}")


if __name__ == "__main__":
    main()
