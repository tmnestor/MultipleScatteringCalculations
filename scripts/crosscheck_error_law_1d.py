"""Independent one-dimensional check of the error law of polynomial cells.

The scalar analogue of the layer experiment of the Error paper, written from scratch: it shares no code
with the package and none with the Mathematica notebooks.

Problem. u'' + k^2 (1 + eps(x)) u = 0 with eps supported on [0, D] and the incident wave exp(i k x).
As an integral equation, u = exp(i k x) + k^2 int g(x - x') eps(x') u(x') dx' with
g(x) = i exp(i k |x|) / (2 k).

Scheme. N equal cells. The field is held in Legendre polynomials of degree p in each cell, the medium is
projected onto Legendre polynomials of degree r in each cell, and the equation is tested against the
same polynomials (Galerkin). Blocks between different cells separate into moments; the block of a cell
with itself is integrated by Gauss-Legendre on the two triangles on either side of the kink of g.

References. A uniform slab has a closed form. A varying medium is integrated as an ordinary
differential equation (DOP853), which shares nothing with the integral scheme.

What is checked.
    1. The closed-form constants c_p = ((p+1)!)^2 / ((2p+2)! (2p+3)!), that is 1/12, 1/720 and
       1/100800, with the sign (-1)^p, at weak contrast.
    2. The orders 2, 4 and 6 for p = 0, 1 and 2 at a contrast of 50%.
    3. The rule min(2p+2, 2r+2) for seven pairs (p, r) on a medium that varies inside the cells.

The results are written beside this script, in crosscheck_error_law_1d.json.

Run: python scripts/crosscheck_error_law_1d.py
"""

import json
from collections.abc import Callable
from math import factorial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial import legendre
from scipy.integrate import solve_ivp

NODES, WEIGHTS = legendre.leggauss(40)
WAVENUMBER = 3.0
THICKNESS = 1.0
CELLS = [2, 4, 8, 16, 32]
Profile = Callable[[Any], Any]


def leg(degree: int, x: Any) -> Any:
    """Legendre polynomial of the given degree at x."""
    coefficients = np.zeros(degree + 1)
    coefficients[degree] = 1.0
    return legendre.legval(x, coefficients)


def project(eps_fn: Profile, centre: float, half: float, r: int) -> np.ndarray:
    """Legendre coefficients, to degree r, of the medium in one cell."""
    values = eps_fn(centre + half * NODES)
    return np.array([(2 * q + 1) / 2 * np.sum(WEIGHTS * values * leg(q, NODES)) for q in range(r + 1)])


def self_block(k: float, half: float, n: int, medium: np.ndarray) -> np.ndarray:
    """Double integral of exp(i k |x - x'|) over one cell, test degree by source degree."""
    out = np.zeros((n, n), complex)
    for node, weight in zip(NODES, WEIGHTS, strict=True):
        test = np.array([leg(m, node) for m in range(n)])
        inner = np.zeros(n, complex)
        for low, high in ((-1.0, node), (node, 1.0)):
            width, middle = (high - low) / 2, (high + low) / 2
            xi, w = middle + width * NODES, width * WEIGHTS
            kernel = np.exp(1j * k * half * np.abs(node - xi)) * legendre.legval(xi, medium)
            inner += np.array([np.sum(w * kernel * leg(m, xi)) for m in range(n)])
        out += weight * np.outer(test, inner)
    return half * half * out


def solve(k: float, thickness: float, cells: int, p: int, r: int, eps_fn: Profile) -> complex:
    """Reflection coefficient of the cell scheme with field degree p and medium degree r."""
    half = thickness / (2 * cells)
    centres = (np.arange(cells) + 0.5) * 2 * half
    n = p + 1
    basis = np.array([leg(m, NODES) for m in range(n)])
    up = np.exp(1j * k * half * NODES)
    down = np.conj(up)
    test_up = half * (basis * WEIGHTS * up).sum(1)
    test_down = half * (basis * WEIGHTS * down).sum(1)
    media = [project(eps_fn, x, half, r) for x in centres]
    sampled = np.array([legendre.legval(NODES, m) for m in media])
    source_up = half * np.einsum("mq,jq,q->jm", basis, sampled, WEIGHTS * up)
    source_down = half * np.einsum("mq,jq,q->jm", basis, sampled, WEIGHTS * down)
    amplitude = 1j / (2 * k)
    matrix = np.zeros((cells * n, cells * n), complex)
    cache: dict[bytes, np.ndarray] = {}
    for i in range(cells):
        rows = slice(i * n, (i + 1) * n)
        for j in range(cells):
            if i > j:
                block = (
                    amplitude
                    * np.exp(1j * k * (centres[i] - centres[j]))
                    * np.outer(test_up, source_down[j])
                )
            elif i < j:
                block = (
                    amplitude
                    * np.exp(1j * k * (centres[j] - centres[i]))
                    * np.outer(test_down, source_up[j])
                )
            else:
                key = np.round(media[j], 14).tobytes()
                if key not in cache:
                    cache[key] = amplitude * self_block(k, half, n, media[j])
                block = cache[key]
            matrix[rows, j * n : (j + 1) * n] = -(k**2) * block
        matrix[rows, rows] += np.diag(half * 2 / (2 * np.arange(n) + 1))
    incident = np.concatenate([np.exp(1j * k * x) * test_up for x in centres])
    field = np.linalg.solve(matrix, incident).reshape(cells, n)
    return (1j * k / 2) * sum(np.exp(1j * k * centres[j]) * (field[j] @ source_up[j]) for j in range(cells))


def exact(k: float, thickness: float, eps_fn: Profile) -> complex:
    """Reflection coefficient by direct integration of the differential equation."""

    def rhs(x: float, y: np.ndarray) -> list[complex]:
        return [y[1], -k * k * (1 + eps_fn(x)) * y[0]]

    start = [np.exp(1j * k * thickness), 1j * k * np.exp(1j * k * thickness)]
    sol = solve_ivp(rhs, [thickness, 0.0], start, method="DOP853", rtol=1e-13, atol=1e-15)
    u, du = sol.y[0, -1], sol.y[1, -1]
    return ((u - du / (1j * k)) / 2) / ((u + du / (1j * k)) / 2)


def slab_exact(k: float, thickness: float, eps: float) -> complex:
    """Closed-form reflection coefficient of a uniform slab."""
    k1 = k * np.sqrt(1 + eps)
    r = (k - k1) / (k + k1)
    phase = np.exp(2j * k1 * thickness)
    return r * (1 - phase) / (1 - r * r * phase)


def orders(errors: list[float]) -> list[float]:
    """Apparent order between successive halvings of the cell."""
    return [float(np.log2(errors[i] / errors[i + 1])) for i in range(len(errors) - 1)]


def constant(p: int) -> float:
    """The closed-form constant of the leading first-order error, with its sign."""
    return (-1) ** p * factorial(p + 1) ** 2 / (factorial(2 * p + 2) * factorial(2 * p + 3))


def graded(x: Any) -> Any:
    """A medium that varies smoothly inside every cell."""
    return 0.2 + 0.15 * np.sin(2 * np.pi * x / THICKNESS + 0.4) + 0.1 * np.cos(5 * x)


def main() -> None:
    """Run the three checks and store their results beside this script."""
    k, thickness = WAVENUMBER, THICKNESS
    record: dict[str, Any] = {
        "description": "One-dimensional scalar check of the error law of polynomial cells",
        "wavenumber": k,
        "thickness": thickness,
        "cells": CELLS,
    }

    record["reference_check"] = {
        "what": "direct integration against the closed-form slab, contrast 0.3",
        "difference": abs(exact(k, thickness, lambda x: 0.3 + 0 * x) - slab_exact(k, thickness, 0.3)),
    }

    weak = 1e-5
    reference = slab_exact(k, thickness, weak)
    constants: list[dict[str, Any]] = []
    for p in (0, 1, 2):
        grids = CELLS[: 5 - p]
        ratios = []
        for cells in grids:
            r_h = solve(k, thickness, cells, p, 0, lambda x: weak + 0 * x)
            ratios.append(float((r_h / reference - 1).real / (k * thickness / cells) ** (2 * p + 2)))
        constants.append({"p": p, "predicted": constant(p), "cells": grids, "error_over_kd_power": ratios})
    record["weak_contrast_constants"] = {"contrast": weak, "rows": constants}

    strong = 0.5
    reference = slab_exact(k, thickness, strong)
    rows: list[dict[str, Any]] = []
    for p in (0, 1, 2):
        errors = [
            float(
                abs(solve(k, thickness, cells, p, 0, lambda x: strong + 0 * x) - reference) / abs(reference)
            )
            for cells in CELLS
        ]
        rows.append({"p": p, "law": 2 * p + 2, "errors": errors, "orders": orders(errors)})
    record["uniform_slab"] = {"contrast": strong, "rows": rows}

    reference = exact(k, thickness, graded)
    rows = []
    for p, r in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (2, 2)):
        errors = [
            float(abs(solve(k, thickness, cells, p, r, graded) - reference) / abs(reference))
            for cells in CELLS
        ]
        rows.append(
            {"p": p, "r": r, "law": min(2 * p + 2, 2 * r + 2), "errors": errors, "orders": orders(errors)}
        )
    record["graded_medium"] = {"profile": "0.2 + 0.15 sin(2 pi x / D + 0.4) + 0.1 cos(5 x)", "rows": rows}

    out = Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(record, indent=2) + "\n")

    print(f"reference check: {record['reference_check']['difference']:.2e}")
    for row in constants:
        finest = row["error_over_kd_power"][-1]
        print(f"p = {row['p']}: predicted {row['predicted']: .6e}, finest grid {finest: .6e}")
    for row in record["uniform_slab"]["rows"]:
        print(f"uniform slab, p = {row['p']}: finest order {row['orders'][-1]:.2f} (law {row['law']})")
    for row in rows:
        print(
            f"graded, p = {row['p']}, r = {row['r']}: finest order {row['orders'][-1]:.2f} (law {row['law']})"
        )
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
