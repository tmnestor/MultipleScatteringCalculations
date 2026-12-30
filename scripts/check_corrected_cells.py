#!/usr/bin/env python3
"""The three steps on which the proof of order for cells with neighbour correction rests, each checked by itself.

The scheme with the correction is the exact equation with F + M in the place of the contrast (the Error paper, app:proof). Its order is 4
for constant cells and 6 for linear ones if the contrast is smooth and the following hold.

    lemma      What the cells lose of a smooth field g repeats from cell to cell with no mean. The field K(1 - P)g that it radiates is of
               the size of the loss, h (constant cells) or h^2 (linear ones), but its projection on the cells' polynomials is only h^2 or h^3.
               Checked by cutting each cell into 2^3 or 3^3 smaller ones, on which K is exact.
    stability  The static operator 1 + Gamma (F + M) has an inverse bounded for all small cells if, at each point of the body, with s the
               relative contrast C0^-1 dC and g_j = C0^1/2 Gamma(e_j) C0^1/2,
                   constant cells:  1 + s + (1/3) sum_{j in J} (s + s g_j s) >= c > 0  for every set J of axes;     (condition 0)
                   linear cells:    1 + (11/10) s >= c > 0.                                                         (condition 1)
               The left-hand sides are given for the bodies of the measurements. On cubes of cells of one soft material the condition is
               set beside the least eigenvalue of 1 + s + M and the norm of the inverse, with and without the correction.
    position   The proof puts an integral for a sum over cells. For a body with two continuous derivatives that leaves a part that depends on
               where the grid lies. For the irregular body, at first order in the contrast, the signed error is averaged over the 8 grids that
               differ by half a cell on each axis: the order of the mean, and the scatter about it.

Run:  OMP_NUM_THREADS=8 python -u scripts/check_corrected_cells.py        (about two minutes)
Writes check_corrected_cells.json beside this script.
"""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import measure_neighbour_correction_irregular as irregular  # noqa: E402
from check_static_projector import REF, projector  # noqa: E402
from gate_sphere_cell_average_vs_mie import CONTRAST  # noqa: E402
from measure_corrected_constant_cells import RADIUS, Sphere  # noqa: E402

from cubic_scattering import MaterialContrast  # noqa: E402
from cubic_scattering.graded_voxel.basis import gram_test  # noqa: E402
from cubic_scattering.graded_voxel.cut_element import contrast_matrix  # noqa: E402
from cubic_scattering.graded_voxel.neighbour_correction import (  # noqa: E402
    LinearNeighbourCorrection,
    NeighbourCorrection,
    static_strain_along_axis,
)
from cubic_scattering.graded_voxel.site import cell_contrast_coefficients_all  # noqa: E402
from cubic_scattering.graded_voxel.solver import GradedVoxelResult, plane_wave_moments  # noqa: E402
from cubic_scattering.sphere_scattering import _plane_wave_strain_voigt  # noqa: E402
from cubic_scattering.sphere_scattering_fft import _build_grid_index_map  # noqa: E402

#: degree: the smaller cells along each side of a cell, and the cells across
LEMMA_GRIDS = {0: (2, (8, 16, 24, 32)), 1: (3, (8, 12, 16, 24))}
MU = REF.rho * REF.beta**2
LAM = REF.rho * REF.alpha**2 - 2.0 * MU
#: from the package's stress to the form m : e, and the square root of the background's energy
HALF = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
SOFT = (0.3, 0.5, 0.6, 0.8, 0.9, 0.95)  # shares taken from both moduli
CUBES = ((0, 4), (0, 6), (1, 3), (1, 4))  # degree, cells across
POSITION_GRIDS = {0: (12, 16, 20, 24, 32, 40), 1: (12, 16, 20, 24, 32, 40)}


def _root() -> NDArray:
    stiffness = contrast_matrix(MaterialContrast(LAM, MU, 0.0), 1.0)[3:, 3:].real
    values, vectors = np.linalg.eigh(HALF @ stiffness)
    return vectors @ np.diag(np.sqrt(values)) @ vectors.T


ROOT_C0 = _root()
INVERSE_ROOT = np.linalg.inv(ROOT_C0)
#: C0^1/2 Gamma(e_j) C0^1/2, three orthogonal projectors
PROJECTORS = [
    ROOT_C0 @ np.diag(d[3:]) @ np.linalg.inv(HALF) @ ROOT_C0 for d in static_strain_along_axis(REF)
]


def relative_contrast(dlam: float, dmu: float) -> NDArray:
    """C0^-1/2 dC C0^-1/2, whose eigenvalues are the ratios of the contrast to the background."""
    c = contrast_matrix(MaterialContrast(dlam, dmu, 0.0), 1.0)[3:, 3:].real
    return INVERSE_ROOT @ HALF @ c @ INVERSE_ROOT


def condition(s: NDArray, degree: int) -> float:
    """The least eigenvalue of the left-hand side of the condition, over the sets of axes."""
    if degree == 1:
        return (
            float(1.0 + 1.1 * np.linalg.eigvalsh(s)[0])
            if np.linalg.eigvalsh(s)[0] < 0
            else 1.0 + float(np.linalg.eigvalsh(s)[0])
        )
    return min(
        float(
            np.linalg.eigvalsh(
                np.eye(6) + s + sum(t * (s + s @ g @ s) for t, g in zip(picks, PROJECTORS, strict=True)) / 3
            )[0]
        )
        for picks in product((0, 1), repeat=3)
    )


def lemma() -> list[dict]:
    """The field that the loss of a smooth stress radiates, and what the cells see of it, by degree and grid; root mean squares."""
    rows: list[dict] = []
    omega = 2.0 * REF.beta / RADIUS
    rng = np.random.default_rng(2)
    amount, wave = rng.normal(size=9), rng.normal(size=3) / RADIUS
    amount[:3] *= omega / REF.beta  # a body force of the size that goes with the stresses
    for degree, (sub, grids) in LEMMA_GRIDS.items():
        before: dict = {}
        for n in grids:
            fine = Sphere(n * sub, omega, CONTRAST)
            coarse, at = np.divmod(fine.grid, sub)
            cells, index, count = np.unique(
                coarse @ np.array([4 * n * n, 2 * n, 1]), return_inverse=True, return_counts=True
            )
            whole = count == sub**3
            x, xi = fine.centres, (2 * at + 1) / sub - 1.0
            decay = np.exp(-((np.linalg.norm(x, axis=1) / (0.3 * RADIUS)) ** 2) + 1j * x @ wave)
            basis = [np.ones(len(x))] + (
                [xi[:, i] / np.sqrt(np.mean(xi[:, i] ** 2)) for i in range(3)] if degree else []
            )

            def coefficients(
                values: NDArray, basis: list = basis, index: NDArray = index, count: NDArray = count
            ) -> NDArray:
                """Of the orthonormal 1 and xi_i in each cell, (functions, cells, 9)."""
                out = np.zeros((len(basis), len(count), values.shape[1]), dtype=complex)
                for c, b in zip(out, basis, strict=True):
                    np.add.at(c, index, b[:, None] * values)
                return out / count[:, None]

            g = decay[:, None] * amount
            held = sum(b[:, None] * c[index] for b, c in zip(basis, coefficients(g), strict=True))
            strain = fine.scattered(np.where(whole[index][:, None], g - held, 0.0))[:, 3:]
            seen = coefficients(strain)[:, whole]
            row: dict = {
                "degree": degree,
                "n": n,
                "field": float(np.sqrt(np.sum(np.abs(strain) ** 2) / (n * sub) ** 3)),
                "seen": float(np.sqrt(np.sum(np.abs(seen) ** 2) / n**3)),
            }
            if before:
                row["orders"] = {
                    k: float(np.log(before[k] / row[k]) / np.log(n / before["n"]))
                    for k in ("field", "seen")
                }
            rows.append(row)
            before = row
    return rows


def bodies() -> list[dict]:
    """The conditions for the bodies on which the corrections were measured, at the points where they are least."""
    rows = []
    for multiple in (1.0, 8.0, 32.0, -7.0):  # one operator times a profile from 0 to 1
        values = [
            [
                condition(f * relative_contrast(multiple * CONTRAST.Dlambda, multiple * CONTRAST.Dmu), p)
                for f in np.linspace(0, 1, 21)
            ]
            for p in (0, 1)
        ]
        rows.append(
            {
                "body": "graded sphere",
                "multiple": multiple,
                "constant": min(values[0]),
                "linear": min(values[1]),
            }
        )
    axis = np.linspace(-0.95, 0.95, 24)
    points = irregular.A * np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    points = np.concatenate([points, irregular.A * np.array([b.centre for b in irregular.FIRST])])
    ref = irregular.PAPER_REF
    lam, mu = ref.rho * (ref.alpha**2 - 2 * ref.beta**2), ref.rho * ref.beta**2
    share = sum(np.outer(irregular.batch(b).batch(points), np.array(b.contrast)) for b in irregular.FIRST)
    for multiple in (1.0, 4.0):
        softest = np.argsort(share[:, :2].min(axis=1))[:200]
        values = [
            [
                condition(relative_contrast(multiple * a * lam, multiple * b * mu), p)
                for a, b, _ in share[softest]
            ]
            for p in (0, 1)
        ]
        rows.append(
            {
                "body": "irregular",
                "multiple": multiple,
                "constant": min(values[0]),
                "linear": min(values[1]),
            }
        )
    return rows


def corrected_form(degree: int, n: int, s: NDArray) -> NDArray:
    """s + M between orthonormal functions of the cells and of the energy, for a cube of one material."""
    grid = np.array(list(np.ndindex(n, n, n)))
    functions = 4 if degree else 1
    delta = np.zeros((n**3, 4, 9, 9))
    delta[:, 0, 3:, 3:] = np.linalg.inv(HALF) @ ROOT_C0 @ s @ ROOT_C0
    linear = LinearNeighbourCorrection(grid, delta, REF)
    constant = NeighbourCorrection(grid, delta[:, 0], REF)
    norm = np.sqrt(np.diag(gram_test(1.0))[:functions])[:, None]
    size = n**3 * functions * 6
    out = np.zeros((size, size))
    for column in range(size):
        unit = np.zeros(size)
        unit[column] = 1.0
        psi = np.zeros((n**3, functions, 9))
        psi[..., 3:] = unit.reshape(n**3, functions, 6) / norm @ INVERSE_ROOT
        source = psi @ delta[0, 0].T + (
            linear.source(psi) if degree else constant.source(psi[:, 0])[:, None]
        )
        out[:, column] = (source[..., 3:] @ HALF @ INVERSE_ROOT * norm).ravel()
    return out


def soft_cubes() -> list[dict]:
    rows = []
    for degree, n in CUBES:
        q = projector(n, degree)
        one = np.eye(len(q))
        for share in SOFT:
            s = relative_contrast(-share * LAM, -share * MU)
            form = corrected_form(degree, n, s)
            rows.append(
                {
                    "degree": degree, "n": n, "taken": share, "condition": condition(s, degree),
                    "least": float(np.linalg.eigvalsh(one + 0.5 * (form + form.T))[0]), "asymmetry": float(np.abs(form - form.T).max()),
                    "inverse": float(np.linalg.norm(np.linalg.inv(one + q @ form), 2)),
                    "inverse_without": float(np.linalg.norm(np.linalg.inv(one - share * q), 2)),
                }
            )  # fmt: skip
    return rows


def first_order(lobes: tuple, omega: float, n: int, degree: int) -> GradedVoxelResult:
    """The corrected cells at first order in the contrast: the incident wave for the state, and no solve."""
    ref, h = irregular.PAPER_REF, irregular.A / n
    grid, centres, h = _build_grid_index_map(
        irregular.A, n, lambda q: bool(np.linalg.norm(q) < irregular.A + np.sqrt(3.0) * h)
    )
    delta = np.sum(
        [
            cell_contrast_coefficients_all(
                irregular.batch(b), centres, h, irregular.material(b, ref), ref, omega, degree=degree
            )
            for b in lobes
        ],
        axis=0,
    )
    k = omega / ref.alpha
    amplitude = np.concatenate(
        [
            irregular.INCIDENT.astype(complex),
            _plane_wave_strain_voigt(irregular.INCIDENT, irregular.INCIDENT, k),
        ]
    )
    functions = 4 if degree else 1
    psi = np.zeros((len(centres), 4, 9), dtype=complex)
    moments = plane_wave_moments(centres, h, k * irregular.INCIDENT, amplitude, 4)[:, :functions]
    psi[:, :functions] = moments / np.diag(gram_test(h))[:functions, None]
    if degree:
        extra = LinearNeighbourCorrection(grid, delta, ref).source(psi)
    else:
        extra = NeighbourCorrection(grid, delta[:, 0], ref).source(psi[:, 0])[:, None]
    return GradedVoxelResult(centres, grid, h, omega, ref, delta, psi, degree, degree, extra)


def position() -> list[dict]:
    rows = []
    ref, base = irregular.PAPER_REF, irregular.weakened(irregular.FIRST, irregular.WEAK)
    for ka, degree in ((1.0, 0), (1.0, 1), (3.0, 1)):
        omega = ka * ref.beta / irregular.A
        size = np.linalg.norm(irregular.born(ref, base, omega, irregular.DIRECTIONS))
        some: list[dict] = []
        for n in POSITION_GRIDS[degree]:
            errors = []
            for signs in product((-1, 1), repeat=3):
                move = 0.5 / n * np.array(signs)
                lobes = tuple(b._replace(centre=tuple(np.array(b.centre) + move)) for b in base)
                error = irregular.amplitudes(first_order(lobes, omega, n, degree), irregular.DIRECTIONS)
                error = error - irregular.born(ref, lobes, omega, irregular.DIRECTIONS)
                for j, speed in enumerate((ref.alpha, ref.beta)):  # back to the origin of the body
                    k = omega / speed * irregular.DIRECTIONS - omega / ref.alpha * irregular.INCIDENT
                    error[:, j] *= np.exp(1j * irregular.A * k @ move)[:, None]
                errors.append(error)
            mean = np.mean(errors, axis=0)
            scatter = np.sqrt(np.mean([np.linalg.norm(e - mean) ** 2 for e in errors])) / size
            row = {"n": n, "mean": float(np.linalg.norm(mean) / size), "scatter": float(scatter)}
            if some:
                row["order"] = float(np.log(some[-1]["mean"] / row["mean"]) / np.log(n / some[-1]["n"]))
            some.append(row)
        rows.append({"k_S_a": ka, "degree": degree, "rows": some})
    return rows


def main() -> int:
    record: dict = {}
    for name, part in (
        ("lemma", lemma),
        ("bodies", bodies),
        ("soft_cubes", soft_cubes),
        ("position", position),
    ):
        record[name] = part()
        print(name)
        for row in record[name]:
            for line in row.get("rows", [row]):
                print(
                    "  ",
                    {
                        k: (f"{v:.3g}" if isinstance(v, float) else v)
                        for k, v in {**row, **line}.items()
                        if k != "rows"
                    },
                    flush=True,
                )
    Path(__file__).with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
