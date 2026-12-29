"""The scheme of cells that end at the surface, solved a second way: every coupling summed over one fine grid.

The question.  ``graded_voxel.cut_element`` splits its product in two: every part acts through its first moments, and
pairs within ``reach`` cells of one another are corrected with their exact shapes.  How far is its answer
from that of the same equations with every pair integrated over its exact shape?

The experiment.  The sharp sphere of ``measure_cut_element_sphere.py``.  Here the grid is refined s times and the
coupling of two parts is the sum over their sub-cells, each weighted by its volume fraction, done for all pairs by an
FFT over the fine grid.  The unknowns, the testing and the static self term stay those of the coarse cells.  The fine
grid has an error of its own, which falls as s**-2; it is removed by extrapolating the far field from the two finest s
of each case, and where a case has three, the two finest pairs show how well that works.

For each case ``check_cut_element_by_fine_grid.json`` stores, relative to the peak of the exact far field and as the
largest over the nine directions: ``difference``, between ``cut_element`` and the extrapolated field;
``extrapolation``, between the extrapolations from the two finest pairs, or null; and the error of each solution
against the exact one.

Run (about five minutes):  PYTHONPATH=. python -u scripts/check_cut_element_by_fine_grid.py
"""

import json
import sys
import time
from collections.abc import Callable
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.linalg import LinearOperator, gmres

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import measure_cut_cell_sphere as m  # noqa: E402

from cubic_scattering.graded_voxel import cut_cell as cc  # noqa: E402
from cubic_scattering.graded_voxel import fft  # noqa: E402
from cubic_scattering.graded_voxel.cut_element import (  # noqa: E402
    ElementSystem,
    contrast_matrix,
    element_far_field,
    sphere_elements,
)
from cubic_scattering.graded_voxel.kernel_fortran import apply_canonical_fortran  # noqa: E402

OUT = Path(__file__).with_suffix(".json")
#: (k_S a, multiple of the standard contrast, cells across, fine cells along a coarse cell side)
CASES = ((0.5, 8.0, 4, (4, 8, 16)), (0.5, 8.0, 8, (4, 8)), (2.0, 8.0, 8, (4, 8)))
#: the settings of the scheme that is checked
REACH, SUB = 2, 8
#: strain from stress in the Voigt pairs: a shear pair counts twice
SHEAR_TWICE = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


@lru_cache(maxsize=1)
def fine_kernel(n_fine: int, h: float, omega: float) -> tuple:
    """The transformed kernel between constant fine cells, its tables, and the side of the padded grid."""
    blocks = {k: b[:1, :1].copy() for k, b in fft.canonical_blocks(n_fine, h, omega, m.REF, 10, 4).items()}
    n_pad = fft.fast_odd_size(2 * n_fine - 1)
    n_eff = (n_pad + 1) // 2
    for key in fft._orbit_arrays(n_eff)[3]:
        blocks.setdefault(key, np.zeros((1, 1, 9, 9), complex))
    # the compiled product wants blocks of its usual shape
    padded = {k: np.pad(b, ((0, 3), (0, 9), (0, 0), (0, 0))) for k, b in blocks.items()}
    kernel = fft.canonical_transformed_kernel(padded, n_eff, 1, 1, np.complex128, None)
    tables = fft.fourier_symmetry_tables(n_eff, 1, 1, 10, 4)
    return kernel, tables, n_pad


def fine_product(n_fine: int, h: float, omega: float, idx: NDArray) -> Callable[[NDArray], NDArray]:
    """The coupling between the constant states of all the fine cells, as a function of their sources."""
    kernel, tables, n_pad = fine_kernel(n_fine, h, omega)
    at = tuple(idx.T)

    def product(source: NDArray) -> NDArray:
        grid = np.zeros((n_pad,) * 3 + (9,), complex)
        grid[at] = source
        spectrum = np.fft.fftn(grid, axes=(0, 1, 2)).reshape(-1, 9)
        out = apply_canonical_fortran(kernel, spectrum, tables).reshape((n_pad,) * 3 + (9,))
        return np.fft.ifftn(out, axes=(0, 1, 2))[at]

    return product


def fine_solution(ka: float, scale: float, n: int, s: int, directions: NDArray, rf: float) -> NDArray:
    """The far field of the coarse parts, their couplings summed over the fine grid."""
    omega = ka * m.REF.beta / m.RADIUS
    n_fine = n * s
    half = m.RADIUS / n_fine
    reach = m.RADIUS + np.sqrt(3.0) * half
    idx, centres, h = fft._build_grid_index_map(m.RADIUS, n_fine, lambda q: bool(np.linalg.norm(q) < reach))
    far = np.linalg.norm(np.abs(centres) + h, axis=1)
    near = np.linalg.norm(np.clip(np.abs(centres) - h, 0, None), axis=1)
    frac = np.where(far <= m.RADIUS, 1.0, 0.0)
    for i in np.where((far > m.RADIUS) & (near < m.RADIUS))[0]:
        frac[i] = m.fraction(centres[i], h)
    keep = frac > 0
    idx, centres, frac = idx[keep], centres[keep], frac[keep]
    volume = (2 * h) ** 3
    product = fine_product(n_fine, h, omega, idx)

    contrast = m.MaterialContrast(
        *(scale * v for v in (m.CONTRAST.Dlambda, m.CONTRAST.Dmu, m.CONTRAST.Drho))
    )
    d_l = contrast_matrix(contrast, omega)
    stiffness = cc.to_voigt(cc.isotropic_stiffness(contrast.Dlambda, contrast.Dmu))
    host = cc.isotropic_stiffness(m.REF.lam, m.REF.mu)
    cut = np.where(frac < 1)[0]
    operator = np.array(
        [
            SHEAR_TWICE[:, None] * cc.to_voigt(cc.oblique_operator(host, centres[i])) * SHEAR_TWICE
            for i in cut
        ]
    )
    weight = frac[cut] * (1 - frac[cut]) * volume
    local = weight[:, None, None] * np.einsum("nij,jk->nik", operator, stiffness)

    coarse = idx // s
    _, part = np.unique(coarse @ np.array([n * n, n, 1]), return_inverse=True)
    mass = np.bincount(part, frac * volume)
    root = np.sqrt(mass)[:, None]

    def gather(v: NDArray) -> NDArray:
        out = np.zeros((len(mass), 9), complex)
        np.add.at(out, part, v)
        return out

    def matvec(x: NDArray) -> NDArray:
        e = x.reshape(-1, 9) / root
        fine = e[part]
        y = -frac[:, None] * product(frac[:, None] * (fine @ d_l.T))
        y[cut, 3:] += np.einsum("nij,nj->ni", local, fine[cut, 3:])
        return ((mass[:, None] * e + gather(y)) / root).ravel()

    k_p = omega / m.REF.alpha
    amplitude = np.concatenate([m.K_HAT, m._plane_wave_strain_voigt(m.K_HAT, m.K_HAT, k_p)])
    incident = m.plane_wave_moments(centres, h, k_p * m.K_HAT, amplitude, 4)[:, 0]
    rhs = (gather(frac[:, None] * incident) / root).ravel()
    size = 9 * len(mass)
    x, info = gmres(
        LinearOperator((size, size), matvec=matvec, dtype=complex),
        rhs,
        rtol=1e-8,
        atol=0,
        restart=80,
        maxiter=3,
    )
    if info:
        raise RuntimeError(f"gmres did not converge: {info}")
    delta = np.zeros((len(frac), 4, 9, 9), complex)
    delta[:, 0] = frac[:, None, None] * d_l
    states = np.pad((x.reshape(-1, 9) / root)[part][:, None], ((0, 0), (0, 3), (0, 0)))
    res = m.GradedVoxelResult(centres, idx, h, omega, m.REF, delta, states, 0, 0)
    return sum(m.graded_far_field(res, directions, rf, m.K_HAT, m.K_HAT, "P"))


def main() -> None:
    """Every case, both ways; the fine solutions in order of their grid, so that a kernel is built once."""
    rf = 5e8 * m.RADIUS
    pts = m.obs_points(rf, m.THETA)
    fields = {}
    for ka, n_fine, scale, n in sorted((ka, n * s, scale, n) for ka, scale, n, subs in CASES for s in subs):
        start = time.perf_counter()
        fields[ka, scale, n, n_fine // n] = fine_solution(ka, scale, n, n_fine // n, pts / rf, rf)
        print(f"ka {ka:g} fine grid {n_fine} across {n}: {time.perf_counter() - start:.0f} s", flush=True)
    rows = []
    for ka, scale, n, subs in CASES:
        omega = ka * m.REF.beta / m.RADIUS
        exact = m.exact_field("s5", m.RADIUS, omega, scale, pts)
        peak = np.abs(exact).max()
        fine = [fields[ka, scale, n, s] for s in subs]
        limits = [b + (b - a) / 3.0 for a, b in pairwise(fine)]
        contrast = m.MaterialContrast(
            *(scale * v for v in (m.CONTRAST.Dlambda, m.CONTRAST.Dmu, m.CONTRAST.Drho))
        )
        system = ElementSystem(sphere_elements(m.RADIUS, n, SUB), omega, m.REF, 0, REACH)
        split = element_far_field(system.solve(contrast, m.K_HAT, m.K_HAT, "P"), pts / rf, rf)

        def size(v: NDArray, peak: float = peak) -> float:
            return float(np.abs(v).max() / peak)

        row = {
            "ka_s": ka,
            "contrast_scale": scale,
            "across": n,
            "fine_s": list(subs),
            "reach": REACH,
            "sub_cells": SUB,
            "difference": size(split - limits[-1]),
            "extrapolation": size(limits[-1] - limits[-2]) if len(limits) > 1 else None,
            "error_split": size(split - exact),
            "error_fine_grid": [size(v - exact) for v in fine],
            "error_limit": size(limits[-1] - exact),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    OUT.write_text(json.dumps({"rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
