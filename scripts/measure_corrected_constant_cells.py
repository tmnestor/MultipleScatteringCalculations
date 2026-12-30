#!/usr/bin/env python3
"""Constant cells with their own leading error taken out: fourth order from differences between neighbours.

THE IDEA. The leading error of constant cells in a smooth body is a local integral over the two exact fields (Eq. size0 of the Error
paper's Appendix E, tested by ``measure_error_from_fields.py``),

    u_scheme - u = -(h^2/3) sum_j int { f d_j chi . D0 . d_j psi + d_j f d_j (chi . D0 . psi) + d_j (f D0 chi) . G_j . d_j (f D0 psi) } dV,

chi the field of the wave sent in from the observer, with its strain reversed, and G_j = Gamma(e_j). The scheme's own fields are right to second
order, and so are their differences between neighbouring cells. On those the integral is chi^T M psi, M a matrix that joins each cell to its six
neighbours. With s' and s the values on the two sides of a face and [s] = s' - s, M adds to the source of the one side, and takes from that of the other,

    (1/12) { mean(f) D0 [psi] + [f] D0 psi + f D0 G_j [f D0 psi] },                                            (face)

psi and f in the last two factors those of the side in question. The error is -chi^T M psi, to fourth order. Three ways to use it:

  adjoint    solve for psi and for each observer's chi, and add chi^T M psi: one more solve for each observer and type of wave;
  deferred   chi^T M psi is what the source M psi radiates in the presence of the body: one more solve for all observers together;
  built in   the contrast F of the scheme is replaced by F + M before the solve: no further solve.

The first two are the same number by reciprocity, which checks M and the solver. The third differs from them at fourth order.

THE TEST. The five cases of ``measure_error_from_fields.py``: the graded sphere, core a/2, P in, P and SV out at three angles. The reference is the
exact radial solution. Recorded for each grid: the largest error over the six amplitudes, relative to the largest amplitude, of the plain scheme and
of the corrected ones; and the products with the kernel that each took. With --sharp the body is a uniform sphere whose cut cells hold their
share of its volume. The derivation does not cover that case, and it is run to see what the correction does there.

Run:  python -u scripts/measure_corrected_constant_cells.py [--ka=2] [--scale=1] [--grids=8,12,16,24,32] [--sharp]
Writes measure_corrected_constant_cells_ka<ka>_scale<scale>[_sharp].json beside this script.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy.sparse.linalg import LinearOperator, gmres

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from gate_sphere_cell_average_vs_mie import CONTRAST, REF, obs_points  # noqa: E402
from measure_error_from_fields import CORE, FAR, THETA, _profile  # noqa: E402
from measure_graded_voxel_resolution import exact_field  # noqa: E402
from measure_t2_factor_dynamic import local_strain, strain_to_voigt  # noqa: E402
from pilot_graded_sphere_vs_exact import RADIUS  # noqa: E402

from cubic_scattering import MaterialContrast  # noqa: E402
from cubic_scattering.graded_voxel.basis import gram_test  # noqa: E402
from cubic_scattering.graded_voxel.fft import canonical_blocks, transformed_kernel  # noqa: E402
from cubic_scattering.graded_voxel.site import contrast_operator  # noqa: E402
from cubic_scattering.graded_voxel.solver import field_sizes, plane_wave_moments  # noqa: E402
from cubic_scattering.sphere_scattering import _plane_wave_strain_voigt  # noqa: E402
from cubic_scattering.sphere_scattering_fft import _build_grid_index_map  # noqa: E402

X = np.array([1.0, 0.0, 0.0])
#: chi . s = chi^T W s: the package's shear stresses are twice the tensor's
W = np.array([1.0] * 6 + [0.5] * 3)
#: from a wave to its adjoint: the strain changes sign
REVERSED = np.array([1.0] * 3 + [-1.0] * 6)


def local_operators() -> NDArray:
    """G_j (3, 9, 9): the static strain, with its sign changed, of a stress that varies along axis j; the package's entries."""
    pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    out = np.zeros((3, 9, 9))
    for j in range(3):
        for c, (a, b) in enumerate(pairs):
            tau = np.zeros((3, 3))
            tau[a, b] = tau[b, a] = 1.0 if a == b else 0.5
            out[j, 3:, 3 + c] = -np.real(strain_to_voigt(local_strain(j, tau)))
    return out


def profile_means(centres: NDArray, h: float) -> NDArray:
    """The mean of the graded profile over each cell, by a Gauss rule of 4 x 4 x 4 points."""
    x, w = leggauss(4)
    q = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
    return _profile(centres[:, None] + h * q[None]) @ (np.einsum("i,j,k->ijk", w, w, w).ravel() / 8.0)


def inside_fraction(centres: NDArray, h: float, columns: int = 64) -> NDArray:
    """The fraction of each cell inside the sphere: exact along one axis, a midpoint rule on the other two."""
    mid = (2 * np.arange(columns) + 1) / columns - 1
    a, b = np.meshgrid(mid, mid, indexing="ij")
    out = np.empty(len(centres))
    for i, c in enumerate(centres):
        half = np.sqrt(np.clip(RADIUS**2 - (c[0] + h * a) ** 2 - (c[1] + h * b) ** 2, 0.0, None))
        out[i] = np.clip(np.minimum(c[2] + h, half) - np.maximum(c[2] - h, -half), 0.0, None).mean() / (
            2 * h
        )
    return out


class Sphere:
    """Constant cells on the graded sphere at one grid and frequency: the kernel, the contrast and the solves."""

    def __init__(self, n: int, omega: float, contrast: MaterialContrast, sharp: bool = False) -> None:
        h = RADIUS / n
        self.grid, self.centres, self.h = _build_grid_index_map(
            RADIUS, n, lambda q: bool(np.linalg.norm(q) < RADIUS + np.sqrt(3.0) * h)
        )
        self.omega, self.npad, self.products = omega, 2 * n - 1, 0
        _, self.n_field, _, n_source = field_sizes(0, 0)
        kernel = transformed_kernel(
            canonical_blocks(n, self.h, omega, REF, n_source, self.n_field), n, 1, 1
        )
        self.m00 = gram_test(self.h, self.n_field)[0, 0]
        self.kernel = (
            np.ascontiguousarray(np.moveaxis(np.asarray(kernel).reshape(9, 9, -1), 2, 0)) / self.m00
        )
        self.f = inside_fraction(self.centres, self.h) if sharp else profile_means(self.centres, self.h)
        self.d0 = contrast_operator(contrast.Dlambda, contrast.Dmu, contrast.Drho, omega)
        self.g = local_operators()
        number = -np.ones((n + 1,) * 3, dtype=int)
        number[tuple(self.grid.T)] = np.arange(len(self.grid))
        self.faces = []
        for j in range(3):
            up = number[tuple((self.grid + np.eye(3, dtype=int)[j]).T)]
            low = np.flatnonzero(up >= 0)
            self.faces.append((low, up[low]))

    def scattered(self, source: NDArray) -> NDArray:
        """The cell means of the field that a source (N, 9), uniform in each cell, radiates: one product."""
        self.products += 1
        box = np.zeros((self.npad,) * 3 + (9,), dtype=complex)
        box[tuple(self.grid.T)] = source
        hat = np.fft.fftn(box, axes=(0, 1, 2)).reshape(-1, 9, 1)
        out = np.fft.ifftn((self.kernel @ hat).reshape(box.shape), axes=(0, 1, 2))
        return out[tuple(self.grid.T)]

    def plain(self, psi: NDArray) -> NDArray:
        """F psi, the source of the scheme."""
        return self.f[:, None] * (psi @ self.d0.T)

    def correction(self, psi: NDArray) -> NDArray:
        """M psi of (face)."""
        stress = psi @ self.d0.T
        source = self.f[:, None] * stress
        out = np.zeros_like(source)
        for (low, up), g in zip(self.faces, self.g, strict=True):
            f_low, f_up = self.f[low, None], self.f[up, None]
            smooth = 0.5 * (f_low + f_up) * (stress[up] - stress[low])
            local = (source[up] - source[low]) @ (self.d0 @ g).T
            np.add.at(out, up, smooth + (f_up - f_low) * stress[up] + f_up * local)
            np.add.at(out, low, -smooth - (f_up - f_low) * stress[low] - f_low * local)
        return out / 12.0

    def corrected(self, psi: NDArray) -> NDArray:
        return self.plain(psi) + self.correction(psi)

    def solve(self, contrast, right: NDArray, tol: float = 1e-10) -> NDArray:  # noqa: ANN001
        """psi = right + K contrast(psi)."""
        size = right.size
        op = LinearOperator(
            (size, size),
            dtype=complex,
            matvec=lambda x: x - self.scattered(contrast(x.reshape(-1, 9))).ravel(),
        )
        sol, info = gmres(op, right.ravel(), x0=right.ravel(), rtol=tol, atol=0.0, restart=200, maxiter=1)
        if info != 0:
            raise RuntimeError(
                f"Sphere.solve: GMRES did not reach {tol:g} in 200 products on {len(right)} cells"
            )
        return sol.reshape(-1, 9)

    def wave(self, k_hat: NDArray, pol: NDArray, wave: str) -> NDArray:
        """The cell means of a plane wave's state."""
        k = self.omega / (REF.alpha if wave == "P" else REF.beta)
        amp = np.concatenate([np.asarray(pol, dtype=complex), _plane_wave_strain_voigt(k_hat, pol, k)])
        return plane_wave_moments(self.centres, self.h, k * k_hat, amp, self.n_field)[:, 0] / self.m00

    def paired(self, chi: NDArray, source: NDArray) -> complex:
        return complex(np.sum(chi * W * source) * (2 * self.h) ** 3)


def exact_amplitudes(ka: float, scale: float, sharp: bool = False) -> tuple[NDArray, NDArray, NDArray]:
    """The exact P and SV amplitudes (2, angles) for a unit plane wave, the directions and the SV polarisations."""
    omega = ka * REF.beta / RADIUS
    pts = obs_points(FAR, THETA)
    dirs = pts / FAR
    tangents = np.stack([-dirs[:, 1], dirs[:, 0], np.zeros(len(dirs))], 1)
    u = exact_field("s5", RADIUS if sharp else CORE, omega, scale, pts) * 4 * np.pi * REF.rho * FAR
    both = np.stack([np.sum(u * dirs, 1) * REF.alpha**2, np.sum(u * tangents, 1) * REF.beta**2])
    return both * np.exp(-1j * omega * FAR / np.array([REF.alpha, REF.beta]))[:, None], dirs, tangents


def measure(
    n: int,
    ka: float,
    scale: float,
    exact: NDArray,
    dirs: NDArray,
    tangents: NDArray,
    adjoint: bool,
    sharp: bool = False,
) -> dict:
    contrast = MaterialContrast(scale * CONTRAST.Dlambda, scale * CONTRAST.Dmu, scale * CONTRAST.Drho)
    t0 = time.perf_counter()
    body = Sphere(n, ka * REF.beta / RADIUS, contrast, sharp)
    observers = [
        [body.wave(-d, d if w == "P" else t, w) for d, t in zip(dirs, tangents, strict=True)] for w in "PS"
    ]
    kernel_s = time.perf_counter() - t0
    peak = np.abs(exact).max()

    def readout(source: NDArray) -> NDArray:
        return np.array([[body.paired(o * REVERSED, source) for o in row] for row in observers])

    def error(amplitudes: NDArray) -> float:
        return float(np.abs(amplitudes - exact).max() / peak)

    row: dict = {"n": n, "cells": len(body.f), "kernel_s": kernel_s}
    incident = body.wave(X, X, "P")
    psi = body.solve(body.plain, incident)
    plain = readout(body.plain(psi))
    row["plain"], row["plain_products"] = error(plain), body.products
    body.products = 0
    lost = body.correction(psi)
    more = body.solve(body.plain, body.scattered(lost))
    deferred = plain + readout(lost + body.plain(more))
    row["deferred"], row["deferred_products"] = error(deferred), body.products
    if adjoint:
        chi = [[body.solve(body.plain, o) * REVERSED for o in r] for r in observers]
        by_adjoint = plain + np.array([[body.paired(c, lost) for c in r] for r in chi])
        row["adjoint"] = error(by_adjoint)
        row["adjoint_less_deferred"] = float(
            np.abs(by_adjoint - deferred).max() / np.abs(deferred - plain).max()
        )
    body.products = 0
    built = body.solve(body.corrected, incident)
    row["built_in"], row["built_in_products"] = error(readout(body.corrected(built))), body.products
    row["seconds"] = time.perf_counter() - t0
    return row


def main() -> int:
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    sharp = "--sharp" in sys.argv
    ka, scale = float(opts.get("ka", 2)), float(opts.get("scale", 1))
    grids = [int(v) for v in opts.get("grids", "8,12,16,24,32").split(",")]
    exact, dirs, tangents = exact_amplitudes(ka, scale, sharp)
    print(f"k_S a = {ka:g}, contrast x {scale:g}{', sharp sphere' if sharp else ''}")
    rows: list[dict] = []
    for i, n in enumerate(grids):
        row = measure(n, ka, scale, exact, dirs, tangents, adjoint=i == 0, sharp=sharp)
        text = []
        for key in ("plain", "deferred", "built_in"):
            order = f" ({np.log(rows[-1][key] / row[key]) / np.log(n / rows[-1]['n']):.2f})" if rows else ""
            text.append(f"{key} {row[key]:.2e}{order} [{row[key + '_products']}]")
        note = f"; adjoint - deferred {row['adjoint_less_deferred']:.0e}" if "adjoint" in row else ""
        print(f"  {n:3d} across: " + ", ".join(text) + f"{note}; {row['seconds']:.0f} s", flush=True)
        rows.append(row)
    out = (
        Path(__file__).resolve().parent
        / f"measure_corrected_constant_cells_ka{ka:g}_scale{scale:g}{'_sharp' if sharp else ''}.json"
    )
    out.write_text(
        json.dumps(
            {"ka_s": ka, "scale": scale, "sharp": sharp, "theta": THETA.tolist(), "rows": rows}, indent=1
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
