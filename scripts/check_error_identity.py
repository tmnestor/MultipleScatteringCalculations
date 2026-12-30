#!/usr/bin/env python3
"""The error of the polynomial Galerkin cell as an exact identity, tested on an elastic layer of strong contrast.

Write the integral equation as u = b + K f u, with f the contrast and K the background's operator, and the measured
response as R = <a, f u>, a the incident field of the reciprocal experiment (<,> without a conjugate). The scheme holds
the contrast projected to degree r in each cell, f_h, and the field projected to degree p, P u. It is the same equation
with f replaced by the operator F = f_h P. Hence, with nothing neglected,

    R_h - R = <v_h, (F - f) u>,     v_h = a + K^T F^T v_h,                                              (identity)

u the exact field and v_h the scheme's own adjoint field. With v = a + K^T f v the exact adjoint field it splits as

    R_h - R = <f_h - f, u v> - <f_h v, (1 - P) u> + <(F^T - f) v, K (1 - F K)^-1 (F - f) u>.                 (split)

The three terms are of order 2r + 2, 2p + 2 and 2 min(p, r) + 2 in the cell size d where f, u and v are smooth in the cells
and the scheme is stable. For the layer the leading term follows in closed form at any contrast. For r = p, with D the
contrasts of density and modulus, phi the profile, M0 the background's modulus and derivatives of order q = p + 1,

    R_h - R = -c_p d^(2p+2) { sum_i D_i int [((phi v_i)^(q) - phi^(q) v_i) u_i^(q) + phi^(q) (u_i v_i)^(q)] dx
              + (dM^2 / M0) int (phi v_e)^(q) [phi^(q) e + phi e^(q)] dx } + higher order,               (leading)

e and v_e the strains. The last line is the delta function in the kernel g'' = -k^2 g - delta / M0.

Checked here: the identity and the split, to round-off; the response against an integration of the wave equation that
shares nothing with the scheme; the orders for nine pairs (p, r); the leading term for r = p, at weak and strong contrasts,
stiffer and softer than the background.

Run:  python scripts/check_error_identity.py        (some seconds)
Writes check_error_identity.json beside this script.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial import legendre
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

TOP = 22  # the degree in each cell of the space that stands for all functions
K0, DEPTH, M0, RHO0 = 2.0, 1.0, 1.0, 1.0
OMEGA2 = K0**2 * M0 / RHO0
#: relative contrasts of density and modulus
CONTRASTS = {
    "weak": (0.01, 0.01),
    "strong, stiffer": (0.5, 2.0),
    "strong, softer": (0.5, -0.5),
}


def profile(x: NDArray) -> NDArray:
    return 0.6 + 0.4 * np.sin(2.3 * np.asarray(x) + 0.4)


GX, GW = legendre.leggauss(40)
#: orthonormal Legendre polynomials on (-1, 1) at the Gauss points, [degree, point]
POLY = legendre.legvander(GX, TOP).T * np.sqrt(np.arange(TOP + 1) + 0.5)[:, None]


class Grid:
    """The layer in n cells; every function by its orthonormal Legendre coefficients in each cell."""

    def __init__(self, n: int) -> None:
        self.n, self.d = n, DEPTH / n
        self.centres = (np.arange(n) + 0.5) * self.d
        self.x = self.centres[:, None] + 0.5 * self.d * GX
        self.basis = POLY * math.sqrt(2.0 / self.d)
        self.w = GW * self.d / 2.0
        self.size = n * (TOP + 1)

    def coefficients(self, values: NDArray) -> NDArray:
        return np.einsum("ap,ip,p->ia", self.basis, values, self.w).ravel()

    def times(self, values: NDArray) -> NDArray:
        """The matrix that multiplies by a function."""
        blocks = np.einsum("ap,bp,ip,p->iab", self.basis, self.basis, values, self.w)
        out = np.zeros((self.size, self.size), dtype=complex)
        for i, block in enumerate(blocks):
            s = slice(i * (TOP + 1), (i + 1) * (TOP + 1))
            out[s, s] = block
        return out

    def project(self, degree: int) -> NDArray:
        return np.diag(np.tile(np.arange(TOP + 1) <= degree, self.n).astype(float))

    def kernels(self) -> tuple[NDArray, NDArray]:
        """The matrices of g = i exp(i k |x - y|) / (2 M0 k) and of its derivative in x."""
        up = np.einsum("ap,p,p->a", self.basis, np.exp(1j * K0 * 0.5 * self.d * GX), self.w)
        down = np.einsum("ap,p,p->a", self.basis, np.exp(-1j * K0 * 0.5 * self.d * GX), self.w)
        # one cell with itself: the inner integral is split at the kink
        lower, upper = np.zeros((2, TOP + 1, TOP + 1), dtype=complex)
        for q, s in enumerate(GX):
            for store, a, b in ((lower, -1.0, s), (upper, s, 1.0)):
                t = 0.5 * (a + b) + 0.5 * (b - a) * GX
                poly = (
                    legendre.legvander(t, TOP).T
                    * np.sqrt((np.arange(TOP + 1) + 0.5) * 2.0 / self.d)[:, None]
                )
                inner = poly @ (
                    np.exp(1j * K0 * 0.5 * self.d * np.abs(s - t)) * GW * (b - a) / 2.0 * self.d / 2.0
                )
                store += self.w[q] * np.outer(self.basis[:, q], inner)
        g, dg = np.zeros((2, self.size, self.size), dtype=complex)
        front = 1j / (2.0 * M0 * K0)
        for i in range(self.n):
            for j in range(self.n):
                rows, cols = (slice(m * (TOP + 1), (m + 1) * (TOP + 1)) for m in (i, j))
                if i == j:
                    g[rows, cols] = front * (lower + upper)
                    dg[rows, cols] = front * 1j * K0 * (lower - upper)
                else:
                    phase = np.exp(1j * K0 * abs(self.centres[i] - self.centres[j]))
                    block = np.outer(up, down) if i > j else np.outer(down, up)
                    g[rows, cols] = front * phase * block
                    dg[rows, cols] = front * phase * block * 1j * K0 * (1 if i > j else -1)
        return g, dg


def exact_by_integration(drho: float, dm: float) -> complex:
    """The same response from (M u')' + omega^2 rho u = 0, integrated across the layer from the far side.

    The reflected wave r exp(-i k x) is what the sources of the contrast radiate upwards, i / (2 M0 k) R, for R defined
    with a = (exp(i k x), i k exp(i k x)) and the sign of the moment's radiation taken into a.
    """

    def rate(x: float, y: NDArray) -> list:
        u, traction = y
        return [traction / (M0 * (1.0 + dm * profile(x))), -OMEGA2 * RHO0 * (1.0 + drho * profile(x)) * u]

    end = np.exp(1j * K0 * DEPTH)
    out = solve_ivp(rate, (DEPTH, 0.0), [end, 1j * K0 * M0 * end], method="DOP853", rtol=1e-13, atol=1e-15)
    u, traction = out.y[:, -1]
    forward = 0.5 * (u + traction / (1j * K0 * M0))
    return complex(0.5 * (u - traction / (1j * K0 * M0)) / forward)


class Layer:
    """The exact equation on a grid, and the scheme of any pair of degrees beside it."""

    def __init__(self, n: int, drho: float, dm: float) -> None:
        self.grid = grid = Grid(n)
        self.strength = (OMEGA2 * RHO0 * drho, M0 * dm)
        g, dg = grid.kernels()
        self.k = np.block([[g, dg], [dg, -(K0**2) * g - np.eye(grid.size) / M0]])
        wave = np.exp(1j * K0 * grid.x)
        self.b = np.concatenate([grid.coefficients(wave), grid.coefficients(1j * K0 * wave)])
        # a source m (moment) at y radiates g'(x - y) m: upwards that is -i k g m, and d/dy exp(i k y) = +i k exp(i k y)
        self.a = np.concatenate([grid.coefficients(wave), grid.coefficients(-1j * K0 * wave)])
        self.f = self.contrast(grid.times(profile(grid.x)))
        self.one = np.eye(2 * grid.size)
        self.u = np.linalg.solve(self.one - self.k @ self.f, self.b)
        self.v = np.linalg.solve(self.one - self.k.T @ self.f.T, self.a)
        self.response = self.a @ self.f @ self.u

    def contrast(self, times_profile: NDArray) -> NDArray:
        zero = np.zeros_like(times_profile)
        return np.block(
            [[self.strength[0] * times_profile, zero], [zero, self.strength[1] * times_profile]]
        )

    def scheme(self, p: int, r: int) -> dict:
        grid = self.grid
        held = grid.coefficients(profile(grid.x)).reshape(grid.n, -1)[:, : r + 1]
        f_h = self.contrast(grid.times(held @ grid.basis[: r + 1]))
        project = np.kron(np.eye(2), grid.project(p))
        big_f = f_h @ project
        system = self.one - self.k @ big_f
        response = self.a @ big_f @ np.linalg.solve(system, self.b)
        lost_in, lost_out = (big_f - self.f) @ self.u, (big_f - self.f).T @ self.v
        v_h = np.linalg.solve(
            self.one - self.k.T @ big_f.T, self.a
        )  # the adjoint equation, not the transposed matrix
        parts = [
            self.v @ (f_h - self.f) @ self.u,
            -(self.v @ f_h @ (self.one - project) @ self.u),
            lost_out @ np.linalg.solve(system, self.k @ lost_in),
        ]
        return {
            "error": response - self.response,
            "identity": v_h @ lost_in,
            "parts": parts,
            "stability": float(np.linalg.norm(np.linalg.inv(system), 2)),
        }

    def leading(self, p: int) -> complex:
        """The closed-form leading error for r = p, from the exact fields."""
        q, grid = p + 1, self.grid
        half = grid.size
        nodes = grid.basis

        def values(c: NDArray) -> NDArray:
            return c.reshape(grid.n, -1) @ nodes

        def diff(fn: NDArray) -> NDArray:
            c = np.einsum("ap,ip,p->ia", POLY, fn, GW) * np.sqrt(np.arange(TOP + 1) + 0.5)
            return legendre.legval(GX, legendre.legder(c.T, q)) * (2.0 / grid.d) ** q

        phi = profile(grid.x).astype(complex)
        total = 0.0
        for i, strength in enumerate(self.strength):
            u, v = (values(s[i * half : (i + 1) * half]) for s in (self.u, self.v))
            density = (diff(phi * v) - diff(phi) * v) * diff(u) + diff(phi) * diff(u * v)
            total = total + strength * (density @ grid.w).sum()
        # u and v now hold the strains
        local = diff(phi * v) * (diff(phi) * u + phi * diff(u))
        total = total + self.strength[1] ** 2 / M0 * (local @ grid.w).sum()
        c_p = math.factorial(q) ** 2 / (math.factorial(2 * q) * math.factorial(2 * q + 1))
        return -c_p * grid.d ** (2 * q) * total


def main() -> int:
    record: dict = {"k": K0, "depth": DEPTH, "contrasts": {}}
    grids = (2, 4, 8, 16)
    for name, (drho, dm) in CONTRASTS.items():
        layers = {n: Layer(n, drho, dm) for n in grids}
        reflected = exact_by_integration(drho, dm)
        reference = abs(1j / (2.0 * M0 * K0) * layers[4].response - reflected) / abs(reflected)
        rows = []
        for p in range(3):
            for r in range(3):
                runs = [layers[n].scheme(p, r) for n in grids]
                error = [abs(s["error"]) / abs(layers[4].response) for s in runs]
                row = {
                    "p": p,
                    "r": r,
                    "relative_error": error,
                    "orders": [math.log2(x / y) for x, y in zip(error, error[1:], strict=False)],
                    "identity_off_by": max(
                        abs(s["identity"] - s["error"]) / abs(layers[4].response) for s in runs
                    ),
                    "split_off_by": max(
                        abs(sum(s["parts"]) - s["error"]) / abs(layers[4].response) for s in runs
                    ),
                    "stability": max(s["stability"] for s in runs),
                }
                if r == p:
                    row["error_over_leading"] = [
                        [z.real, z.imag] for z in (s["error"] / layers[n].leading(p) for n, s in zip(grids, runs, strict=True))
                    ]  # fmt: skip
                rows.append(row)
        record["contrasts"][name] = {
            "density": drho,
            "modulus": dm,
            "against_integration": reference,
            "rows": rows,
        }
        print(f"{name}: response against an integration of the wave equation {reference:.1e}")
        for row in rows:
            print(f"  p {row['p']} r {row['r']}: error at 16 cells {row['relative_error'][-1]:.1e}, orders "
                  + " ".join(f"{o:.2f}" for o in row["orders"])
                  + f"; identity {row['identity_off_by']:.0e}, split {row['split_off_by']:.0e}, |inverse| {row['stability']:.1f}"
                  + ("; error / leading " + " ".join(f"{x:.4f}{y:+.4f}i" for x, y in row["error_over_leading"])
                     if "error_over_leading" in row else ""))  # fmt: skip
    Path(__file__).with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
