#!/usr/bin/env python3
"""The size of the scheme's error in three dimensions, from the exact fields, at any contrast and frequency.

THE CLAIM. The error of the Galerkin scheme is, exactly (Appendix E of the Error paper, Eq. errorsplit),

    u_scheme - u = <chi, (D_h - D) psi> - <(1-P)(D_h chi), (1-P) psi> + <(F^T - D) chi, K (1 - F K)^-1 (F - D) psi>,

psi the exact state, chi the exact state for the wave sent in from the observer, D the contrast, P the cells' projection.
For cells of degree p = r = 0 or 1 its leading part is a local integral over the body:

  * the first two terms are products of what the cells lose of two smooth functions. In a cell of half-width h that is a
    sawtooth along each axis (p = 0), or the quadratics xi_i^2 - 1/3 and xi_i xi_j (p = 1), whose mean squares are known;
  * in the third, what is lost repeats from cell to cell with no mean, and K acts on it as the static operator -Gamma. The
    result repeats too and has the parity of the pattern, so its projection on the cells' polynomials is zero for p = 0 and
    1. F K then annihilates it, the inverse (1 - F K)^-1 acts as 1, and no power of the contrast beyond those in psi and
    chi remains. Gamma is met along the cube axes, and for xi_i xi_j on the lattice of the (i, j) plane.

With f D0 the contrast, a.D0.b = omega^2 drho u_a.u_b - e_a : dC : e_b, t = f dC : e, and psi_o the state for the wave sent in
from the observer (chi is psi_o with its strain reversed), for p = 0

    u_scheme - u = (h^2/3) sum_j int { - f d_j psi_o . D0 . d_j psi - d_j f d_j (psi_o . D0 . psi) + d_j t_o : Gamma(e_j) : d_j t } dV,

and for p = 1 the same with h^4/45 and second derivatives along each axis, plus h^4/9 and the mixed ones on each plane, Gamma
averaged over the plane's lattice with weights 1/(m n)^2. The products of first derivatives of f and of psi drop out of d d t,
and f out of the first integrand's outer factor, since the scheme holds the product of the two linear fits whole.

THE TEST. The graded sphere: core of a/2, smoothstep shell. The scheme's far field on several grids less the exact radial
solution, component by component, against the integral above. psi and psi_o are the exact fields inside the sphere, from the
radial equations, and not solutions of the scheme; the far field they give is checked against the exact one. No quantity is fitted. Contrasts: the standard one times 1, 8 and 32, and times -8, a body softer than its
surroundings.

Run:  python -u scripts/measure_error_from_fields.py [--ka=2] [--scale=1] [--p0=8,16,32] [--p1=4,8,12]
Writes measure_error_from_fields_ka<ka>_scale<scale>.json beside this script.
"""

import json
import sys
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from crosscheck_graded_sphere import smoothstep, spheroidal_matrix, toroidal_matrix  # noqa: E402
from gate_sphere_cell_average_vs_mie import CONTRAST, REF, obs_points  # noqa: E402
from measure_graded_voxel_resolution import exact_field  # noqa: E402
from pilot_graded_sphere_vs_exact import RADIUS  # noqa: E402

from cubic_scattering import MaterialContrast  # noqa: E402
from cubic_scattering.graded_voxel.farfield import graded_far_field  # noqa: E402
from cubic_scattering.graded_voxel.fft import solve_graded_sphere_fft  # noqa: E402
from cubic_scattering.graded_voxel.site import BatchProfile  # noqa: E402
from cubic_scattering.sphere_scattering import (  # noqa: E402
    _mie_pwave_fields,
    _mie_swave_fields,
    _spherical_h1_complex,
    _spherical_h1_deriv,
    _spherical_jn_complex,
    _spherical_jn_deriv,
)

CORE = 0.5 * RADIUS
THETA = np.array([0.2, 0.89, 1.91])
X = np.array([1.0, 0.0, 0.0])
FAR = 5e8 * RADIUS
MU = REF.rho * REF.beta**2
LAM = REF.rho * REF.alpha**2 - 2 * MU
PAIRS = ((0, 1), (0, 2), (1, 2))
N_MAX = 12  # the highest degree of the radial solutions
CHEBYSHEV = 28  # terms of the series that hold them on each side of the core's surface
STEP = 0.04  # m, of the differences


def _profile(points: NDArray) -> NDArray:
    x = np.clip((RADIUS - np.linalg.norm(points, axis=-1)) / (RADIUS - CORE), 0.0, 1.0)
    return x**3 * (10.0 - 15.0 * x + 6.0 * x**2)


profile = BatchProfile(_profile)


def profile_derivatives(points: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """The profile, its gradient (M, 3) and its second derivatives (M, 3, 3)."""
    width = RADIUS - CORE
    r = np.linalg.norm(points, axis=-1)
    x = np.clip((RADIUS - r) / width, 0.0, 1.0)
    f_r = -30.0 * x**2 * (1.0 - x) ** 2 / width
    f_rr = 60.0 * x * (1.0 - x) * (1.0 - 2.0 * x) / width**2
    n = points / r[:, None]
    nn = np.einsum("mi,mj->mij", n, n)
    second = f_rr[:, None, None] * nn + (f_r / r)[:, None, None] * (np.eye(3) - nn)
    return _profile(points), f_r[:, None] * n, second


def gamma(xi: NDArray) -> NDArray:
    """The static strain Green operator Gamma_abcd of the background in the direction xi."""
    n = xi / np.linalg.norm(xi)
    eye = np.eye(3)
    first = sum(
        np.einsum(s, eye, n, n) for s in ("ac,b,d->abcd", "ad,b,c->abcd", "bc,a,d->abcd", "bd,a,c->abcd")
    ) / (4 * MU)
    return first - (LAM + MU) / (MU * (LAM + 2 * MU)) * np.einsum("a,b,c,d->abcd", n, n, n, n)


@cache
def lattice_gamma(i: int, j: int, terms: int = 400) -> NDArray:
    """Gamma averaged over the harmonics of xi_i xi_j, whose energies are as 1/(m n)^2."""
    m = np.arange(1, terms + 1, dtype=float)
    w = 1.0 / np.multiply.outer(m, m) ** 2
    total = np.zeros((3, 3, 3, 3))
    ratio: dict[float, float] = {}
    for a in range(terms):  # only the direction matters: gather the weights by the angle
        for b in range(terms):
            if w[a, b] > 1e-9:
                key = round(np.arctan2(m[b], m[a]), 12)
                ratio[key] = ratio.get(key, 0.0) + w[a, b]
    for angle, weight in ratio.items():
        for sign in (1.0, -1.0):
            xi = np.zeros(3)
            xi[i], xi[j] = np.cos(angle), sign * np.sin(angle)
            total += 0.5 * weight * gamma(xi)
    return total / sum(ratio.values())


class Interior:
    """The exact field inside the graded sphere for a plane wave along d with displacement along pol, P or S.

    With c = r.d/|r|, s = r.pol/|r| and b = d x pol, the field is a sum over n of U Y r^ + V grad_s Y - W r^ x grad_s Z, where
    Y = P_n(c) for a P wave, and Y = P_n'(c) s and Z = P_n'(c) r^.b for an S wave. U, V and W solve the radial equations of
    ``crosscheck_graded_sphere``; in the core they are Bessel functions, and in the shell they are integrated and then held as
    Chebyshev series, one for each side of the core's surface.
    """

    def __init__(self, omega: float, contrast: MaterialContrast, wave: str) -> None:
        self.wave, self.omega = wave, omega
        k = omega / (REF.alpha if wave == "P" else REF.beta)
        nodes = np.cos(np.pi * (np.arange(CHEBYSHEV) + 0.5) / CHEBYSHEV)
        self.series = []
        for n in range(0 if wave == "P" else 1, N_MAX + 1):
            weight = (2 * n + 1) * 1j**n / (1j * k)
            if wave == "S":
                weight /= n * (n + 1)
            core, shell = _radial(
                n,
                omega,
                contrast,
                wave,
                0.5 * CORE * (nodes + 1),
                CORE + 0.5 * (RADIUS - CORE) * (nodes + 1),
            )
            fit = [
                np.polynomial.chebyshev.chebfit(nodes, weight * part.T, CHEBYSHEV - 1)
                for part in (core, shell)
            ]
            self.series.append((n, fit))

    def displacement(self, points: NDArray, in_core: bool, d: NDArray, pol: NDArray) -> NDArray:
        """u (M, 3) at the points, from the series of one side, which continues smoothly a little beyond it."""
        r = np.linalg.norm(points, axis=1)
        x = points / r[:, None]
        c = x @ d
        low, high = (0.0, CORE) if in_core else (CORE, RADIUS)
        at = 2 * (r - low) / (high - low) - 1
        s, b = x @ pol, np.cross(d, pol)
        z = x @ b
        out = np.zeros((len(r), 3), dtype=complex)
        for n, fit in self.series:
            u, v, w = np.polynomial.chebyshev.chebval(at, fit[0 if in_core else 1])
            leg = np.polynomial.legendre.Legendre.basis(n)
            p, p1, p2 = leg(c), leg.deriv(1)(c), leg.deriv(2)(c)
            dc = d - c[:, None] * x
            if self.wave == "P":
                out += (u * p)[:, None] * x + (v * p1)[:, None] * dc
            else:
                ds, dz = pol - s[:, None] * x, b - z[:, None] * x
                out += (u * p1 * s)[:, None] * x + v[:, None] * ((p2 * s)[:, None] * dc + p1[:, None] * ds)
                out -= w[:, None] * np.cross(x, (p2 * z)[:, None] * dc + p1[:, None] * dz)
        # the sum for a P wave has its displacement along d; pol is d or its reverse
        return out * (d @ pol) if self.wave == "P" else out


def _radial(n: int, omega: float, contrast: MaterialContrast, wave: str, core_r: NDArray, shell_r: NDArray) -> list[NDArray]:  # fmt: skip
    """(U, V, W) at the radii of the core and of the shell, for an incident wave of degree n and unit potential."""
    lam_c, mu_c, rho_c = LAM + contrast.Dlambda, MU + contrast.Dmu, REF.rho + contrast.Drho
    kp, ks = omega / REF.alpha, omega / REF.beta
    kpc, ksc = omega * np.sqrt(rho_c / (lam_c + 2 * mu_c)), omega * np.sqrt(rho_c / mu_c)
    shell = np.append(shell_r, RADIUS)
    order = np.argsort(shell)

    def medium(r: float) -> tuple[float, float, float]:
        g = smoothstep((RADIUS - r) / (RADIUS - CORE))
        return LAM + contrast.Dlambda * g, MU + contrast.Dmu * g, REF.rho + contrast.Drho * g

    def march(matrix: Callable, y0: NDArray, scale: NDArray) -> NDArray:
        size = np.abs(y0 * scale).max()
        sol = solve_ivp(lambda r, y: scale * (matrix(r) @ (y / scale)), (CORE, RADIUS), y0 * scale / size, method="DOP853",
                        rtol=1e-13, atol=1e-15, max_step=0.1, t_eval=shell[order])  # fmt: skip
        out = np.empty_like(sol.y)
        out[:, order] = sol.y * size / scale[:, None]
        return out

    def sph(r: float) -> NDArray:
        lam, mu, rho = medium(r)
        full = spheroidal_matrix(r, n, omega, lam, mu, rho)
        return full if n else full[np.ix_([0, 2], [0, 2])]

    keep = [0, 1, 2, 3] if n else [0, 2]
    scale = np.array([1.0, 1.0, RADIUS / MU, RADIUS / MU])[keep]
    kinds = [
        (_mie_pwave_fields, (kpc, kp), (lam_c, mu_c), (LAM, MU)),
        (_mie_swave_fields, (ksc, ks), (mu_c,), (MU,)),
    ][: 2 if n else 1]
    inner_core = [
        np.real(np.array([fn(n, k[0], r, *m, "j") for r in core_r]))[:, :2].T for fn, k, m, _ in kinds
    ]
    inner = [
        march(sph, np.real(np.array(fn(n, k[0], CORE, *m, "j")))[keep], scale) for fn, k, m, _ in kinds
    ]
    outer = [np.array(fn(n, k[1], RADIUS, *m, "h1"))[keep] for fn, k, _, m in kinds]
    which = kinds[0 if wave == "P" else 1]
    arriving = np.array(which[0](n, which[1][1], RADIUS, *which[3], "j"))[keep]
    lhs = np.column_stack(outer + [-y[:, -1] for y in inner]) * scale[:, None]
    amount = np.linalg.solve(lhs, -arriving * scale)[len(kinds) :]
    out = [np.zeros((3, len(core_r)), dtype=complex), np.zeros((3, len(shell_r)), dtype=complex)]
    for a, yc, ys in zip(amount, inner_core, inner, strict=True):
        out[0][:2] += a * yc
        out[1][: len(keep) // 2] += a * ys[: len(keep) // 2, :-1]
    if wave == "S":
        # the toroidal part arrives as (2n+1) i^n j_n / (n(n+1)), i k times the weight of the spheroidal part
        def tor(r: float) -> NDArray:
            _, mu, rho = medium(r)
            return toroidal_matrix(r, n, omega, mu, rho)

        def pair(fn: Callable, dfn: Callable, k: float, r: float, mu: float) -> NDArray:
            return np.array([fn(n, k * r), mu * (k * dfn(n, k * r) - fn(n, k * r) / r)])

        regular = (_spherical_jn_complex, _spherical_jn_deriv)
        ys = march(tor, np.real(pair(*regular, ksc, CORE, mu_c)), np.array([1.0, RADIUS / MU]))
        lhs = np.column_stack(
            [pair(_spherical_h1_complex, _spherical_h1_deriv, ks, RADIUS, MU), -ys[:, -1]]
        )
        a = np.linalg.solve(lhs, -pair(*regular, ks, RADIUS, MU))[1] * 1j * ks
        out[0][2] = a * np.array([_spherical_jn_complex(n, ksc * r) for r in core_r])
        out[1][2] = a * ys[0, :-1]
    return out


def quadrature(radial: int = 14, polar: int = 14) -> tuple[NDArray, NDArray, int]:
    """Points and weights on the ball, by Gauss rules in radius on each side of the core's surface; the first ``m`` are in the core."""
    x, w = leggauss(radial)
    r = np.concatenate([0.5 * CORE * (x + 1), CORE + 0.5 * (RADIUS - CORE) * (x + 1)])
    wr = np.concatenate([0.5 * CORE * w, 0.5 * (RADIUS - CORE) * w]) * r**2
    c, wc = leggauss(polar)
    phi = (
        np.pi * (np.arange(polar) + 0.5) / polar
    )  # half the circle: all is even about the plane of scattering
    s = np.sqrt(1 - c**2)
    unit = np.stack(
        [np.outer(c, np.ones_like(phi)), np.outer(s, np.cos(phi)), np.outer(s, np.sin(phi))], -1
    ).reshape(-1, 3)
    wu = np.repeat(wc, polar) * 2 * np.pi / polar
    return np.einsum("r,ui->rui", r, unit).reshape(-1, 3), np.outer(wr, wu).ravel(), radial * len(unit)


class Fields:
    """The exact state and its first and second derivatives at the points of the quadrature.

    The derivatives of the displacement, to the third, are central differences on a lattice of 5 x 5 x 5 points STEP apart.
    """

    def __init__(self, interior: Interior, d: NDArray, pol: NDArray) -> None:
        self.points, self.weights, split = quadrature()
        steps = np.arange(-2.0, 3.0)
        # rows[k] differentiates k times on the five points
        rows = (
            np.linalg.inv(np.vander(steps, 5, increasing=True))
            * np.array([1.0, 1.0, 2.0, 6.0, 24.0])[:, None]
        )
        rows = rows / STEP ** np.arange(5.0)[:, None]
        lattice = STEP * np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), -1).reshape(-1, 3)
        wanted = [(i, j, k) for i in range(4) for j in range(4 - i) for k in range(4 - i - j)]
        stencil = np.array(
            [np.einsum("i,j,k->ijk", rows[a], rows[b], rows[c]).ravel() for a, b, c in wanted]
        )
        got = np.empty((len(self.points), len(wanted), 3), dtype=complex)
        for part, in_core in ((slice(0, split), True), (slice(split, None), False)):
            base = self.points[part]
            near = (base[:, None] + lattice[None]).reshape(-1, 3)
            values = interior.displacement(near, in_core, d, pol).reshape(len(base), len(lattice), 3)
            got[part] = np.einsum("ws,msc->mwc", stencil, values)

        def derivative(*axes: int) -> NDArray:
            return got[:, wanted.index((axes.count(0), axes.count(1), axes.count(2)))]

        def strain(*axes: int) -> NDArray:
            g = np.stack([derivative(*axes, a) for a in range(3)], 1)  # d_a u_b
            return 0.5 * (g + np.swapaxes(g, 1, 2))

        three = range(3)
        self.u, self.e = derivative(), strain()
        self.du, self.de = (
            np.stack([derivative(i) for i in three], 1),
            np.stack([strain(i) for i in three], 1),
        )
        self.ddu = np.stack([np.stack([derivative(i, j) for j in three], 1) for i in three], 1)
        self.dde = np.stack([np.stack([strain(i, j) for j in three], 1) for i in three], 1)


def leading_errors(
    inc: Fields, out: Fields, contrast: MaterialContrast, omega: float
) -> dict[str, complex]:
    """The integral of the claim without its power of h: for p = 0 the coefficient of h^2, for p = 1 of h^4.

    ``field`` is the scattered amplitude itself, int f psi_o^0 . D0 . psi, which needs the incident outgoing wave and
    is left to the caller; ``loss`` holds the first two terms and ``local`` the third.
    """
    f, df, ddf = profile_derivatives(inc.points)
    w = inc.weights
    eye = np.eye(3)

    def stress(e: NDArray) -> NDArray:
        return (
            contrast.Dlambda * np.trace(e, axis1=-2, axis2=-1)[..., None, None] * eye + 2 * contrast.Dmu * e
        )

    def pair(ua: NDArray, ea: NDArray, ub: NDArray, eb: NDArray) -> NDArray:
        return omega**2 * contrast.Drho * np.sum(ua * ub, -1) - np.sum(ea * stress(eb), (-2, -1))

    def total(q: NDArray) -> complex:
        return complex(w @ q)

    si, so = stress(inc.e), stress(out.e)
    dsi, dso = stress(inc.de), stress(out.de)
    ddsi, ddso = stress(inc.dde), stress(out.dde)
    here = pair(out.u, out.e, inc.u, inc.e)
    result = {"loss0": 0j, "local0": 0j, "loss1": 0j, "local1": 0j}

    def slope(j: int) -> tuple[NDArray, NDArray, NDArray]:
        d_pair = pair(out.du[:, j], out.de[:, j], inc.u, inc.e) + pair(
            out.u, out.e, inc.du[:, j], inc.de[:, j]
        )
        ti = df[:, j, None, None] * si + f[:, None, None] * dsi[:, j]
        to = df[:, j, None, None] * so + f[:, None, None] * dso[:, j]
        return d_pair, ti, to

    for j in range(3):
        d_pair, ti, to = slope(j)
        result["loss0"] -= total(
            f * pair(out.du[:, j], out.de[:, j], inc.du[:, j], inc.de[:, j]) + df[:, j] * d_pair
        )
        result["local0"] += total(np.sum(to * np.einsum("abcd,mcd->mab", gamma(eye[j]), ti), (-2, -1)))

    def curvature(i: int, j: int) -> tuple[NDArray, NDArray, NDArray]:
        """What the two losses multiply for the pattern (i, j), and the second derivatives of f times the two stresses."""
        dd_pair = (
            pair(out.ddu[:, i, j], out.dde[:, i, j], inc.u, inc.e)
            + pair(out.u, out.e, inc.ddu[:, i, j], inc.dde[:, i, j])
            + pair(out.du[:, i], out.de[:, i], inc.du[:, j], inc.de[:, j])
            + pair(out.du[:, j], out.de[:, j], inc.du[:, i], inc.de[:, i])
        )

        def second(s: NDArray, ds: NDArray, dds: NDArray) -> NDArray:
            return (
                ddf[:, i, j, None, None] * s
                + df[:, i, None, None] * ds[:, j]
                + df[:, j, None, None] * ds[:, i]
                + f[:, None, None] * dds[:, i, j]
            )

        # (1-P)(D_h chi) (1-P) psi with D_h the linear fit of the medium: its curvature leaves out f''
        held = (
            f * pair(out.ddu[:, i, j], out.dde[:, i, j], inc.ddu[:, i, j], inc.dde[:, i, j])
            + df[:, i] * pair(out.du[:, j], out.de[:, j], inc.ddu[:, i, j], inc.dde[:, i, j])
            + df[:, j] * pair(out.du[:, i], out.de[:, i], inc.ddu[:, i, j], inc.dde[:, i, j])
        )
        # the scheme keeps the product of the two linear fits whole, so on the side of psi the products of slopes are not lost
        lost = ddf[:, i, j, None, None] * si + f[:, None, None] * ddsi[:, i, j]
        return ddf[:, i, j] * dd_pair + held, lost, second(so, dso, ddso)

    for i in range(3):
        loss, ti, to = curvature(i, i)
        result["loss1"] -= total(loss) / 45.0
        result["local1"] += (
            total(np.sum(to * np.einsum("abcd,mcd->mab", gamma(eye[i]), ti), (-2, -1))) / 45.0
        )
    for i, j in PAIRS:
        loss, ti, to = curvature(i, j)
        result["loss1"] -= total(loss) / 9.0
        result["local1"] += (
            total(np.sum(to * np.einsum("abcd,mcd->mab", lattice_gamma(i, j), ti), (-2, -1))) / 9.0
        )
    result["loss0"] /= 3.0
    result["local0"] /= 3.0
    return result


def main() -> int:
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    ka, scale = float(opts.get("ka", 2)), float(opts.get("scale", 1))
    grids = {
        p: [int(v) for v in opts.get(f"p{p}", d).split(",")] for p, d in ((0, "8,16,32"), (1, "4,8,12"))
    }
    omega = ka * REF.beta / RADIUS
    contrast = MaterialContrast(scale * CONTRAST.Dlambda, scale * CONTRAST.Dmu, scale * CONTRAST.Drho)
    pts = obs_points(FAR, THETA)
    dirs = pts / FAR
    tangents = np.stack([-dirs[:, 1], dirs[:, 0], np.zeros(len(dirs))], 1)
    t0 = time.perf_counter()

    def amplitudes(field: NDArray) -> NDArray:
        """The P and SV amplitudes at each angle, without the spreading and the phase of the far field."""
        p = np.einsum("oi,oi->o", field, dirs) * 4 * np.pi * REF.rho * REF.alpha**2 * FAR
        s = np.einsum("oi,oi->o", field, tangents) * 4 * np.pi * REF.rho * REF.beta**2 * FAR
        return np.stack([p, s])

    def unphase(a: NDArray) -> NDArray:
        return a * np.exp(-1j * omega * FAR / np.array([REF.alpha, REF.beta]))[:, None]

    exact = unphase(amplitudes(exact_field("s5", CORE, omega, scale, pts)))
    small = 1e-3
    born = (
        unphase(
            amplitudes(
                exact_field("s5", CORE, omega, small, pts) - exact_field("s5", CORE, omega, -small, pts)
            )
        )
        * scale
        / (2 * small)
    )
    result: dict = {
        "ka_s": ka, "scale": scale, "theta": THETA.tolist(),
        "nonlinear_fraction": float(np.abs(exact - born).max() / np.abs(exact).max()), "scheme": [], "predicted": [],
    }  # fmt: skip
    interior = {wave: Interior(omega, contrast, wave) for wave in "PS"}
    inc = Fields(interior["P"], X, X)
    check = 0.0
    predicted = np.zeros((2, 2, len(THETA)), dtype=complex)  # (p, wave, angle)
    for w, wave in enumerate("PS"):
        for o, (d, t) in enumerate(zip(dirs, tangents, strict=True)):
            pol = d if wave == "P" else t
            out = Fields(interior[wave], -d, pol)
            # the scattered amplitude from the fields: int f psi_o^0 . D0 . psi, psi_o^0 the plane wave sent in
            kv = -omega / (REF.alpha if wave == "P" else REF.beta) * d
            phase = np.exp(1j * inc.points @ kv)
            e0 = 0.5j * (np.outer(kv, pol) + np.outer(pol, kv))
            si = (
                contrast.Dlambda * np.trace(inc.e, axis1=1, axis2=2)[:, None, None] * np.eye(3)
                + 2 * contrast.Dmu * inc.e
            )
            density = omega**2 * contrast.Drho * inc.u @ pol - np.einsum("ab,mab->m", e0, si)
            amplitude = complex(inc.weights @ (_profile(inc.points) * phase * density))
            check = max(check, abs(amplitude - exact[w, o]) / np.abs(exact).max())
            c = leading_errors(inc, out, contrast, omega)
            predicted[:, w, o] = c["loss0"] + c["local0"], c["loss1"] + c["local1"]
            parts = {k: [v.real, v.imag] for k, v in c.items()}
            result["predicted"].append({"wave": wave, "theta": float(THETA[o]), **parts})
    result["amplitude_check"] = check
    print(f"k_S a = {ka:g}, contrast x {scale:g}, nonlinear fraction {result['nonlinear_fraction']:.3f}; amplitude from the fields within {check:.1e} of the far field; {time.perf_counter() - t0:.0f} s")  # fmt: skip
    for p, ns in grids.items():
        for n in ns:
            res = solve_graded_sphere_fft(
                omega, RADIUS, REF, contrast, n, profile, X, X, "P", p=p, r=p, gmres_tol=1e-11
            )
            err = unphase(amplitudes(sum(graded_far_field(res, dirs, FAR, X, X, "P")))) - exact
            scaled = err / res.h ** (2 * p + 2)
            ratio = np.sum(scaled * predicted[p].conj(), 1) / np.sum(np.abs(predicted[p]) ** 2, 1)
            miss = np.abs(scaled - predicted[p]).max() / np.abs(predicted[p]).max()
            result["scheme"].append({
                "p": p, "n": n, "relative_error": float(np.abs(err).max() / np.abs(exact).max()),
                "error_over_predicted_P": [ratio[0].real, ratio[0].imag], "error_over_predicted_S": [ratio[1].real, ratio[1].imag],
                "largest_miss": float(miss),
                "error": [[[z.real, z.imag] for z in row] for row in err / np.abs(exact).max()],
            })  # fmt: skip
            print(f"  p = {p}, {n:3d} across: error {np.abs(err).max() / np.abs(exact).max():.2e}; error / predicted, P {ratio[0]:.4f}, SV {ratio[1]:.4f}; largest miss {miss:.4f}", flush=True)  # fmt: skip
    name = f"measure_error_from_fields_ka{ka:g}_scale{scale:g}.json"
    (Path(__file__).resolve().parent / name).write_text(json.dumps(result, indent=1) + "\n")
    print(f"  {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
