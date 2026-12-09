"""A finite cluster of elastic spheres, solved by multiple scattering between their vector multipoles.

THE PROBLEM.  N spheres with centres x_i in a homogeneous background, an incident plane wave. About each
centre the field that excites the sphere is regular and the field it scatters is outgoing, both expanded in
the vector multipoles L, M, N of ``layer_kkr`` to order n_max:

    excitation of sphere i :  e_i = a_i + sum_{j != i} G(x_j - x_i) b_j ,
    scattered by sphere i  :  b_i = T_i e_i ,

with a_i the incident wave's regular coefficients about x_i (those about the origin times the phase
e^{i K k^.x_i}), T_i the sphere's Mie T-matrix (exact for any contrast: displacement and traction are
matched on its surface), and G(R) the re-expansion about the origin of an outgoing multipole centred at R
(``layer_kkr.vector_coupling`` fed with the structure constants of the single site R).

WHAT IS NEW HERE.  ``layer_kkr`` solves one sphere per site of an infinite planar lattice, by Bloch's
theorem. This module assembles and solves the system for a finite set of spheres that need not be alike,
and evaluates what they scatter: the field at points, and the far-field amplitudes

    u_sc(r) -> A_P(r^) e^{i k_P r} / r + A_S(r^) e^{i k_S r} / r ,   A_P along r^, A_S transverse.

THE CHECKS (``tests/test_sphere_cluster.py``): one sphere anywhere is the Mie field; at weak contrast the
coupling's share falls as the square of the contrast and what is left is the phased sum of single spheres;
the far-field form is the field at a great distance; a pair of unlike spheres is reciprocal, P to P and
P to S; and a pair conserves energy (the extinction read from the forward amplitude is the scattered
power), which a coupling of the wrong size would not.

The polar axis of the spherical harmonics is z, and the surface gradient is singular on it, so directions
of observation must not be +-z; an incident direction may be.
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from . import layer_kkr as lk
from .effective_contrasts import MaterialContrast, ReferenceMedium
from .special import spherical_jn

#: Orders beyond n_max carried when a pair's coupling is formed (see ``pair_block``).
DEFAULT_N_EXTRA = 12
#: The projection sphere of a pair's coupling, as a fraction of the distance between the centres.
PROJECTION_FRACTION = 0.25
#: ... and no larger than this in units of 1 / k_S, to stay clear of the zeros of j_n.
PROJECTION_KS_MAX = 1.5


def multipole_index(nmax: int) -> list[tuple[str, int, int]]:
    """The unknowns of one sphere, in order: L from n = 0, then M and N from n = 1, each m = -n..n."""
    return [(f, n, m) for f, (n, m) in lk.full_index(nmax)]


def tmatrix_block(
    omega: float, radius: float, ref: ReferenceMedium, contrast: MaterialContrast, nmax: int
) -> NDArray:
    """The Mie T-matrix of one sphere as a matrix on ``multipole_index(nmax)``: b = T e.

    Diagonal in (n, m) and independent of m; L and N of the same (n, m) are coupled, M stands alone.
    """
    tm = lk.sphere_tmatrix(omega, radius, ref, contrast, nmax)
    idx = multipole_index(nmax)
    pos = {k: i for i, k in enumerate(idx)}
    t = np.zeros((len(idx), len(idx)), dtype=complex)
    for f, n, m in idx:
        i = pos[f, n, m]
        tp, ts = tm[n]
        if f == "M":
            t[i, i] = ts
        elif f == "L":
            t[i, i] = tp[0, 0]
            if n >= 1:
                t[i, pos["N", n, m]] = tp[0, 1]
        else:
            t[i, i] = tp[1, 1]
            t[i, pos["L", n, m]] = tp[1, 0]
    return t


def pair_block(
    offset: NDArray, k_p: complex, k_s: complex, nmax: int, n_extra: int = DEFAULT_N_EXTRA
) -> NDArray:
    """G(R): outgoing multipoles centred at R = offset, re-expanded as regular multipoles about the origin.

    Column (F, n, m) holds the regular coefficients about the origin of the outgoing F_nm about R, both on
    ``multipole_index(nmax)``. The scalar translation is carried to n_max + n_extra before the toroidal
    and poloidal parts are projected on a sphere of radius rho0 about the origin; what the truncation
    leaves falls as (rho0 / |R|)^(n_max + n_extra), and rho0 is a quarter of |R| unless k_S |R| is large.

    Args:
        offset: The source's centre relative to the centre about which the field is re-expanded (m).
        k_p: P wavenumber.
        k_s: S wavenumber.
        nmax: Highest multipole order kept.
        n_extra: Orders beyond nmax carried in the scalar translation.

    Raises:
        ValueError: when the offset is zero (a sphere is not coupled to itself).
    """
    offset = np.asarray(offset, dtype=float)
    dist = float(np.linalg.norm(offset))
    if dist == 0.0:
        raise ValueError(
            "pair_block: the offset between the two centres is zero. A sphere is not coupled to itself: "
            "pass the position of the source sphere relative to the other, a nonzero vector in metres."
        )
    rho0 = min(PROJECTION_FRACTION * dist, PROJECTION_KS_MAX / abs(k_s))
    q = 2 * nmax + n_extra
    d_p = lk.single_site_constants(k_p, offset, q)
    d_s = lk.single_site_constants(k_s, offset, q)
    g0, _ = lk.vector_coupling(d_p, d_s, k_p, k_s, nmax, rho0=rho0, n_eval_extra=n_extra)
    idx = multipole_index(nmax)
    pos = {k: i for i, k in enumerate(idx)}
    g = np.zeros((len(idx), len(idx)), dtype=complex)
    for (tgt, src), v in g0.items():
        if tgt in pos and src in pos:
            g[pos[tgt], pos[src]] = v
    return g


class PairCoupler:
    """``pair_block`` for many offsets at one frequency: everything that does not depend on the offset,
    computed once.

    The mathematics is that of ``layer_kkr.vector_coupling`` (see its module's notes): L to L is the scalar
    translation; an outgoing M is a fixed combination of scalar multipoles times Cartesian vectors, and N
    its curl, so their fields near the origin follow from the scalar translation and are read off as
    regular M and N by projection on a sphere of radius rho0. Two things differ. The projection sphere is
    the same for every offset, so the Gaunt table, the quadrature and the regular functions on the sphere
    are built once; and only the targets up to n_max are projected, where ``vector_coupling`` projects
    every order it carries. ``tests/test_sphere_cluster.py`` holds the two to the same blocks.

    Args:
        k_p: P wavenumber.
        k_s: S wavenumber.
        nmax: Highest multipole order kept.
        min_distance: The least distance between two centres that will be asked for (m).
        n_extra: Orders beyond nmax carried in the scalar translation.
    """

    def __init__(
        self, k_p: complex, k_s: complex, nmax: int, min_distance: float, n_extra: int = DEFAULT_N_EXTRA
    ) -> None:
        self.k_p, self.k_s, self.nmax, self.min_distance = k_p, k_s, nmax, float(min_distance)
        self.rho0 = min(PROJECTION_FRACTION * self.min_distance, PROJECTION_KS_MAX / abs(k_s))
        self.n_eval = nmax + n_extra
        self._tab = lk.GauntTable(nmax, self.n_eval)
        self._src = lk.scalar_index(0, nmax)
        self._tgt = lk.scalar_index(0, self.n_eval)
        self._idx = multipole_index(nmax)
        pos = {k: i for i, k in enumerate(self._idx)}
        nt = self.n_eval + 8
        u, wu = np.polynomial.legendre.leggauss(nt)
        nph = 2 * nt
        th_g, ph_g = np.meshgrid(np.arccos(u), 2.0 * np.pi * np.arange(nph) / nph, indexing="ij")
        wts = (wu[:, None] * np.full(nph, 2.0 * np.pi / nph)[None, :]).ravel()
        th, ph = th_g.ravel(), ph_g.ravel()
        pts = self.rho0 * np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
        _, _, _, rh, tt, pp = lk._frame(pts)
        x0 = np.asarray(k_s * self.rho0)
        #: the regular scalar functions of every carried order on the sphere, and their gradients
        self._psi = np.array([lk._z(nu, x0, "j") * lk._y(nu, mu, th, ph) for nu, mu in self._tgt])
        self._gpsi = np.array([lk.l_field(nu, mu, k_s, pts, "j") for nu, mu in self._tgt])
        #: rows that read a vector field on the sphere as regular M (alpha) and N (beta), targets to nmax
        low = lk.scalar_index(1, nmax)
        self._rows_m = np.array([pos["M", nu, mu] for nu, mu in low], dtype=int)
        self._rows_n = np.array([pos["N", nu, mu] for nu, mu in low], dtype=int)
        self._proj_m = np.empty((len(low), len(th), 3), dtype=complex)
        self._proj_n = np.empty((len(low), len(th), 3), dtype=complex)
        for t, (nu, mu) in enumerate(low):
            jn = spherical_jn(nu, k_s * self.rho0)
            nn1 = nu * (nu + 1)
            x = np.cross(lk._grad_s_y(nu, mu, th, ph, tt, pp), rh)
            self._proj_m[t] = (wts[:, None] * np.conj(x)) / (jn * nn1)
            self._proj_n[t] = (wts * np.conj(lk._y(nu, mu, th, ph)))[:, None] * rh / (nn1 * jn / self.rho0)
        #: an outgoing M_nm as scalar multipoles (n, m'), each times a fixed Cartesian vector
        spos = {nm: i for i, nm in enumerate(self._src)}
        self._parts: list[tuple[int, int, list[tuple[int, NDArray]]]] = []
        for n, m in low:
            terms = []
            for mp, amp, vec in (
                (m + 1, np.sqrt(max((n - m) * (n + m + 1), 0)), np.array([0.5, 0.5 / 1j, 0.0])),
                (m - 1, np.sqrt(max((n + m) * (n - m + 1), 0)), np.array([0.5, -0.5 / 1j, 0.0])),
                (m, float(m), np.array([0.0, 0.0, 1.0])),
            ):
                if abs(mp) <= n and amp != 0.0:
                    terms.append((spos[n, mp], -1j * amp * vec))
            self._parts.append((pos["M", n, m], pos["N", n, m], terms))
        self._rows_l = np.array([pos["L", n, m] for n, m in self._src], dtype=int)

    def block(self, offset: NDArray) -> NDArray:
        """G(R) on ``multipole_index(nmax)``, as ``pair_block``.

        Raises:
            ValueError: when the offset is shorter than the least distance the coupler was built for,
                for which its projection sphere may be too large.
        """
        offset = np.asarray(offset, dtype=float)
        dist = float(np.linalg.norm(offset))
        if dist < self.min_distance * (1.0 - 1e-9):
            raise ValueError(
                f"PairCoupler.block: the offset has length {dist:.6g} m, shorter than the least distance "
                f"{self.min_distance:.6g} m the coupler was built for. Build it with "
                "PairCoupler(k_p, k_s, nmax, min_distance=<the least distance between two centres>)."
            )
        q = self.nmax + self.n_eval
        d_p = lk.single_site_constants(self.k_p, offset, 2 * self.nmax)
        d_s = lk.single_site_constants(self.k_s, offset, q)
        nd = len(self._idx)
        g = np.zeros((nd, nd), dtype=complex)
        # L to L: the scalar translation, targets to nmax
        g[np.ix_(self._rows_l, self._rows_l)] = lk._translation(d_p, self._src, self._src, self._tab)
        # M and N: the scalar fields of the sources on the sphere, combined and projected
        c_s = lk._translation(d_s, self._src, self._tgt, self._tab)  # (carried targets, sources)
        sval = c_s.T @ self._psi  # (sources, points)
        sgrad = np.einsum("ts,tpc->spc", c_s, self._gpsi)  # (sources, points, 3)
        for col_m, col_n, terms in self._parts:
            vm = sum(sval[s][:, None] * w[None, :] for s, w in terms)
            vn = sum(np.cross(sgrad[s], w[None, :]) for s, w in terms)  # curl(w f) = grad f x w
            for col, v in ((col_m, vm), (col_n, vn)):
                g[self._rows_m, col] = np.einsum("tpc,pc->t", self._proj_m, v)
                g[self._rows_n, col] = np.einsum("tpc,pc->t", self._proj_n, v)
        return g


def incident_vector(
    mode: str, khat: NDArray, k_p: complex, k_s: complex, nmax: int, pol: NDArray | None = None
) -> NDArray:
    """The regular coefficients about the origin of a unit plane wave, on ``multipole_index(nmax)``.

    P: the wave khat e^{i k_P khat.r}. S: pol e^{i k_S khat.r}, pol a unit vector across khat.
    """
    coef = lk.incident_coefficients(mode, np.asarray(khat, dtype=float), k_p, k_s, nmax, pol)
    return np.array([coef.get(k, 0.0) for k in multipole_index(nmax)], dtype=complex)


@dataclass(frozen=True)
class ClusterSolution:
    """What a cluster scatters.

    Attributes:
        centres: The spheres' centres, shape (N, 3) (m).
        scattered: Outgoing coefficients b_i of each sphere, shape (N, n_unknowns).
        excitation: Regular coefficients e_i of the field exciting each sphere, same shape.
        nmax: Multipole order.
        k_p: P wavenumber.
        k_s: S wavenumber.
    """

    centres: NDArray
    scattered: NDArray
    excitation: NDArray
    nmax: int
    k_p: complex
    k_s: complex


def solve_cluster(
    centres: NDArray,
    t_blocks: NDArray,
    k_p: complex,
    k_s: complex,
    nmax: int,
    mode: str,
    khat: NDArray,
    pol: NDArray | None = None,
    n_extra: int = DEFAULT_N_EXTRA,
    coupled: bool = True,
    pair_cache: dict[tuple[float, float, float], NDArray] | None = None,
    coupler: PairCoupler | None = None,
) -> ClusterSolution:
    """Solve the spheres' coupled system for one incident plane wave, by a dense solve.

    Args:
        centres: The spheres' centres, shape (N, 3) (m). No two may coincide.
        t_blocks: Each sphere's T-matrix (``tmatrix_block``), shape (N, n_unknowns, n_unknowns).
        k_p: P wavenumber of the background.
        k_s: S wavenumber of the background.
        nmax: Multipole order.
        mode: "P" or "S".
        khat: Unit direction of propagation of the incident wave.
        pol: Unit polarisation, for an S wave.
        n_extra: Orders beyond nmax carried in each pair's coupling.
        coupled: False leaves the coupling out, so that each sphere scatters the incident wave alone.
        pair_cache: A dictionary in which the pairs' couplings are kept, by offset. Pass the same one to
            further solves at the SAME frequency, order and n_extra (other incident waves, other
            T-matrices) and each offset is computed once; never share it across frequencies.
        coupler: A ``PairCoupler`` built for these wavenumbers and this order, for clusters of many
            spheres; without one each offset goes through ``pair_block``.

    Returns:
        The cluster's solution.

    Raises:
        ValueError: when the shapes do not agree.
    """
    centres = np.asarray(centres, dtype=float)
    t_blocks = np.asarray(t_blocks, dtype=complex)
    nd = len(multipole_index(nmax))
    n_sph = len(centres)
    if centres.shape != (n_sph, 3) or t_blocks.shape != (n_sph, nd, nd):
        raise ValueError(
            f"solve_cluster: got centres of shape {centres.shape} and T-matrices of shape "
            f"{t_blocks.shape}; for N spheres at order nmax = {nmax} they must be (N, 3) and "
            f"(N, {nd}, {nd}). Build each block with tmatrix_block(omega, radius, ref, contrast, nmax)."
        )
    khat = np.asarray(khat, dtype=float)
    wavenumber = k_p if mode == "P" else k_s
    a0 = incident_vector(mode, khat, k_p, k_s, nmax, pol)
    a = np.exp(1j * wavenumber * (centres @ khat))[:, None] * a0[None, :]
    system = np.eye(n_sph * nd, dtype=complex, order="F")
    if coupled:
        blocks = pair_cache if pair_cache is not None else {}
        for i in range(n_sph):
            for j in range(n_sph):
                if i == j:
                    continue
                offset = centres[j] - centres[i]
                key = (round(float(offset[0]), 9), round(float(offset[1]), 9), round(float(offset[2]), 9))
                if key not in blocks:
                    blocks[key] = (
                        coupler.block(offset)
                        if coupler is not None
                        else pair_block(offset, k_p, k_s, nmax, n_extra)
                    )
                system[i * nd : (i + 1) * nd, j * nd : (j + 1) * nd] = -blocks[key] @ t_blocks[j]
    # in place: the matrix is in Fortran order so that LAPACK factorises it where it lies, and the
    # peak memory is one matrix (16 bytes times the square of the unknowns), not two
    excitation = scipy.linalg.solve(
        system, a.ravel(), overwrite_a=True, overwrite_b=True, check_finite=False
    ).reshape(n_sph, nd)
    scattered = np.einsum("nij,nj->ni", t_blocks, excitation)
    return ClusterSolution(centres, scattered, excitation, nmax, k_p, k_s)


def scattered_field(solution: ClusterSolution, pts: NDArray) -> NDArray:
    """The scattered displacement at points outside every sphere, shape (M, 3), Cartesian (x, y, z)."""
    pts = np.asarray(pts, dtype=float)
    out = np.zeros((len(pts), 3), dtype=complex)
    idx = multipole_index(solution.nmax)
    for centre, b in zip(solution.centres, solution.scattered, strict=True):
        rel = pts - centre
        for (f, n, m), coef in zip(idx, b, strict=True):
            if coef == 0.0:
                continue
            if f == "L":
                out += coef * lk.l_field(n, m, solution.k_p, rel, "h")
            elif f == "M":
                out += coef * lk.m_field(n, m, solution.k_s, rel, "h")
            else:
                out += coef * lk.n_field(n, m, solution.k_s, rel, "h")
    return out


def far_field(solution: ClusterSolution, directions: NDArray) -> tuple[NDArray, NDArray]:
    """The far-field amplitudes: u_sc -> A_P e^{i k_P r} / r + A_S e^{i k_S r} / r along each direction.

    From the large-argument form h_n(x) -> (-i)^(n+1) e^{ix} / x, with G_nm = r grad_s Y_nm:

        L_nm -> (-i)^n Y_nm r^ e^{i k_P r} / r ,
        M_nm -> (-i)^(n+1) / k_S (G_nm x r^) e^{i k_S r} / r ,
        N_nm -> (-i)^n G_nm e^{i k_S r} / r ,

    each times the phase e^{-i k r^.x_i} of its sphere's centre.

    Args:
        solution: A solved cluster.
        directions: Unit vectors of observation, shape (M, 3); none along +-z.

    Returns:
        (A_P, A_S), each of shape (M, 3): A_P along the direction, A_S across it.

    Raises:
        ValueError: when a direction lies on the polar axis.
    """
    d = np.asarray(directions, dtype=float)
    _, th, ph, rh, tt, pp = lk._frame(d)
    if np.any(np.sin(th) < 1e-8):
        raise ValueError(
            "far_field: a direction of observation lies on the z axis, where the surface gradient of the "
            "spherical harmonics is singular. Pass directions with sin(theta) > 1e-8, for example by "
            "tilting the direction by 1e-6 rad, or rotate the problem so that z is not observed."
        )
    idx = multipole_index(solution.nmax)
    a_p = np.zeros((len(d), 3), dtype=complex)
    a_s = np.zeros((len(d), 3), dtype=complex)
    phase_p = np.exp(-1j * solution.k_p * (d @ solution.centres.T))  # (M, N)
    phase_s = np.exp(-1j * solution.k_s * (d @ solution.centres.T))
    for col, (f, n, m) in enumerate(idx):
        if f == "L":
            amp = phase_p @ solution.scattered[:, col]
            a_p += ((-1j) ** n * amp * lk._y(n, m, th, ph))[:, None] * rh
            continue
        amp = phase_s @ solution.scattered[:, col]
        grad = lk._grad_s_y(n, m, th, ph, tt, pp)
        if f == "M":
            a_s += ((-1j) ** (n + 1) / solution.k_s * amp)[:, None] * np.cross(grad, rh)
        else:
            a_s += ((-1j) ** n * amp)[:, None] * grad
    return a_p, a_s


def scattered_power(solution: ClusterSolution, alpha: float, beta: float, n_theta: int = 48) -> float:
    """The scattered power over rho omega^2 / 2: the integral over directions of alpha |A_P|^2 + beta |A_S|^2.

    Gauss-Legendre in cos(theta), which has no node on the axis, and 2 n_theta equal steps in azimuth.
    """
    u, wu = np.polynomial.legendre.leggauss(n_theta)
    nph = 2 * n_theta
    th_g, ph_g = np.meshgrid(np.arccos(u), 2.0 * np.pi * np.arange(nph) / nph, indexing="ij")
    wts = (wu[:, None] * np.full(nph, 2.0 * np.pi / nph)[None, :]).ravel()
    th, ph = th_g.ravel(), ph_g.ravel()
    d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    a_p, a_s = far_field(solution, d)
    return float(np.sum(wts * (alpha * np.sum(np.abs(a_p) ** 2, -1) + beta * np.sum(np.abs(a_s) ** 2, -1))))


def extinguished_power(
    solution: ClusterSolution,
    alpha: float,
    beta: float,
    mode: str,
    khat: NDArray,
    pol: NDArray | None = None,
) -> float:
    """The power taken from the incident wave over rho omega^2 / 2, from the forward amplitude.

    For a unit incident wave of speed c, wavenumber k and polarisation e (khat for P):
    (4 pi c / k) Im(e . A(khat)), with A the far-field amplitude of the incident wave's own type.
    """
    khat = np.asarray(khat, dtype=float)
    a_p, a_s = far_field(solution, khat[None, :])
    if mode == "P":
        return float(4.0 * np.pi * alpha / np.real(solution.k_p) * np.imag(khat @ a_p[0]))
    if pol is None:
        raise ValueError(
            "extinguished_power: an S wave needs its polarisation. Pass pol=np.array([...]), the unit "
            "vector across khat that was given to solve_cluster."
        )
    return float(
        4.0 * np.pi * beta / np.real(solution.k_s) * np.imag(np.asarray(pol, dtype=float) @ a_s[0])
    )
