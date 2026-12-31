"""The field of a solved body near a welded interface, at points outside the body.

``interface_solver`` returns the field in its cells.  Outside them the scattered field is the integral of the
cells' sources against the propagator of the two half-spaces, which is taken here in its two parts:

- the DIRECT wave, for a receiver on the side of the source: the whole-space propagator of that side's medium
  (closed form, ``graded_voxel.farfield.radiate_exact``), integrated over each cell by a Gauss rule;
- the REFLECTED wave on the side of the source, and the TRANSMITTED wave on the other: a sum of plane waves over
  the lateral wavenumbers (``stratified_march``), with each cell's source moments in closed form.

Neither uses the solver's coupling blocks, so that a receiver cell of the solver is an independent check.

Both parts need some distance.  The Gauss rule converges slowly beside a cell, and the plane waves decay with the
depth travelled to the interface and back.  Points that are too near are refused (``MIN_CLEARANCE``).

Conventions: those of ``interface_solver``: km, km/s, e^{-i omega t}, axes (z, x, y) with z down, the interface at
z = 0; fields are 9-states, the displacement (3) and the engineering strain (6).
"""

import numpy as np
from numpy.typing import NDArray

from . import interface_spectral as isp
from .graded_voxel.basis import SOURCE_EXPONENTS_QUARTIC, monomials, source_expansion
from .graded_voxel.farfield import monomial_fourier, radiate_exact
from .interface_solver import InterfaceGrid, InterfaceResult, reference_waves
from .stratified_march import SOURCE_PAIRING, interface_rt, mode_family

#: the least distance, in half-widths h, from a receiver to a cell that carries contrast, and the least depth
#: travelled between such a cell and the receiver by way of the interface
MIN_CLEARANCE = 1.0

#: Gauss nodes per axis of the direct wave, for cells whose nearest point is at least so many h away
_GAUSS = ((5.0, 7), (2.0, 13), (0.0, 20))


def _points(points: NDArray) -> NDArray:
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"receivers: points must have shape (M, 3), (z, x, y) in km; got {pts.shape}.")
    return pts


def reference_field(
    grid: InterfaceGrid, omega: float, kx: float, ky: float, wave: str, points: NDArray
) -> NDArray:
    """The field of the two half-spaces without the body, at points (M, 3): shape (M, 9).

    The incident and reflected waves in A (z < 0), the transmitted ones in B (z >= 0), for the incident wave of
    ``solve_interface`` with the same ``kx``, ``ky`` and ``wave``.
    """
    pts = _points(points)
    in_a = pts[:, 0] < 0
    out = np.zeros((len(pts), 9), dtype=complex)
    for side_a, k, d in reference_waves(kx, ky, omega, grid.above, grid.below, wave):
        here = in_a == side_a
        out[here] += np.exp(1j * pts[here] @ k)[:, None] * d
    return out


def cell_sources(res: InterfaceResult) -> NDArray:
    """Each cell's source as sum_c S_c m_c(xi), shape (N, n_source, 9)."""
    n_field = res.psi.shape[1]
    return np.array(
        [
            np.einsum("cbij,bj->ci", source_expansion(d, n_field), psi)
            for d, psi in zip(res.delta, res.psi, strict=True)
        ]
    )


def _check_clearance(res: InterfaceResult, active: NDArray, pts: NDArray) -> None:
    """Refuse a receiver in or beside a cell with contrast, or with too short a way by the interface."""
    h, c = res.grid.h, res.grid.centres[active]
    for m, x in enumerate(pts):
        gap = np.linalg.norm(np.maximum(np.abs(x - c) - h, 0.0), axis=1).min() / h
        if gap < MIN_CLEARANCE * (1 - 1e-9):
            raise ValueError(
                f"scattered_field: receiver {m} at {x.tolist()} km is {gap:.3g} h from a cell that carries "
                f"contrast; it needs {MIN_CLEARANCE:g} h (h = {h:g} km).\n  Fix: move it away from the body. Inside "
                "the body the field is InterfaceResult.psi; beside it, give the grid a cell with the contrast None."
            )
        way = (abs(x[0]) + np.abs(c[:, 0]).min() - h) / h
        if way < MIN_CLEARANCE * (1 - 1e-9):
            raise ValueError(
                f"scattered_field: receiver {m} at {x.tolist()} km and the cell nearest to the interface are "
                f"together {way:.3g} h from it; the plane waves need {MIN_CLEARANCE:g} h (h = {h:g} km).\n  Fix: "
                f"move the receiver to |z| >= {MIN_CLEARANCE * h:g} km."
            )


def _direct(res: InterfaceResult, src: NDArray, pts: NDArray, side_a: bool, extra: int) -> NDArray:
    """The direct wave from the cells ``src`` of one side to receivers on the same side."""
    ref = res.grid.above if side_a else res.grid.below
    h, centres = res.grid.h, res.grid.centres[src]
    coef = cell_sources(res)[src]
    out = np.zeros((len(pts), 9), dtype=complex)
    for m, x in enumerate(pts):
        gap = np.linalg.norm(np.maximum(np.abs(x - centres) - h, 0.0), axis=1) / h
        upper = np.inf
        for lower, n_gauss in _GAUSS:
            cells = np.flatnonzero((gap >= lower) & (gap < upper))
            upper = lower
            if not cells.size:
                continue
            g, w = np.polynomial.legendre.leggauss(n_gauss + extra)
            xi = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
            ww = np.einsum("i,j,k->ijk", w, w, w).ravel() * h**3
            values = monomials(SOURCE_EXPONENTS_QUARTIC[: coef.shape[1]], xi)  # (n_source, G)
            sources = np.einsum("cg,nci,g->ngi", values, coef[cells], ww).reshape(-1, 9)
            nodes = (centres[cells][:, None, :] + h * xi[None]).reshape(-1, 3)
            u, e = radiate_exact(nodes, sources, res.omega, ref, x[None], strain=True)
            assert e is not None  # asked for with strain=True
            out[m, :3] += u[0]
            out[m, 3:] += e[0]
    return out


def wavenumber_rule(
    grid: InterfaceGrid,
    omega: float,
    reach: float,
    way: float,
    depth: float,
    tol: float,
    refine: float = 1.0,
) -> tuple[NDArray, NDArray, NDArray]:
    """Lateral wavenumbers (1/km) and weights of (1 / 4 pi^2) d^2k for the reflected and transmitted waves.

    Args:
        grid: The cells and the two media.
        omega: Angular frequency.
        reach: Greatest lateral distance from a cell centre to a receiver, km.
        way: Least depth travelled by way of the interface, km: sets the greatest wavenumber.
        depth: Greatest depth travelled by way of the interface, km: sets the resolution with ``reach``.
        tol: The plane waves are cut where their decay has reached ``tol``.
        refine: Multiplies the number of nodes, to test the rule.
    """
    h = grid.h
    branch = [omega * h / c for m in (grid.above, grid.below) for c in (m.alpha, m.beta)]
    # the strain of a strain source grows as q^2, and the weight as q: a margin of e^-8 beyond tol
    decay = (np.log(1.0 / tol) + 8.0) * h / way
    qh_max = float(np.hypot(max(branch), decay))
    phase = (reach + depth) / h  # the phase's rate in q h
    order = int(np.ceil(refine * (24 + 0.6 * max(branch) * phase)))
    width = np.pi / 2 / max(1.0, phase / 4) / refine
    qh, w = isp.radial_rule(qh_max, branch, width, order=order)
    _, kx, ky, wt = isp._grid(qh, w, h, refine * reach / h, int(64 * refine))
    return kx, ky, wt


def _axis_moments(k: NDArray, h: float, degree: int) -> list[NDArray]:
    """int_{-1}^{1} xi^e exp(-i k h xi) d xi for e = 0 ... degree."""
    return [monomial_fourier(e, -k * h) for e in range(degree + 1)]


def _by_way_of_interface(
    res: InterfaceResult, src: NDArray, pts: NDArray, from_a: bool, tol: float, refine: float, chunk: int
) -> NDArray:
    """The waves from the cells ``src`` of one side by way of the interface: reflected to receivers on that side,
    transmitted to those on the other."""
    grid, omega = res.grid, res.omega
    h, centres = grid.h, grid.centres[src]
    coef = cell_sources(res)[src]
    n_source = coef.shape[1]
    exps = SOURCE_EXPONENTS_QUARTIC[:n_source]
    degree = max(max(e) for e in exps)
    out = np.zeros((len(pts), 9), dtype=complex)
    middle = (centres[:, 1:].min(axis=0) + centres[:, 1:].max(axis=0)) / 2
    lateral = np.linalg.norm(pts[:, None, 1:] - centres[None, :, 1:], axis=2).max() + 2 * h
    height, below = np.abs(pts[:, 0]), np.abs(centres[:, 0])
    kx, ky, wt = wavenumber_rule(
        grid, omega, lateral, height.min() + below.min() - h, height.max() + below.max() + h, tol, refine
    )
    # the cells of each layer on their lateral lattice, so that the lateral phases separate
    idx = grid.idx[src]
    lo = idx[:, 1:].min(axis=0)
    shape = tuple((idx[:, 1:].max(axis=0) - lo + 1).tolist())
    xs = 2 * h * (lo[0] + np.arange(shape[0])) - middle[0]
    ys = 2 * h * (lo[1] + np.arange(shape[1])) - middle[1]
    layers = {}
    for iz in sorted(set(idx[:, 0].tolist())):
        here = np.flatnonzero(idx[:, 0] == iz)
        s = np.zeros((*shape, n_source * 9), dtype=complex)
        s[idx[here, 1] - lo[0], idx[here, 2] - lo[1]] = coef[here].reshape(len(here), -1)
        layers[h * (2 * iz + 1)] = s
    own, other = (grid.above, grid.below) if from_a else (grid.below, grid.above)
    toward = 1.0 if from_a else -1.0  # the sense in which a wave leaves for the interface
    reflected, transmitted = ("R_d", "T_d") if from_a else ("R_u", "T_u")
    same = (pts[:, 0] < 0) == from_a
    for start in range(0, len(kx), chunk):
        kxc, kyc, w = kx[start : start + chunk], ky[start : start + chunk], wt[start : start + chunk]
        leaving = [m for wave in "PS" for m in mode_family(kxc, kyc, omega, own, wave, toward)]
        # the cells' moments, as ``source_moments_local``: the lateral factors are common to the three modes and the
        # vertical ones to SV and SH, so that each Bessel function is evaluated once
        fx, fy = _axis_moments(kxc + 0j, h, degree), _axis_moments(kyc + 0j, h, degree)
        fp, fs = (_axis_moments(leaving[n][0][:, 0], h, degree) for n in (0, 1))
        cp, cs = (h**3 * np.stack([f[e[0]] * fx[e[1]] * fy[e[2]] for e in exps], -1) for f in (fp, fs))
        moments = [cp, cs, cs]
        ex, ey = np.exp(-1j * np.outer(kxc, xs)), np.exp(-1j * np.outer(kyc, ys))
        amp = np.zeros((len(kxc), 3), dtype=complex)  # P, SV, SH at the interface, over ``middle``
        for z, s in layers.items():
            flat = (ex @ s.reshape(shape[0], -1)).reshape(len(kxc), shape[1], -1)
            total = np.einsum("ky,kys->ks", ey, flat).reshape(len(kxc), n_source, 9)
            for n, (k, d, weight) in enumerate(leaving):
                stress = np.einsum("kc,kci,ki->k", moments[n], total, d * SOURCE_PAIRING)
                amp[:, n] += weight * np.exp(-1j * k[:, 0] * z) * stress
        rt = interface_rt(kxc, kyc, omega, grid.above, grid.below)
        for here, ref, sense, table in (
            (np.flatnonzero(same), own, -toward, rt[reflected]),
            (np.flatnonzero(~same), other, toward, rt[transmitted]),
        ):
            if not here.size:
                continue
            arriving = np.einsum("kmn,kn->km", table, amp) * w[:, None]
            modes = [m for wave in "PS" for m in mode_family(kxc, kyc, omega, ref, wave, sense)]
            for n, (k, d, _) in enumerate(modes):
                x = pts[here] - np.array([0.0, *middle])
                out[here] += np.exp(1j * x @ k.T) @ (arriving[:, n, None] * d)
    return out


def scattered_field(
    res: InterfaceResult, points: NDArray, tol: float = 1e-9, refine: float = 1.0, chunk: int = 2000
) -> NDArray:
    """The scattered field at points outside the body, on either side of the interface: shape (M, 9).

    Args:
        res: A solution of ``solve_interface`` or ``solve_interface_gmres``.
        points: Receivers (z, x, y), km, shape (M, 3); each at least ``MIN_CLEARANCE`` h from every cell that carries
            contrast.
        tol: Relative size at which the reflected and transmitted plane waves are cut.
        refine: Multiplies the nodes of the wavenumber rule, and above 1 raises the Gauss rule of the direct wave: the
            change of the result measures the quadrature's own error.
        chunk: Wavenumbers treated at once, which sets the memory.

    Raises:
        ValueError: when a receiver is too near to the body, or to the interface while the body touches it.
    """
    pts = _points(points)
    active = np.flatnonzero(np.abs(res.delta).max(axis=(1, 2, 3)) > 0)
    out = np.zeros((len(pts), 9), dtype=complex)
    if not active.size:
        return out
    _check_clearance(res, active, pts)
    for side_a in (True, False):
        src = active[res.grid.in_above[active] == side_a]
        if not src.size:
            continue
        here = np.flatnonzero((pts[:, 0] < 0) == side_a)
        if here.size:
            out[here] += _direct(res, src, pts[here], side_a, extra=0 if refine <= 1 else 4)
        # receivers whose way by the interface is about as long share a rule: the greatest wavenumber follows from the
        # shortest way and the number of nodes from the farthest receiver, so that near and far do not mix
        way = np.abs(pts[:, 0]) + np.abs(res.grid.centres[src, 0]).min() - res.grid.h
        octave = np.floor(np.log2(way / res.grid.h) + 1e-9)
        for value in np.unique(octave):
            group = np.flatnonzero(octave == value)
            out[group] += _by_way_of_interface(res, src, pts[group], side_a, tol, refine, chunk)
    return out
