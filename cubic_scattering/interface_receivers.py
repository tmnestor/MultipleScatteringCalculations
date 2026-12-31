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

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from . import interface_spectral as isp
from .graded_voxel.basis import SOURCE_EXPONENTS_QUARTIC, monomials, source_expansion
from .graded_voxel.farfield import monomial_fourier, radiate_exact
from .interface_solver import InterfaceGrid, InterfaceResult, reference_waves
from .stratified_march import RECIPROCITY, SOURCE_PAIRING, interface_rt, mode_family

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


@dataclass(frozen=True)
class CellSources:
    """The sources of the cells ``cells`` of a grid, or the place where sources are asked for (``coef`` None).

    Attributes:
        grid, omega: The cells and media, and the frequency.
        cells: Indices of the cells that radiate.
        n_source: Source monomials per cell.
        coef: Shape (len(cells), n_source, 9): the source of a cell is sum_c coef[c] m_c(xi).
    """

    grid: InterfaceGrid
    omega: float
    cells: NDArray
    n_source: int
    coef: NDArray | None = None

    def on_side(self, side_a: bool) -> "tuple[CellSources, NDArray]":
        """The part on one side of the interface, and which of ``cells`` it is."""
        here = np.flatnonzero(self.grid.in_above[self.cells] == side_a)
        coef = None if self.coef is None else self.coef[here]
        return CellSources(self.grid, self.omega, self.cells[here], self.n_source, coef), here

    @property
    def centres(self) -> NDArray:
        return self.grid.centres[self.cells]


def _check_clearance(grid: InterfaceGrid, active: NDArray, pts: NDArray) -> None:
    """Refuse a receiver in or beside a cell with contrast, or with too short a way by the interface."""
    h, c = grid.h, grid.centres[active]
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


def _gauss_nodes(src: CellSources, x: NDArray, extra: int, most: int = 2_000_000):
    """The cells in groups that share a Gauss rule for the receiver at x, a group of at most ``most`` nodes at a time: the
    cells' places in ``src``, the nodes (C, G, 3) and the monomials times the weights (n_source, G)."""
    h, centres = src.grid.h, src.centres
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
        values = monomials(SOURCE_EXPONENTS_QUARTIC[: src.n_source], xi) * ww
        for part in np.array_split(cells, -(-len(cells) * len(ww) // most)):
            yield part, centres[part][:, None, :] + h * xi[None], values


def _direct(src: CellSources, pts: NDArray, side_a: bool, extra: int) -> NDArray:
    """The direct wave from the cells of one side to receivers on the same side."""
    ref = src.grid.above if side_a else src.grid.below
    assert src.coef is not None
    out = np.zeros((len(pts), 9), dtype=complex)
    for m, x in enumerate(pts):
        for cells, nodes, values in _gauss_nodes(src, x, extra):
            sources = np.einsum("cg,nci->ngi", values, src.coef[cells], optimize=True).reshape(-1, 9)
            u, e = radiate_exact(nodes.reshape(-1, 3), sources, src.omega, ref, x[None], strain=True)
            assert e is not None  # asked for with strain=True
            out[m, :3] += u[0]
            out[m, 3:] += e[0]
    return out


def _direct_transposed(
    src: CellSources, pts: NDArray, weights: NDArray, side_a: bool, extra: int
) -> NDArray:
    """The transpose of ``_direct``: by reciprocity the field, at the same nodes, of a point source at the receiver."""
    ref = src.grid.above if side_a else src.grid.below
    out = np.zeros((len(src.cells), src.n_source, 9), dtype=complex)
    for x, g in zip(pts, weights, strict=True):
        for cells, nodes, values in _gauss_nodes(src, x, extra):
            u, e = radiate_exact(
                x[None], (g / RECIPROCITY)[None], src.omega, ref, nodes.reshape(-1, 3), strain=True
            )
            assert e is not None  # asked for with strain=True
            field = (np.concatenate([u, e], axis=1) * RECIPROCITY).reshape(len(cells), -1, 9)
            out[cells] += np.einsum("cg,ngi->nci", values, field, optimize=True)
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


class _InterfaceWaves:
    """The waves from the cells ``src`` of one side by way of the interface, reflected to receivers on that side and
    transmitted to those on the other, as a sum over lateral wavenumbers; and the transpose of that sum."""

    def __init__(
        self, src: CellSources, pts: NDArray, from_a: bool, tol: float, refine: float, chunk: int
    ) -> None:
        grid, h, centres = src.grid, src.grid.h, src.centres
        self.src, self.pts, self.from_a, self.chunk = src, pts, from_a, chunk
        self.exps = SOURCE_EXPONENTS_QUARTIC[: src.n_source]
        self.middle = (centres[:, 1:].min(axis=0) + centres[:, 1:].max(axis=0)) / 2
        lateral = np.linalg.norm(pts[:, None, 1:] - centres[None, :, 1:], axis=2).max() + 2 * h
        height, below = np.abs(pts[:, 0]), np.abs(centres[:, 0])
        way, depth = height.min() + below.min() - h, height.max() + below.max() + h
        self.rule = wavenumber_rule(grid, src.omega, lateral, way, depth, tol, refine)
        # the cells of each layer on their lateral lattice, so that the lateral phases separate
        idx = grid.idx[src.cells]
        lo = idx[:, 1:].min(axis=0)
        self.pos = idx[:, 1:] - lo
        self.shape = tuple((self.pos.max(axis=0) + 1).tolist())
        self.xs = 2 * h * (lo[0] + np.arange(self.shape[0])) - self.middle[0]
        self.ys = 2 * h * (lo[1] + np.arange(self.shape[1])) - self.middle[1]
        self.layers = {h * (2 * z + 1): np.flatnonzero(idx[:, 0] == z) for z in np.unique(idx[:, 0])}

    def _chunks(self):
        """Per chunk of wavenumbers: the lateral phases of the cells; per leaving mode its vertical wavenumber, its
        weight and moments (K, n_source) and its row on the nine source components (K, 9); and per group of receivers
        their indices, the weighted reflection or transmission table and the arriving modes' phases and states."""
        grid, omega, h, from_a = self.src.grid, self.src.omega, self.src.grid.h, self.from_a
        degree = max(max(e) for e in self.exps)
        own, other = (grid.above, grid.below) if from_a else (grid.below, grid.above)
        toward = 1.0 if from_a else -1.0  # the sense in which a wave leaves for the interface
        reflected, transmitted = ("R_d", "T_d") if from_a else ("R_u", "T_u")
        same = (self.pts[:, 0] < 0) == from_a
        x = self.pts - np.array([0.0, *self.middle])
        for start in range(0, len(self.rule[0]), self.chunk):
            kx, ky, w = (v[start : start + self.chunk] for v in self.rule)
            leaving = [m for wave in "PS" for m in mode_family(kx, ky, omega, own, wave, toward)]
            # the cells' moments, as ``source_moments_local``: the lateral factors are common to the three modes and the
            # vertical ones to SV and SH, so that each Bessel function is evaluated once
            fx, fy = _axis_moments(kx + 0j, h, degree), _axis_moments(ky + 0j, h, degree)
            fp, fs = (_axis_moments(leaving[n][0][:, 0], h, degree) for n in (0, 1))
            cp, cs = (
                h**3 * np.stack([f[e[0]] * fx[e[1]] * fy[e[2]] for e in self.exps], -1) for f in (fp, fs)
            )
            modes = [
                (k[:, 0], weight[:, None] * moments, d * SOURCE_PAIRING)
                for (k, d, weight), moments in zip(leaving, (cp, cs, cs), strict=True)
            ]
            rt = interface_rt(kx, ky, omega, grid.above, grid.below)
            arriving = []
            for here, ref, sense, table in (
                (np.flatnonzero(same), own, -toward, rt[reflected]),
                (np.flatnonzero(~same), other, toward, rt[transmitted]),
            ):
                if here.size:
                    family = [m for wave in "PS" for m in mode_family(kx, ky, omega, ref, wave, sense)]
                    phases = [(np.exp(1j * x[here] @ k.T), d) for k, d, _ in family]
                    arriving.append((here, table * w[:, None, None], phases))
            yield np.exp(-1j * np.outer(kx, self.xs)), np.exp(-1j * np.outer(ky, self.ys)), modes, arriving

    def apply(self) -> NDArray:
        """The field at the receivers, (M, 9)."""
        coef, n_source = self.src.coef, self.src.n_source
        assert coef is not None
        out = np.zeros((len(self.pts), 9), dtype=complex)
        lattice = {}
        for z, here in self.layers.items():
            lattice[z] = np.zeros((*self.shape, n_source * 9), dtype=complex)
            lattice[z][self.pos[here, 0], self.pos[here, 1]] = coef[here].reshape(len(here), -1)
        for ex, ey, modes, arriving in self._chunks():
            amp = np.zeros((len(ex), 3), dtype=complex)  # P, SV, SH at the interface, over ``middle``
            for z, s in lattice.items():
                flat = (ex @ s.reshape(self.shape[0], -1)).reshape(len(ex), self.shape[1], -1)
                total = np.einsum("ky,kys->ks", ey, flat).reshape(len(ex), n_source, 9)
                for n, (kz, moments, row) in enumerate(modes):
                    amp[:, n] += np.exp(-1j * kz * z) * np.einsum("kc,kci,ki->k", moments, total, row)
            for here, table, phases in arriving:
                got = np.einsum("kmn,kn->km", table, amp)
                for n, (phase, d) in enumerate(phases):
                    out[here] += phase @ (got[:, n, None] * d)
        return out

    def apply_transposed(self, weights: NDArray) -> NDArray:
        """The transpose of the map from the sources to the field: weights (M, 9) to (cells, n_source, 9)."""
        n_source = self.src.n_source
        out = np.zeros((len(self.src.cells), n_source, 9), dtype=complex)
        for ex, ey, modes, arriving in self._chunks():
            amp = np.zeros((len(ex), 3), dtype=complex)
            for here, table, phases in arriving:
                got = np.stack(
                    [np.einsum("ka,ak->k", d, weights[here].T @ phase) for phase, d in phases], -1
                )
                amp += np.einsum("kmn,km->kn", table, got)
            for z, here in self.layers.items():
                total = np.zeros((len(ex), n_source, 9), dtype=complex)
                for n, (kz, moments, row) in enumerate(modes):
                    total += np.einsum("k,kc,ki->kci", amp[:, n] * np.exp(-1j * kz * z), moments, row)
                flat = (ey[:, :, None] * total.reshape(len(ex), 1, -1)).reshape(len(ex), -1)
                s = (ex.T @ flat).reshape(*self.shape, n_source, 9)
                out[here] += s[self.pos[here, 0], self.pos[here, 1]]
        return out


def _parts(src: CellSources, pts: NDArray):
    """Per side of the interface: the sources there and their places, the receivers of the direct wave, and the groups
    of receivers whose way by the interface is about as long.  Those share a rule: the greatest wavenumber follows from
    the shortest way and the number of nodes from the farthest receiver, so that near and far do not mix."""
    for side_a in (True, False):
        part, places = src.on_side(side_a)
        if not places.size:
            continue
        way = np.abs(pts[:, 0]) + np.abs(part.centres[:, 0]).min() - src.grid.h
        octave = np.floor(np.log2(way / src.grid.h) + 1e-9)
        groups = [np.flatnonzero(octave == v) for v in np.unique(octave)]
        yield side_a, part, places, np.flatnonzero((pts[:, 0] < 0) == side_a), groups


def radiated_field(
    src: CellSources, points: NDArray, tol: float = 1e-9, refine: float = 1.0, chunk: int = 2000
) -> NDArray:
    """The field of given sources in the cells, at points outside them: shape (M, 9).  Arguments and refusals as
    ``scattered_field``."""
    pts = _points(points)
    out = np.zeros((len(pts), 9), dtype=complex)
    if not src.cells.size:
        return out
    _check_clearance(src.grid, src.cells, pts)
    for side_a, part, _, here, groups in _parts(src, pts):
        if here.size:
            out[here] += _direct(part, pts[here], side_a, extra=0 if refine <= 1 else 4)
        for group in groups:
            out[group] += _InterfaceWaves(part, pts[group], side_a, tol, refine, chunk).apply()
    return out


def radiated_field_transposed(
    grid: InterfaceGrid,
    omega: float,
    cells: NDArray,
    n_source: int,
    points: NDArray,
    weights: NDArray,
    tol: float = 1e-9,
    refine: float = 1.0,
    chunk: int = 2000,
) -> NDArray:
    """The transpose (no conjugate) of the map from the sources of ``cells`` to ``radiated_field``.

    Physically the field sent into the cells by point sources at the receivers, tested against the source monomials.

    Args:
        grid, omega, cells, n_source: As in ``CellSources``.
        points: The receivers, (M, 3).
        weights: One number per receiver and component of its nine, (M, 9).
        tol, refine, chunk: As in ``scattered_field``; with equal values this is the exact transpose of the same sums.

    Returns:
        Shape (len(cells), n_source, 9).
    """
    pts, src = _points(points), CellSources(grid, omega, np.asarray(cells), n_source)
    w = np.asarray(weights, dtype=complex)
    if w.shape != (len(pts), 9):
        raise ValueError(
            f"radiated_field_transposed: weights must have shape ({len(pts)}, 9); got {w.shape}."
        )
    out = np.zeros((len(src.cells), n_source, 9), dtype=complex)
    if not src.cells.size:
        return out
    _check_clearance(grid, src.cells, pts)
    for side_a, part, places, here, groups in _parts(src, pts):
        if here.size:
            out[places] += _direct_transposed(
                part, pts[here], w[here], side_a, extra=0 if refine <= 1 else 4
            )
        for group in groups:
            waves = _InterfaceWaves(part, pts[group], side_a, tol, refine, chunk)
            out[places] += waves.apply_transposed(w[group])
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
    active = np.flatnonzero(np.abs(res.delta).max(axis=(1, 2, 3)) > 0)
    coef = cell_sources(res)[active]
    return radiated_field(
        CellSources(res.grid, res.omega, active, coef.shape[1], coef), points, tol, refine, chunk
    )
