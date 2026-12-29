"""Constant cells that end at the body's surface: a regular grid, a sharp surface and no averaged medium.

A cell that the surface cuts holds two media.  ``cut_cell`` gives it one constant medium between the two; here it
keeps the body's own.  In the volume integral equation the source, the contrast times the field, lies inside the
body only, so the unknown of a cut cell is one constant state e_i (displacement and strain, nine numbers) on
D_i, the part of cell i inside the body, and nothing is needed in the rest of the cell.  With chi_i the indicator of
D_i, V_i its volume, dL the body's contrast operator and K the kernel, Galerkin testing on the same parts gives

    V_i e_i - sum_j K_ij dL e_j = int_{D_i} psi0,        K_ij = int_{D_i} int_{D_j} K(x - y) dx dy.

The jump of the strain at the surface then lies between a cell's part and the background, where the unknown does not
reach, as it lies between elements in a mesh fitted to the body.

THE PRODUCT.  K_ij depends on the two parts' shapes and not on i - j alone.  It is split in two.

* Everywhere, chi_i is replaced by its projection on the polynomials of degree one in the cell, a_i0 + a_i.xi, which
  has the same volume and the same centre of mass.  The blocks between linear functions depend on the offset alone,
  so this part is the FFT product of the graded voxel (``fft``) with four functions to a cell.
* For pairs within ``reach`` cells of each other, at least one of them cut, the exact K_ij less that approximation
  is formed once and stored.  Each cell is divided into s^3 sub-cells holding fractions phi of the body, and

      K_ij = sum_{m, m'} phi_i(m) phi_j(m') k(m - m'),

  k the block between two sub-cells, summed by a small FFT over the sub-cells.

THE SELF TERM.  Fractions leave out the static self-energy of a sharp surface.  For a plane of normal n that is
f (1 - f) G(n) times the volume of the (sub-)cell, with G the operator of ``cut_cell.oblique_operator`` in the
BACKGROUND medium, exact at leading order in the sub-cell's size; it is added to K_ii with the opposite sign, the
field of a stress source tau being -G tau.  No property of a mixture enters.

CONDITIONING.  The unknowns are scaled by sqrt(V_i).  The matrix is then that of the integral operator in an
orthonormal basis, whose numerical range is within the operator's own however small a part is, so that slivers
need no special treatment.

The surface is given by the parts themselves (``Pieces``); ``sphere_pieces`` makes them for a sphere.
"""

import itertools
import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.linalg import LinearOperator, gmres

from ..effective_contrasts import MaterialContrast, ReferenceMedium
from ..sphere_scattering import _plane_wave_strain_voigt
from ..sphere_scattering_fft import fast_odd_size
from . import fft
from .cut_cell import _ROW_WEIGHTS, isotropic_stiffness, oblique_operator, to_voigt
from .farfield import radiate, source_moments
from .kernel import point_kernel_backend
from .solver import GradedVoxelResult, plane_wave_moments

#: pairs corrected at once: bounds the working arrays of ``near_corrections``
_PAIR_CHUNK = 20000


@dataclass
class Pieces:
    """The parts D_i of the grid's cells inside a body.

    ``linear`` holds a_i0, a_i1..3 of the module docstring: a_i0 the fraction of the cell inside the body, and
    a_i(k) = 3 <xi_k chi_i>, the mean over the cell.  ``cut`` lists the cells the surface crosses, and
    ``sub_fractions`` and ``normals`` belong to those, in that order.
    """

    grid_idx: NDArray  # (N, 3), 0 .. n_sub - 1
    centres: NDArray  # (N, 3)
    h: float  # half the cell's side
    n_sub: int
    linear: NDArray  # (N, 4)
    cut: NDArray  # (M,), indices of cells
    sub_fractions: NDArray  # (M, s, s, s)
    normals: NDArray  # (M, 3)

    @property
    def volumes(self) -> NDArray:
        """V_i."""
        return self.linear[:, 0] * (2.0 * self.h) ** 3


@dataclass
class PieceResult:
    """The solved states and what the far field needs."""

    pieces: Pieces
    omega: float
    ref: ReferenceMedium
    contrast_op: NDArray  # dL, (9, 9)
    states: NDArray  # e_i, (N, 9)
    timings: dict[str, float]


def sphere_pieces(radius: float, n_sub: int, s: int = 4, columns: int = 8) -> Pieces:
    """The parts of an ``n_sub``-across grid inside a sphere centred on it.

    Lengths along the last axis are exact; across it each sub-cell has ``columns`` x ``columns`` midpoints.
    """
    h = radius / n_sub
    idx = np.stack(np.meshgrid(*([np.arange(n_sub)] * 3), indexing="ij"), -1).reshape(-1, 3)
    centres = (2.0 * idx + 1.0) * h - radius
    nearest = np.linalg.norm(np.clip(np.abs(centres) - h, 0.0, None), axis=1)
    farthest = np.linalg.norm(np.abs(centres) + h, axis=1)
    linear = np.zeros((len(idx), 4))
    linear[farthest <= radius, 0] = 1.0
    cut = np.flatnonzero((nearest < radius) & (farthest > radius))
    q = s * columns
    xi = (2.0 * np.arange(q) + 1.0) / q - 1.0
    edges = 2.0 * np.arange(s + 1) / s - 1.0
    subs = np.empty((len(cut), s, s, s))
    for start in range(0, len(cut), 2000):
        sel = slice(start, start + 2000)
        c = centres[cut[sel]] / h
        r2 = (
            n_sub**2
            - (c[:, 0, None, None] + xi[None, :, None]) ** 2
            - (c[:, 1, None, None] + xi[None, None]) ** 2
        )
        half = np.sqrt(np.clip(r2, 0.0, None))
        z = c[:, 2, None, None]
        lo, hi = np.clip(-half - z, -1.0, 1.0), np.clip(half - z, -1.0, 1.0)
        length = hi - lo
        mean = length.mean(axis=(1, 2)) / 2.0
        linear[cut[sel], 0] = mean
        linear[cut[sel], 1] = 1.5 * (length * xi[None, :, None]).mean(axis=(1, 2))
        linear[cut[sel], 2] = 1.5 * (length * xi[None, None]).mean(axis=(1, 2))
        linear[cut[sel], 3] = 0.75 * (hi**2 - lo**2).mean(axis=(1, 2))
        inside = np.clip(
            np.minimum(hi[..., None], edges[1:]) - np.maximum(lo[..., None], edges[:-1]), 0.0, None
        ) * (s / 2.0)
        subs[sel] = inside.reshape(len(c), s, columns, s, columns, s).mean(axis=(2, 4))
    keep = linear[:, 0] > 0.0
    new = np.cumsum(keep) - 1
    held = keep[cut]
    cut = cut[held]
    normals = centres[cut] / np.linalg.norm(centres[cut], axis=1, keepdims=True)
    return Pieces(idx[keep], centres[keep], h, n_sub, linear[keep], new[cut], subs[held], normals)


def _sub_cell_blocks(s: int, reach: int, h: float, omega: float, ref: ReferenceMedium) -> dict:
    """The constant-to-constant blocks between sub-cells of half-width h / s, by canonical offset."""
    blocks = fft.canonical_blocks(s * (reach + 1), h / s, omega, ref, 10, 4)
    return {k: b[:1, :1] for k, b in blocks.items()}


def _expand(canonical: dict, offset: tuple[int, ...], n: int) -> NDArray:
    """The first n x n functions of the block at any offset, from the canonical ones."""
    key = tuple(sorted((abs(o) for o in offset), reverse=True))
    block = canonical[key]
    if n == 1:  # the constant is fixed by every symmetry, so only the 9 x 9 part turns
        _, _, rep = fft.symmetry_reps(_permutation(offset), 10, 4)
        return rep @ block[0, 0] @ rep.T
    return fft._transform(_permutation(offset), block)[:n, :n]


def _permutation(offset: tuple[int, ...]) -> NDArray:
    """A signed permutation taking the canonical offset to this one."""
    order = np.argsort([-abs(o) for o in offset], kind="stable")
    q = np.zeros((3, 3))
    q[order, np.arange(3)] = [-1.0 if offset[i] < 0 else 1.0 for i in order]
    return q


def near_corrections(
    pieces: Pieces,
    omega: float,
    ref: ReferenceMedium,
    canonical: dict,
    reach: int,
    dtype: type = np.complex128,
) -> tuple[NDArray, NDArray, NDArray]:
    """(i, j, blocks): the exact K_ij less the linear functions' for near pairs with a cut cell, (P,), (P,), (P, 9, 9)."""
    s = pieces.sub_fractions.shape[1]
    n_cell, n = len(pieces.centres), pieces.n_sub
    size = 2 * s
    # each cell's fractions, transformed: the cut ones their own, the whole ones all alike
    row = np.zeros(n_cell, dtype=int)
    row[pieces.cut] = np.arange(1, len(pieces.cut) + 1)
    phi = np.concatenate([np.ones((1, s, s, s)), pieces.sub_fractions])
    hat = (
        np.fft.fftn(phi, s=(size,) * 3, axes=(1, 2, 3))
        .reshape(len(phi), -1)
        .astype(np.complex64 if dtype is np.complex64 else complex)
    )
    lookup = np.full((n + 2 * reach,) * 3, -1)
    g = pieces.grid_idx + reach
    lookup[g[:, 0], g[:, 1], g[:, 2]] = np.arange(n_cell)
    fine = _sub_cell_blocks(s, reach, pieces.h, omega, ref)
    span = np.arange(-(s - 1), s)
    deltas = np.array(list(itertools.product(span, span, span)))
    out_i, out_j, out_b = [], [], []
    for offset in itertools.product(range(-reach, reach + 1), repeat=3):
        o = np.array(offset)
        j = lookup[tuple((g - o).T)]  # block K(o) carries cell j to cell i = j + o
        i = np.flatnonzero((j >= 0) & ((row > 0) | (row[j] > 0)))
        j = j[i]
        if len(i) == 0:
            continue
        kernel = np.zeros((size, size, size, 81), dtype=complex)
        for d in deltas:
            kernel[tuple(d % size)] = _expand(fine, tuple(int(v) for v in s * o + d), 1).ravel()
        # sum_d C(d) k(s o + d), C(d) = sum_m phi_i(m + d) phi_j(m): by Parseval in the transforms
        k_hat = (np.fft.ifftn(kernel, axes=(0, 1, 2))).reshape(-1, 81).astype(hat.dtype)
        coarse = _expand(canonical, offset, 4)
        for start in range(0, len(i), _PAIR_CHUNK):
            a, b = i[start : start + _PAIR_CHUNK], j[start : start + _PAIR_CHUNK]
            exact = (hat[row[a]] * hat[row[b]].conj()) @ k_hat
            pairs = np.einsum("pb,pc->pbc", pieces.linear[a], pieces.linear[b]).reshape(len(a), -1)
            exact = exact - pairs @ coarse.reshape(16, 81)
            out_i.append(a)
            out_j.append(b)
            out_b.append(exact.reshape(-1, 9, 9).astype(dtype))
    # the sharp surface's own static energy, which the fractions leave out
    c0 = isotropic_stiffness(ref.lam, ref.mu)
    phi_cut = pieces.sub_fractions
    missing = (phi_cut * (1.0 - phi_cut)).sum(axis=(1, 2, 3)) * (2.0 * pieces.h / s) ** 3
    local: NDArray = np.zeros((len(pieces.cut), 9, 9), dtype=dtype)
    for k, (w, normal) in enumerate(zip(missing, pieces.normals, strict=True)):
        local[k, 3:, 3:] = -w * _ROW_WEIGHTS[:, None] * to_voigt(oblique_operator(c0, normal))
    return (
        np.concatenate([*out_i, pieces.cut]),
        np.concatenate([*out_j, pieces.cut]),
        np.concatenate([*out_b, local]),
    )


def contrast_matrix(contrast: MaterialContrast, omega: float) -> NDArray:
    """dL: (displacement, engineering strain) to (force, stress), the shear rows doubled as the package has them."""
    out = np.zeros((9, 9))
    out[:3, :3] = omega**2 * contrast.Drho * np.eye(3)
    out[3:, 3:] = _ROW_WEIGHTS[:, None] * to_voigt(isotropic_stiffness(contrast.Dlambda, contrast.Dmu))
    return out


def incident_states(
    pieces: Pieces, omega: float, ref: ReferenceMedium, k_hat: NDArray, pol: NDArray, wave: str
) -> NDArray:
    """int over D_i of the plane wave's state, (N, 9), D_i by its linear projection."""
    k = omega / (ref.alpha if wave == "P" else ref.beta)
    k_hat = np.asarray(k_hat, dtype=float) / np.linalg.norm(k_hat)
    amp = np.concatenate([np.asarray(pol, dtype=complex), _plane_wave_strain_voigt(k_hat, pol, k)])
    return np.einsum(
        "nb,nbi->ni", pieces.linear, plane_wave_moments(pieces.centres, pieces.h, k * k_hat, amp, 4)
    )


def solve_pieces(
    pieces: Pieces,
    omega: float,
    ref: ReferenceMedium,
    contrast: MaterialContrast,
    k_hat: NDArray,
    pol: NDArray,
    wave_type: str,
    reach: int,
    gmres_tol: float = 1e-10,
    restart: int = 100,
    max_cycles: int = 20,
    dtype: type = np.complex128,
) -> PieceResult:
    """Solve for the constant states on the parts of the cells inside the body.

    Args:
        pieces: The body's parts on the grid.
        omega: Angular frequency (rad/s).
        ref: Background medium.
        contrast: The body's contrast.
        k_hat: Direction of the incident plane wave.
        pol: Its polarisation.
        wave_type: "P" or "S".
        reach: Pairs of cells up to this many cells apart, one of them cut, use the exact shapes.
        gmres_tol: Relative residual.
        restart: Iterations to a GMRES cycle.
        max_cycles: Cycles allowed.
        dtype: Precision of the stored kernel and corrections.

    Raises:
        RuntimeError: when the compiled kernel is not the backend, or GMRES does not converge.
    """
    if point_kernel_backend() != "fortran":
        raise RuntimeError(
            "solve_pieces: needs the compiled kernel product. Where: cubic_scattering/numerics.yml, "
            "point_kernel.backend. It should read `backend: fortran`. Fix: set it, and build the library with "
            "cubic_scattering/fortran/build.sh."
        )
    # local: kernel_fortran imports kernel
    from .kernel_fortran import apply_canonical_fortran

    timings: dict[str, float] = {}
    t = time.perf_counter()
    canonical = fft.canonical_blocks(max(pieces.n_sub, reach + 1), pieces.h, omega, ref, 10, 4)
    timings["blocks_s"] = time.perf_counter() - t
    t = time.perf_counter()
    ci, cj, near = near_corrections(pieces, omega, ref, canonical, reach, dtype)
    timings["near_s"] = time.perf_counter() - t
    timings["near_pairs"], timings["near_bytes"] = float(len(ci)), float(near.nbytes)
    t = time.perf_counter()
    npad = fast_odd_size(2 * pieces.n_sub - 1)
    n_eff = (npad + 1) // 2
    zero = np.zeros_like(canonical[(0, 0, 0)])
    keys = fft._orbit_arrays(n_eff)[3]
    kernel = fft.canonical_transformed_kernel({k: canonical.get(k, zero) for k in keys}, n_eff, 4, 4, dtype)
    tables = fft.fourier_symmetry_tables(n_eff, 4, 4, 10, 4)
    timings["kernel_s"], timings["kernel_bytes"] = time.perf_counter() - t, float(kernel.nbytes)

    op = contrast_matrix(contrast, omega)
    g0, g1, g2 = pieces.grid_idx.T
    volumes, root = pieces.volumes, np.sqrt(pieces.volumes)[:, None]
    n = len(volumes)
    products = 0

    def matvec(x: NDArray) -> NDArray:
        nonlocal products
        products += 1
        e = x.reshape(n, 9) / root
        src = e @ op.T
        grid = np.zeros((npad, npad, npad, 36), dtype=complex)
        grid[g0, g1, g2] = np.einsum("nc,ni->nci", pieces.linear, src).reshape(n, 36)
        hat = np.fft.fftn(grid, axes=(0, 1, 2)).reshape(-1, 36)
        del grid
        y = apply_canonical_fortran(kernel, hat, tables).reshape(npad, npad, npad, 36)
        field = np.fft.ifftn(y, axes=(0, 1, 2))[g0, g1, g2].reshape(n, 4, 9)
        out = volumes[:, None] * e - np.einsum("nb,nbi->ni", pieces.linear, field)
        moved = np.einsum("pij,pj->pi", near, src[cj])
        for k in range(9):
            out[:, k] -= np.bincount(ci, moved[:, k].real, n) + 1j * np.bincount(ci, moved[:, k].imag, n)
        return (out / root).ravel()

    rhs = (incident_states(pieces, omega, ref, k_hat, pol, wave_type) / root).ravel()
    t = time.perf_counter()
    sol, info = gmres(
        LinearOperator((9 * n, 9 * n), matvec=matvec, dtype=complex),
        rhs,
        x0=rhs,
        rtol=gmres_tol,
        atol=0.0,
        restart=restart,
        maxiter=max_cycles,
    )
    if info != 0:
        raise RuntimeError(
            f"solve_pieces: GMRES did not reach rtol {gmres_tol:g} within {restart * max_cycles} iterations "
            f"at n_sub = {pieces.n_sub}. Fix: raise max_cycles or restart, or loosen gmres_tol."
        )
    timings["solve_s"], timings["products"] = time.perf_counter() - t, float(products)
    return PieceResult(pieces, omega, ref, op, sol.reshape(n, 9) / root, timings)


def piece_far_field(
    res: PieceResult, directions: NDArray, r_distance: float, states: NDArray | None = None
) -> NDArray:
    """The scattered far field, P and S together, (M, 3); ``states`` replaces the solved ones when given."""
    pieces = res.pieces
    e = res.states if states is None else states
    coef = np.einsum("nc,ni->nci", pieces.linear, e @ res.contrast_op.T)
    empty = np.zeros((0,))
    cells = GradedVoxelResult(
        pieces.centres, pieces.grid_idx, pieces.h, res.omega, res.ref, empty, empty, 0, 1
    )
    origin = np.zeros((1, 3))
    out = np.zeros((len(directions), 3), dtype=complex)
    for m, d in enumerate(np.asarray(directions, dtype=float)):
        d = d / np.linalg.norm(d)
        for part, speed in enumerate((res.ref.alpha, res.ref.beta)):
            total = source_moments(cells, res.omega / speed * d, coef)[None]
            out[m] += radiate(origin, total, res.omega, res.ref, d[None], r_distance)[part][0]
    return out
