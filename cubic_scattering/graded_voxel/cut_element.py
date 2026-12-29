"""Polynomial cells that end at the body's surface, on a regular grid, with constant or linear fields.

A cell that the surface cuts holds two media.  ``cut_cell`` gives it one constant medium between the two; here it keeps
the body's own.  In the volume integral equation the source, the contrast times the field, lies inside the body only, so
the unknown field of cell i is a polynomial of degree ``degree`` (0 or 1) on D_i, the part of the cell inside the body,
and nothing is needed in the rest.  The jump of the strain at the surface then lies where the unknown does not reach.
With p_a a basis on D_i, dL the contrast operator and K the kernel, Galerkin testing on the same functions gives

    e_i^a - sum_jb K_ij^ab dL e_j^b = int_{D_i} p_a psi0,    K_ij^ab = int_{D_i} int_{D_j} p_a(x) K(x - y) p_b(y) dy dx.

THE BASIS.  The p_a are orthonormal on D_i, so the matrix is that of the integral operator
itself, however small a part is.  A combination of functions that vanishes on D_i to rounding is dropped.

THE PRODUCT is in two parts.

* Everywhere, chi_i p_a is replaced by its projection on the polynomials of degree ``degree + 1`` over the whole cell.
  The blocks between those depend on the offset alone, and an FFT sums them.
* For pairs within ``reach`` cells of each other, one of them cut, the exact block less that approximation is stored.
  Each cell is divided into sub-cells, s along a side for cells that touch and half as many for those farther apart,
  and chi_i p_a is replaced in each by its projection on the polynomials of degree one there.

THE SELF TERM.  What the sub-cells cannot hold of chi_i p_a is rough at the scale of a sub-cell and lies at the
surface.  Its static energy is added to K_ii: in each sub-cell the matrix r_ab = <p_a, p_b> - <P p_a, P p_b> (P the
projection there) times the operator ``cut_cell.oblique_operator(..., degree=1)`` for the surface's normal in that
sub-cell.  One normal for a whole cell is not enough: the surface turns across a coarse cell, and the static strain of a
sphere 4 cells across is then wrong by 5e-4 with s = 8, against 1e-5.

THE WAVES.  The incident wave and the radiated one are integrated over D_i with the exact moments of D_i, by the
Taylor series of the exponential about the cell's centre.
"""

import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from math import factorial

import numpy as np
import scipy.fft
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy.sparse import bsr_matrix
from scipy.sparse.linalg import LinearOperator, gmres

from ..effective_contrasts import MaterialContrast, ReferenceMedium
from ..sphere_scattering import _plane_wave_strain_voigt
from ..sphere_scattering_fft import fast_odd_size
from . import fft
from .basis import CONTRAST_NORMS, SOURCE_EXPONENTS, field_in_monomials
from .cut_cell import (
    _ROW_WEIGHTS,
    VOIGT_PAIRS,
    isotropic_stiffness,
    oblique_moments,
    operator_from_moments,
    to_voigt,
)
from .farfield import radiate
from .kernel import point_kernel_backend

#: degree to which the moments of each part are held: the field's, times the Taylor series of the waves
MOMENT_DEGREE = 9
#: a combination of a cell's functions is dropped when its square integral over the part is below this share of the
#: part's volume
DROP = 1e-10
#: K(-o)^ba_lk = (_MIRROR_l / _MIRROR_k) K(o)^ab_kl: reciprocity in the package's (displacement, strain) components
_MIRROR = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -2.0, -2.0, -2.0])
#: working memory of ``near_blocks`` for one group of pairs (bytes)
_CHUNK_BYTES = 4e8


@cache
def exponents(degree: int) -> tuple[tuple[int, int, int], ...]:
    """The monomials up to a degree; the first ten are ``basis.SOURCE_EXPONENTS``."""
    first = tuple(SOURCE_EXPONENTS)
    span = range(degree + 1)
    rest = [(a, b, c) for a in span for b in span for c in span if 2 < a + b + c <= degree]
    return first + tuple(sorted(rest, key=lambda e: (sum(e), e)))


@cache
def _sums(n_a: int, n_b: int) -> NDArray:
    """Index in ``exponents(MOMENT_DEGREE)`` of the product of the monomials a and b, (n_a, n_b)."""
    exps = exponents(MOMENT_DEGREE)
    where: dict[tuple[int, ...], int] = {e: k for k, e in enumerate(exps)}
    return np.array(
        [
            [where[tuple(x + y for x, y in zip(exps[a], exps[b], strict=True))] for b in range(n_b)]
            for a in range(n_a)
        ]
    )


def _count(degree: int) -> int:
    """How many monomials there are up to a degree."""
    return (degree + 1) * (degree + 2) * (degree + 3) // 6


def box_in_sphere_moments(centres: NDArray, h: float, radius: float, degree: int, n: int = 12) -> NDArray:
    """<chi xi^e> over each box, chi the indicator of the sphere |x| < radius: (B, monomials up to ``degree``).

    The boxes have half-width h and may not straddle a coordinate plane.  Each is reflected into the positive octant
    and integrated in closed form along the axis on which its centre is largest, across which the surface is a smooth
    graph.  Across it, Gauss rules of n points lie between the lines where the surface meets the box's faces, so the
    result converges exponentially.
    """
    centres = np.asarray(centres, dtype=float)
    if np.any(np.abs(centres) < h * (1.0 - 1e-9)):
        raise ValueError(
            "box_in_sphere_moments: a box straddles a coordinate plane; use an even number of cells across."
        )
    sign = np.where(centres < 0.0, -1.0, 1.0)
    order = np.argsort(np.abs(centres), axis=1, kind="stable")  # the closed-form axis last
    c = np.take_along_axis(np.abs(centres), order, axis=1)
    x, w = leggauss(n)
    t = 0.5 * (1.0 + x)
    smooth, weight = (
        t**2 * (3.0 - 2.0 * t),
        3.0 * t * (1.0 - t) * w,
    )  # square roots at an interval's ends do no harm
    lo, hi = np.maximum(c - h, 0.0), c + h
    r2 = radius**2

    def root(v: NDArray) -> NDArray:
        return np.sqrt(np.clip(v, 0.0, None))

    events = [lo[:, 0], hi[:, 0]]
    events += [
        np.clip(root(r2 - z**2 - y**2), lo[:, 0], hi[:, 0])
        for z in (lo[:, 2], hi[:, 2])
        for y in (lo[:, 1], hi[:, 1])
    ]
    xe = np.sort(np.stack(events, axis=1), axis=1)  # (B, 6)
    dx = np.diff(xe, axis=1)
    xs = (xe[:, :-1, None] + dx[..., None] * smooth).reshape(len(c), -1)
    wx = (dx[..., None] * weight).reshape(len(c), -1)
    ylo, yhi = lo[:, 1, None], hi[:, 1, None]
    outer = np.clip(root(r2 - lo[:, 2, None] ** 2 - xs**2), ylo, yhi)
    inner = np.clip(root(r2 - hi[:, 2, None] ** 2 - xs**2), ylo, yhi)
    ye = np.stack([np.broadcast_to(ylo, xs.shape), inner, outer], axis=2)
    dy = np.diff(ye, axis=2)
    ys = (ye[..., :-1, None] + dy[..., None] * t).reshape(*xs.shape, -1)
    wy = (dy[..., None] * 0.5 * w).reshape(*xs.shape, -1) * wx[..., None]
    top = np.clip(root(r2 - xs[..., None] ** 2 - ys**2), lo[:, 2, None, None], hi[:, 2, None, None])
    zeta = (top - c[:, 2, None, None]) / h
    a, b = (xs - c[:, 0, None]) / h, (ys - c[:, 1, None, None]) / h
    pa = [np.ones_like(a)]
    pb = [np.ones_like(b)]
    pz = [zeta]
    for _ in range(degree):
        pa.append(pa[-1] * a)
        pb.append(pb[-1] * b)
        pz.append(pz[-1] * zeta)
    exps = exponents(max(degree, 2))[: _count(degree)]
    sorted_moments = {}
    for ez in range(degree + 1):
        length = (pz[ez] - (-1.0) ** (ez + 1)) / (ez + 1) * wy
        for ey in range(degree + 1 - ez):
            strip = (length * pb[ey]).sum(axis=2)
            for ex in range(degree + 1 - ez - ey):
                sorted_moments[ex, ey, ez] = (strip * pa[ex]).sum(axis=1) / (8.0 * h**2)
    table = np.stack([sorted_moments[e] for e in exps], axis=1)
    where = {e: k for k, e in enumerate(exps)}
    out = np.empty_like(table)
    for perm in itertools.permutations(range(3)):
        rows = np.flatnonzero((order == perm).all(axis=1))
        if len(rows):
            source = np.array([where[e[perm[0]], e[perm[1]], e[perm[2]]] for e in exps])
            out[rows] = table[rows][:, source]
    for k, e in enumerate(exps):
        out[:, k] *= np.prod(sign ** np.array(e), axis=1)
    return out


def _whole_moments(degree: int) -> NDArray:
    """<xi^e> over a whole cell."""
    return np.array([np.prod([0.0 if k % 2 else 1.0 / (k + 1) for k in e]) for e in exponents(degree)])


#: mean squares of 1 and eta over a sub-cell
_SUB_NORMS = np.array([1.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])


@dataclass
class Elements:
    """The parts of the grid's cells inside a body, their moments and their sub-cells' moments."""

    grid_idx: NDArray  # (N, 3)
    centres: NDArray  # (N, 3)
    h: float  # half the cell's side
    n_sub: int
    moments: NDArray  # <chi_i xi^e> over the cell, (N, monomials to MOMENT_DEGREE)
    cut: NDArray  # (M,), indices of the cut cells
    sub_moments: tuple[
        NDArray, NDArray
    ]  # <chi_i eta^e> over each sub-cell of the cut cells, (M, s, s, s, 10), at s and s / 2
    normal: Callable[[NDArray], NDArray]  # the surface's unit normal nearest to points (P, 3)

    @property
    def volumes(self) -> NDArray:
        """V_i."""
        return self.moments[:, 0] * (2.0 * self.h) ** 3


def _radial(points: NDArray) -> NDArray:
    """The unit normals of a sphere about the origin."""
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def _sphere_sub_moments(centres: NDArray, h: float, radius: float, s: int) -> NDArray:
    """<chi eta^e> to degree two over the s^3 sub-cells of each cell, (M, s, s, s, 10)."""
    steps = (2.0 * np.arange(s) + 1.0) / s - 1.0
    at = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), -1)
    fine = (centres[:, None, None, None] + h * at).reshape(-1, 3)
    sub = np.zeros((len(fine), 10))
    sub[np.linalg.norm(np.abs(fine) + h / s, axis=1) <= radius] = _whole_moments(2)
    crossed = np.flatnonzero(
        (np.linalg.norm(np.clip(np.abs(fine) - h / s, 0.0, None), axis=1) < radius)
        & (np.linalg.norm(np.abs(fine) + h / s, axis=1) > radius)
    )
    for part in np.array_split(crossed, len(crossed) // 4000 + 1):
        sub[part] = box_in_sphere_moments(fine[part], h / s, radius, 2, 8)
    return sub.reshape(len(centres), s, s, s, 10)


def sphere_elements(radius: float, n_sub: int, s: int = 4) -> Elements:
    """The parts of an ``n_sub``-across grid inside a sphere centred on it; ``n_sub`` and ``s`` even."""
    if n_sub % 2 or s % 2:
        raise ValueError(f"sphere_elements: n_sub and s must be even, got {n_sub} and {s}")
    h = radius / n_sub
    idx = np.stack(np.meshgrid(*([np.arange(n_sub)] * 3), indexing="ij"), -1).reshape(-1, 3)
    centres = (2.0 * idx + 1.0) * h - radius
    nearest = np.linalg.norm(np.clip(np.abs(centres) - h, 0.0, None), axis=1)
    farthest = np.linalg.norm(np.abs(centres) + h, axis=1)
    moments = np.zeros((len(idx), _count(MOMENT_DEGREE)))
    moments[farthest <= radius] = _whole_moments(MOMENT_DEGREE)
    cut = np.flatnonzero((nearest < radius) & (farthest > radius))
    for part in np.array_split(cut, len(cut) // 500 + 1):
        moments[part] = box_in_sphere_moments(centres[part], h, radius, MOMENT_DEGREE)
    cut = cut[moments[cut, 0] > 1e-13]
    keep = np.zeros(len(idx), dtype=bool)
    keep[(farthest <= radius)] = True
    keep[cut] = True
    sub = (
        _sphere_sub_moments(centres[cut], h, radius, s),
        _sphere_sub_moments(centres[cut], h, radius, s // 2),
    )
    new = np.cumsum(keep) - 1
    return Elements(idx[keep], centres[keep], h, n_sub, moments[keep], new[cut], sub, _radial)


def orthonormal(elements: Elements, degree: int) -> NDArray:
    """W (N, n, n): the functions p_a = sum_b W_ab xi^b, orthonormal over D_i; a dropped one is zero."""
    n = _count(degree)
    volume = (2.0 * elements.h) ** 3
    gram = elements.moments[:, _sums(n, n)]
    values, vectors = np.linalg.eigh(gram)
    kept = values > DROP * elements.moments[:, :1]
    scale = np.where(kept, 1.0 / np.sqrt(np.where(kept, values, 1.0) * volume), 0.0)
    return scale[:, :, None] * vectors.transpose(0, 2, 1)


def cell_projection(elements: Elements, w: NDArray, n_far: int) -> NDArray:
    """B (N, n, n_far): chi_i p_a projected on the first n_far functions of ``basis.CONTRAST_BASIS`` over the cell."""
    n = w.shape[1]
    in_monomials = field_in_monomials(10)[:n_far]
    norms = np.array(CONTRAST_NORMS[:n_far]) / 8.0
    products = elements.moments[:, _sums(n, 10)] @ in_monomials.T  # <chi xi^b Q_q>
    return np.einsum("iab,ibq->iaq", w, products) / norms


def _sub_centres(s: int) -> NDArray:
    """The centres of a cell's s^3 sub-cells in units of h, (s^3, 3)."""
    steps = (2.0 * np.arange(s) + 1.0) / s - 1.0
    return np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), -1).reshape(-1, 3)


def sub_projection(elements: Elements, w: NDArray, sub_moments: NDArray) -> NDArray:
    """A: chi_i p_a on 1 and eta in each sub-cell, for a whole cell first and then the cut ones, (1 + M, n, 4, s, s, s)."""
    s, n = sub_moments.shape[1], w.shape[1]
    at = _sub_centres(s).T.reshape(3, s, s, s)
    whole = np.broadcast_to(_whole_moments(2), (1, s, s, s, 10))
    mom = np.concatenate([whole, sub_moments])
    pick = _sums(4, 4)
    by = np.empty((len(mom), n, 4, s, s, s))  # <chi xi^b phi_c>
    for c in range(4):
        by[:, 0, c] = mom[..., pick[0, c]]
        for b in range(1, n):
            by[:, b, c] = at[b - 1] * mom[..., pick[0, c]] + mom[..., pick[b, c]] / s
    inside = np.setdiff1d(np.arange(len(w)), elements.cut)
    of_whole = w[inside[:1]] if len(inside) else np.zeros((1, n, n))
    a = np.einsum("iab,ibcxyz->iacxyz", np.concatenate([of_whole, w[elements.cut]]), by)
    return a / _SUB_NORMS[:, None, None, None]


def sub_missing(elements: Elements, w: NDArray, a: NDArray, sub_moments: NDArray, rows: NDArray) -> NDArray:
    """r_ab of each sub-cell of the cut cells ``rows``, (len(rows), s^3, n, n): <p_a, p_b> less <P p_a, P p_b>,
    with P p_a the projection ``a`` of ``sub_projection``."""
    s, n = sub_moments.shape[1], w.shape[1]
    at = _sub_centres(s)
    monomials = np.zeros((len(at), n, 4))  # xi^b on 1 and eta in each sub-cell
    monomials[:, 0, 0] = 1.0
    for b in range(1, n):
        monomials[:, b, 0] = at[:, b - 1]
        monomials[:, b, b] = 1.0 / s
    on = np.einsum("iab,mbp->imap", w[elements.cut[rows]], monomials)
    products = sub_moments[rows].reshape(len(rows), -1, 10)[..., _sums(4, 4)]  # <chi phi_p phi_q>
    held = a[1 + rows].reshape(len(rows), n, 4, -1)
    held = np.einsum("iapm,ibpm,p->imab", held, held, _SUB_NORMS, optimize=True)
    return (on @ products @ np.swapaxes(on, -1, -2) - held) * (2.0 * elements.h / s) ** 3


def surface_term(
    elements: Elements, w: NDArray, a: NDArray, sub_moments: NDArray, ref: ReferenceMedium
) -> NDArray:
    """The static energy of what the sub-cells do not hold, (M, n, 9, n, 9), each with the surface's normal there."""
    s, n = sub_moments.shape[1], w.shape[1]
    offsets = elements.h * _sub_centres(s)
    volume = sub_moments[..., 0].reshape(len(elements.cut), -1)
    crossed = (volume > 0.0) & (volume < 1.0)
    out = np.zeros((len(elements.cut), n, 9, n, 9))
    for rows in np.array_split(np.arange(len(elements.cut)), len(elements.cut) * s**3 // 200_000 + 1):
        r = sub_missing(elements, w, a, sub_moments, rows)
        cell, m = np.nonzero(crossed[rows])
        moments = oblique_moments(elements.normal(elements.centres[elements.cut[rows[cell]]] + offsets[m]))
        r = r[cell, m].reshape(len(cell), n * n)
        total = []
        for x in moments:
            total.append(np.zeros((len(rows), n * n, *x.shape[1:])))
            np.add.at(total[-1], cell, np.einsum("ma,m...->ma...", r, x))
        g = operator_from_moments(total[0], total[1], ref.lam, ref.mu).reshape(len(rows), n, n, 3, 3, 3, 3)
        voigt = np.stack([np.stack([g[..., *p, *q] for q in VOIGT_PAIRS], -1) for p in VOIGT_PAIRS], -2)
        block = (_ROW_WEIGHTS[:, None] * voigt).transpose(0, 1, 3, 2, 4)
        out[rows[0] : rows[-1] + 1, :, 3:, :, 3:] = -block
    return out


def wave_moments(elements: Elements, w: NDArray, k_vec: NDArray) -> NDArray:
    """int_{D_i} p_a exp(i k.x), (N, n)."""
    n = w.shape[1]
    exps = exponents(MOMENT_DEGREE - 1)
    q = 1j * np.asarray(k_vec) * elements.h
    taylor = np.array([np.prod([q[i] ** e[i] / factorial(e[i]) for i in range(3)]) for e in exps])
    each = elements.moments[:, _sums(n, len(exps))] @ taylor
    phase = np.exp(1j * elements.centres @ np.asarray(k_vec)) * (2.0 * elements.h) ** 3
    return np.einsum("iab,ib,i->ia", w, each, phase)


def _permutation(offset: tuple[int, ...]) -> NDArray:
    """A signed permutation taking the canonical offset to this one."""
    order = np.argsort([-abs(o) for o in offset], kind="stable")
    q = np.zeros((3, 3))
    q[order, np.arange(3)] = [-1.0 if offset[i] < 0 else 1.0 for i in order]
    return q


def _blocks_at(offsets: NDArray, blocks: dict, n: int) -> NDArray:
    """The blocks between the first n functions at any offsets, (len(offsets), n, n, 9, 9), from the canonical ones."""
    keys = {k: m for m, k in enumerate(blocks)}
    stack = np.stack([b[:n, :n] for b in blocks.values()])
    canonical = np.sort(np.abs(offsets), axis=1)[:, ::-1]
    which = np.array([keys[tuple(int(v) for v in c)] for c in canonical])
    out = np.empty((len(offsets), n, n, 9, 9), dtype=stack.dtype)
    turns = [_permutation(tuple(o)) for o in offsets]
    groups: dict[bytes, list[int]] = {}
    for m, q in enumerate(turns):
        groups.setdefault(q.tobytes(), []).append(m)
    for members in groups.values():
        functions, _, components = fft.symmetry_reps(turns[members[0]], 10, 10)
        functions = functions[:n, :n]
        pf, pc = np.abs(functions).argmax(axis=1), np.abs(components).argmax(axis=1)
        sf, sc = functions[np.arange(n), pf], components[np.arange(9), pc]
        sign = np.einsum("a,b,k,l->abkl", sf, sf, sc, sc)
        out[members] = stack[which[members]][:, pf][:, :, pf][:, :, :, pc][:, :, :, :, pc] * sign
    return out


def near_blocks(
    elements: Elements,
    w: NDArray,
    projection: NDArray,
    canonical: dict,
    omega: float,
    ref: ReferenceMedium,
    reach: int,
    dtype: type = np.complex64,
) -> tuple[NDArray, NDArray, NDArray]:
    """(i, j, blocks): the exact blocks less the far approximation for near pairs with a cut cell, (P, n, 9, n, 9)."""
    n, n_far, n_cell = w.shape[1], projection.shape[2], len(elements.centres)
    row = np.zeros(n_cell, dtype=int)
    row[elements.cut] = np.arange(1, len(elements.cut) + 1)
    real, half = (np.float32, np.complex64) if dtype is np.complex64 else (np.float64, np.complex128)
    lookup = np.full((elements.n_sub + 2 * reach,) * 3, -1)
    g = elements.grid_idx + reach
    lookup[tuple(g.T)] = np.arange(n_cell)
    to_q = field_in_monomials(10)[:n_far, :n_far]
    out_i, out_j, out_b = [], [], []
    local = np.empty(0)
    # touching pairs first, then the others with the coarser sub-cells; of o and -o one gives the other by reciprocity
    offsets = [o for o in itertools.product(range(-reach, reach + 1), repeat=3) if o >= (0, 0, 0)]
    offsets.sort(key=lambda o: max(map(abs, o)) > 1)
    level = -1
    for offset in offsets:
        if level != (max(map(abs, offset)) > 1):
            level = int(max(map(abs, offset)) > 1)
            sub = sub_projection(elements, w, elements.sub_moments[level])
            if level == 0:
                local = surface_term(elements, w, sub, elements.sub_moments[0], ref).astype(dtype)
            s = sub.shape[-1]
            size, points = 2 * s, 8 * s**3
            hat = scipy.fft.rfftn(sub, s=(size,) * 3, axes=(3, 4, 5), workers=-1).astype(
                half
            )  # (i, a, c, f)
            fine = fft.canonical_blocks(
                s * ((reach if level else 1) + 1), elements.h / s, omega, ref, 10, 4
            )
            deltas = np.array(list(itertools.product(range(-(s - 1), s), repeat=3)))
            chunk = max(1, int(_CHUNK_BYTES / (n * n * points * 16 * np.dtype(real).itemsize)))
        o = np.array(offset)
        j = lookup[tuple((g - o).T)]  # block K(o) carries cell j to cell i = j + o
        i = np.flatnonzero((j >= 0) & ((row > 0) | (row[j] > 0)))
        j = j[i]
        if len(i) == 0:
            continue
        kernel = np.zeros((size, size, size, 16, 81, 2), dtype=real)
        at = _blocks_at(s * o + deltas, fine, 4).reshape(-1, 16, 81)
        kernel[tuple((deltas % size).T)] = np.stack([at.real, at.imag], axis=-1)
        kernel = kernel.reshape(points * 16, 162)
        coarse = _blocks_at(o[None], canonical, n_far)[0]  # its sources are monomials
        coarse = np.einsum("bm,amkl->abkl", to_q, coarse).reshape(n_far * n_far, 81)
        for start in range(0, len(i), chunk):
            a, b = i[start : start + chunk], j[start : start + chunk]
            # sum_d C(d) k(s o + d), C(d) = sum_m A_i(m + d) A_j(m)
            spectrum = hat[row[a]][:, :, None, :, None] * hat[row[b]].conj()[:, None, :, None]
            pairs = scipy.fft.irfftn(spectrum, s=(size,) * 3, axes=(-3, -2, -1), workers=-1)
            pairs = np.moveaxis(pairs.reshape(len(a) * n * n, 16, points), 1, 2).reshape(len(a) * n * n, -1)
            exact = pairs @ kernel
            far = np.einsum("paq,pbr->pabqr", projection[a], projection[b]).reshape(len(a) * n * n, -1)
            block = exact[:, ::2] + 1j * exact[:, 1::2] - far @ coarse
            block = block.reshape(len(a), n, n, 9, 9).transpose(0, 1, 3, 2, 4)
            out_i.append(a)
            out_j.append(b)
            out_b.append(block.astype(dtype))
            if any(offset):
                out_i.append(b)
                out_j.append(a)
                mirrored = block.transpose(0, 3, 4, 1, 2) * (_MIRROR[:, None, None] / _MIRROR)
                out_b.append(mirrored.astype(dtype))
    return (
        np.concatenate([*out_i, elements.cut]),
        np.concatenate([*out_j, elements.cut]),
        np.concatenate([*out_b, local]),
    )


def contrast_matrix(contrast: MaterialContrast, omega: float) -> NDArray:
    """dL: (displacement, engineering strain) to (force, stress), the shear rows doubled as the package has them."""
    out = np.zeros((9, 9))
    out[:3, :3] = omega**2 * contrast.Drho * np.eye(3)
    out[3:, 3:] = _ROW_WEIGHTS[:, None] * to_voigt(isotropic_stiffness(contrast.Dlambda, contrast.Dmu))
    return out


class ElementSystem:
    """The coupling between the parts at one frequency, which serves every contrast and incident wave.

    Args:
        elements: The body's parts on the grid.
        omega: Angular frequency (rad/s).
        ref: Background medium.
        degree: The field's degree in each cell, 0 or 1.
        reach: Pairs of cells up to this many cells apart, one of them cut, use the exact shapes.
        dtype: Precision of the stored kernel and near blocks.

    Raises:
        ValueError: when the degree is not 0 or 1.
        RuntimeError: when the compiled kernel is not the backend.
    """

    def __init__(
        self,
        elements: Elements,
        omega: float,
        ref: ReferenceMedium,
        degree: int,
        reach: int,
        dtype: type = np.complex128,
    ) -> None:
        if degree not in (0, 1):
            raise ValueError(f"ElementSystem: degree must be 0 or 1, got {degree}")
        if point_kernel_backend() != "fortran":
            raise RuntimeError(
                "ElementSystem: needs the compiled kernel product. Where: cubic_scattering/numerics.yml, "
                "point_kernel.backend. It should read `backend: fortran`. Fix: set it, and build the library with "
                "cubic_scattering/fortran/build.sh."
            )
        self.elements, self.omega, self.ref, self.degree = elements, omega, ref, degree
        self.n, self.n_far = n, n_far = _count(degree), _count(degree + 1)
        self.timings: dict[str, float] = {}
        t = time.perf_counter()
        n_test = 10 if n_far == 10 else 4
        canonical = fft.canonical_blocks(max(elements.n_sub, reach + 1), elements.h, omega, ref, 10, n_test)
        self.timings["blocks_s"] = time.perf_counter() - t
        t = time.perf_counter()
        self.basis = orthonormal(elements, degree)
        self.projection = cell_projection(elements, self.basis, n_far)
        ci, cj, near = near_blocks(
            elements, self.basis, self.projection, canonical, omega, ref, reach, dtype
        )
        self.timings["near_s"] = time.perf_counter() - t
        self.timings["near_pairs"], self.timings["near_bytes"] = float(len(ci)), float(near.nbytes)
        width, count = 9 * n, len(elements.centres)
        order = np.argsort(ci, kind="stable")
        starts = np.concatenate([[0], np.cumsum(np.bincount(ci, minlength=count))])
        self.near = bsr_matrix(
            (near.reshape(-1, width, width)[order], cj[order], starts), shape=(count * width, count * width)
        )
        del near
        t = time.perf_counter()
        self.npad = fast_odd_size(2 * elements.n_sub - 1)
        n_eff = (self.npad + 1) // 2
        zero = np.zeros_like(canonical[(0, 0, 0)])
        keys = fft._orbit_arrays(n_eff)[3]
        self.kernel = fft.canonical_transformed_kernel(
            {k: canonical.get(k, zero) for k in keys}, n_eff, n_far, n_far, dtype
        )
        self.tables = fft.fourier_symmetry_tables(n_eff, n_far, n_far, 10, n_test)
        self.to_monomials = self.projection @ field_in_monomials(10)[:n_far, :n_far]
        self.timings["kernel_s"] = time.perf_counter() - t
        self.timings["kernel_bytes"] = float(self.kernel.nbytes)

    def field(self, source: NDArray) -> NDArray:
        """sum_j K_ij s_j for sources on the orthonormal functions, (N, n, 9)."""
        # local: kernel_fortran imports kernel
        from .kernel_fortran import apply_canonical_fortran

        at, side, columns = tuple(self.elements.grid_idx.T), self.npad, 9 * self.n_far
        grid = np.zeros((side, side, side, columns), dtype=complex)
        grid[at] = np.einsum("iam,iak->imk", self.to_monomials, source).reshape(len(source), -1)
        hat = np.fft.fftn(grid, axes=(0, 1, 2)).reshape(-1, columns)
        del grid
        y = apply_canonical_fortran(self.kernel, hat, self.tables).reshape(side, side, side, columns)
        far = np.fft.ifftn(y, axes=(0, 1, 2))[at].reshape(len(source), self.n_far, 9)
        return np.einsum("iaq,iqk->iak", self.projection, far) + (self.near @ source.ravel()).reshape(
            source.shape
        )

    def solve(
        self,
        contrast: MaterialContrast,
        k_hat: NDArray,
        pol: NDArray,
        wave_type: str,
        gmres_tol: float = 1e-9,
        restart: int = 100,
        max_cycles: int = 5,
    ) -> "ElementResult":
        """The field in the body for one contrast and one plane wave ("P" or "S", direction ``k_hat``, polarisation
        ``pol``), by GMRES to the relative residual ``gmres_tol``.

        Raises:
            RuntimeError: when GMRES does not converge.
        """
        op = contrast_matrix(contrast, self.omega)
        k = self.omega / (self.ref.alpha if wave_type == "P" else self.ref.beta)
        k_hat = np.asarray(k_hat, dtype=float) / np.linalg.norm(k_hat)
        amplitude = np.concatenate(
            [np.asarray(pol, dtype=complex), _plane_wave_strain_voigt(k_hat, pol, k)]
        )
        incident = wave_moments(self.elements, self.basis, k * k_hat)[..., None] * amplitude
        products = 0

        def matvec(x: NDArray) -> NDArray:
            nonlocal products
            products += 1
            return x - self.field(x.reshape(incident.shape) @ op.T).ravel()

        t = time.perf_counter()
        rhs = incident.ravel()
        sol, info = gmres(
            LinearOperator((len(rhs), len(rhs)), matvec=matvec, dtype=complex),
            rhs,
            x0=rhs,
            rtol=gmres_tol,
            atol=0.0,
            restart=restart,
            maxiter=max_cycles,
        )
        if info != 0:
            raise RuntimeError(
                f"ElementSystem.solve: GMRES did not reach rtol {gmres_tol:g} within {restart * max_cycles} "
                f"iterations at n_sub = {self.elements.n_sub}. Fix: raise max_cycles or restart, or loosen gmres_tol."
            )
        timings = {**self.timings, "solve_s": time.perf_counter() - t, "products": float(products)}
        return ElementResult(
            self.elements,
            self.basis,
            self.omega,
            self.ref,
            op,
            sol.reshape(incident.shape),
            incident,
            timings,
        )


@dataclass
class ElementResult:
    """The solved coefficients and what the far field needs."""

    elements: Elements
    basis: NDArray  # W
    omega: float
    ref: ReferenceMedium
    contrast_op: NDArray  # dL
    states: NDArray  # (N, n, 9), on the orthonormal functions
    incident: NDArray  # the incident wave's own coefficients, (N, n, 9)
    timings: dict[str, float]


def element_far_field(
    res: ElementResult, directions: NDArray, r_distance: float, states: NDArray | None = None
) -> NDArray:
    """The scattered far field, P and S together, (M, 3); ``states`` replaces the solved ones when given."""
    src = (res.states if states is None else states) @ res.contrast_op.T
    origin = np.zeros((1, 3))
    out = np.zeros((len(directions), 3), dtype=complex)
    for m, d in enumerate(np.asarray(directions, dtype=float)):
        d = d / np.linalg.norm(d)
        for part, speed in enumerate((res.ref.alpha, res.ref.beta)):
            weights = wave_moments(res.elements, res.basis, -res.omega / speed * d)
            total = np.einsum("ia,iak->k", weights, src)[None]
            out[m] += radiate(origin, total, res.omega, res.ref, d[None], r_distance)[part][0]
    return out
