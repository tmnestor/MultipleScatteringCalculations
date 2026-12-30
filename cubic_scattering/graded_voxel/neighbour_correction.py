"""Corrections from the neighbouring cells: constant cells of fourth order and linear cells of sixth, in a smooth body.

In a smooth body the far field of constant cells is wrong at second order, and the leading part of the error is a local integral over the
exact fields (the Error paper, app:proof). The scheme's own fields give that integral to fourth order from differences between
neighbouring cells, so it can be taken out before the solve, by adding to each cell a source from its six neighbours. With D the contrast
operator of the cell, psi its state and s = D psi, and primes for the neighbour across a face normal to axis j, that face adds

    (1/12) { 3/2 s - 1/2 s' - 1/2 (D psi' + D' psi) + D G_j (s - s') },

G_j = Gamma(e_j) the static strain operator along the axis. The matrix-vector product with the kernel is unchanged. Derivation, checks and
measurements: scripts/measure_corrected_constant_cells.py, where the same terms are written face by face.

That is ``NeighbourCorrection``. ``LinearNeighbourCorrection`` does the same for linear cells, whose leading error holds second derivatives
(scripts/measure_corrected_linear_cells.py). The Error paper (app:proof) proves both orders for a smooth contrast that is not too soft.
Do not correct constant cells in a body very much softer than its surroundings: with both moduli a tenth of the background's the norm
of the static inverse is 5000 on 6 cells a side, against 8 without the correction (scripts/check_corrected_cells.py). Linear cells stay
as stable there as without the correction. ``stability_margin`` gives the condition of the proof for constant cells, and the solver warns
where it is not met.

The body must be smooth on the scale of the cells. At a sharp surface the order stays one, whatever the cut cells hold.
"""

import itertools
import math

import numpy as np
from numpy.typing import NDArray

from ..effective_contrasts import ReferenceMedium

#: the axes that each of the package's strain entries joins
_ENTRIES = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def static_strain_along_axis(ref: ReferenceMedium) -> NDArray:
    """The diagonals of G_j, shape (3, 9): the static strain, with its sign changed, of a stress that varies along axis j alone.

    Such a stress strains the medium only in the entries that hold j: tau_jj / (lambda + 2 mu), and tau_jk / mu as an engineering shear.
    The package's shear stresses are twice the tensor's, hence 1 / (2 mu). The three displacement entries are zero.
    """
    out = np.zeros((3, 9))
    for entry, axes in enumerate(_ENTRIES):
        for j in set(axes):
            out[j, 3 + entry] = 1.0 / (ref.lam + 2.0 * ref.mu) if axes[0] == axes[1] else 0.5 / ref.mu
    return out


def stability_margin(delta: NDArray, ref: ReferenceMedium) -> tuple[float, int]:
    """How far constant cells with the correction are from losing their proof of stability: the least margin and its cell.

    With s = C0^-1/2 dC C0^-1/2 the relative contrast of a cell and g_j = C0^1/2 Gamma(e_j) C0^1/2, the margin is the least eigenvalue of
    1 + s + (1/3) sum_{j in J} (s + s g_j s) over the sets J of axes (the Error paper, eq:cellcondition). Above zero in every cell the
    corrected scheme is stable for cells small enough. The condition is sufficient and not necessary: below zero nothing is proved.

    No margin is below 1 + 2 min(s, 0), so cells with s > -1/2 are not at risk. When every cell is so, which a factorisation shows
    at little cost, the margin is not computed and infinity is returned with cell -1.

    Args:
        delta: The constant contrast operator of each cell, (N, 9, 9), in the package's convention. An imaginary part is left out.
        ref: Background medium.
    """
    weight = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])  # from the package's stress to the energy
    background = np.diag([2.0 * ref.mu] * 3 + [ref.mu] * 3)
    background[:3, :3] += ref.lam
    values, vectors = np.linalg.eigh(background)
    root = (vectors * np.sqrt(values)) @ vectors.T
    inverse = (vectors / np.sqrt(values)) @ vectors.T
    s = inverse @ (weight[:, None] * np.real(delta[:, 3:, 3:])) @ inverse
    s = 0.5 * (s + np.swapaxes(s, 1, 2))
    one = np.eye(6)
    try:
        np.linalg.cholesky(s + 0.5 * one)
    except np.linalg.LinAlgError:
        pass
    else:
        return math.inf, -1
    soft = np.flatnonzero(np.linalg.eigvalsh(s)[:, 0] <= -0.5)
    if not len(soft):  # at the limit of the factorisation
        return math.inf, -1
    s = s[soft]
    faces = [
        (s + s @ (root @ np.diag(g[3:] / weight) @ root) @ s) / 3.0 for g in static_strain_along_axis(ref)
    ]
    least = np.full(len(soft), math.inf)
    for picks in itertools.product((0.0, 1.0), repeat=3):
        form = one + s + sum(t * face for t, face in zip(picks, faces, strict=True))
        least = np.minimum(least, np.linalg.eigvalsh(form)[:, 0])
    worst = int(np.argmin(least))
    return float(least[worst]), int(soft[worst])


class NeighbourCorrection:
    """The correction for one set of cells of a cubic grid.

    Args:
        grid_idx: Integer position of each cell in the grid, (N, 3).
        delta: The constant contrast operator of each cell, (N, 9, 9), in the package's convention.
        ref: Background medium.
    """

    def __init__(self, grid_idx: NDArray, delta: NDArray, ref: ReferenceMedium) -> None:
        n = len(grid_idx)
        self.delta = delta
        self.static = static_strain_along_axis(ref)
        number = np.full(tuple(grid_idx.max(axis=0) + 3), n)  # n: no cell there
        number[tuple(grid_idx.T + 1)] = np.arange(n)
        steps = [sign * step for step in np.eye(3, dtype=int) for sign in (1, -1)]
        #: the neighbours of each cell, two for each axis in turn; n where there is none
        self.neighbours = [number[tuple((grid_idx + 1 + step).T)] for step in steps]
        there = np.array([nb < n for nb in self.neighbours])
        self.count = there.reshape(3, 2, n).sum(axis=1).T.astype(float)  # (N, 3): along each axis
        padded = np.concatenate([delta, np.zeros((1, 9, 9), dtype=delta.dtype)])
        around = np.sum([padded[nb] for nb in self.neighbours], axis=0)
        self.own = 1.5 * self.count.sum(axis=1)[:, None, None] * delta - 0.5 * around

    def source(self, psi: NDArray) -> NDArray:
        """What the neighbours add to the source of each cell, (N, 9), for the states psi (N, 9)."""
        s = (self.delta @ psi[..., None])[..., 0]
        s_padded = np.concatenate([s, np.zeros((1, 9), dtype=s.dtype)])
        psi_padded = np.concatenate([psi, np.zeros((1, 9), dtype=psi.dtype)])
        inner = np.zeros_like(s)
        out = (self.own @ psi[..., None])[..., 0]
        for j, g in enumerate(self.static):
            a, b = self.neighbours[2 * j : 2 * j + 2]
            beside = s_padded[a] + s_padded[b]
            out -= 0.5 * beside
            inner += g * (self.count[:, j, None] * s - beside) - 0.5 * (psi_padded[a] + psi_padded[b])
        out += (self.delta @ inner[..., None])[..., 0]
        return out / 12.0


_CATALAN = 0.915965594177219015
#: the six quadratic patterns that linear cells lose, xi_i^2 - 1/3 and xi_i xi_j, and their mean squares over 4
_PATTERNS = ((0, 0, 1 / 45), (1, 1, 1 / 45), (2, 2, 1 / 45), (0, 1, 1 / 9), (0, 2, 1 / 9), (1, 2, 1 / 9))


def static_strain_of_pattern(ref: ReferenceMedium, i: int, j: int) -> NDArray:
    """G_ij, shape (9, 9): the static strain, with its sign changed, of a stress that repeats from cell to cell as the pattern (i, j).

    Gamma averaged over the harmonics (m, n) of the pattern, of energies 1 / (m n)^2. For i = j they all lie along the axis. In a plane
    the averages of the direction cosines are <n_i^2> = 1/2 and <n_i^2 n_j^2> = (zeta(2) G - zeta(4)) / zeta(2)^2, G Catalan's constant.
    """
    lam, mu = ref.lam, ref.mu
    two, four = np.zeros((3, 3)), np.zeros((3, 3, 3, 3))
    if i == j:
        two[i, i] = four[i, i, i, i] = 1.0
    else:
        z2, z4 = math.pi**2 / 6, math.pi**4 / 90
        mixed = (z2 * _CATALAN - z4) / z2**2
        for a, b in ((i, j), (j, i)):
            two[a, a] = 0.5
            four[a, a, a, a] = 0.5 - mixed
            four[a, a, b, b] = four[a, b, a, b] = four[a, b, b, a] = mixed
    eye = np.eye(3)
    gamma = (
        sum(np.einsum(s, eye, two) for s in ("ac,bd->abcd", "ad,bc->abcd", "bc,ad->abcd", "bd,ac->abcd"))
        / (4 * mu)
        - (lam + mu) / (mu * (lam + 2 * mu)) * four
    )
    out = np.zeros((9, 9))
    for row, (a, b) in enumerate(_ENTRIES):
        for col, (c, d) in enumerate(_ENTRIES):
            out[3 + row, 3 + col] = gamma[a, b, c, d] * (1.0 if a == b else 2.0)
    return out


class LinearNeighbourCorrection:
    """The same for cells of linear field and contrast (p = r = 1): sixth order in place of fourth.

    The leading error (the Error paper, eq:size1) holds second derivatives of the fields and of the contrast. They come from the slopes
    of the neighbouring cells, h^2 d_ij psi = (b_i(+j) - b_i(-j) + b_j(+i) - b_j(-i)) / 8, with b the cell's slopes in its local
    coordinates. The field differences of a cell with a neighbour missing on either side are left out; the contrast is zero there.

    Args:
        grid_idx: Integer position of each cell in the grid, (N, 3).
        delta: The linear contrast of each cell, (N, 4, 9, 9): its mean and its slopes.
        ref: Background medium.
    """

    def __init__(self, grid_idx: NDArray, delta: NDArray, ref: ReferenceMedium) -> None:
        n = len(grid_idx)
        number = np.full(tuple(grid_idx.max(axis=0) + 3), n)
        number[tuple(grid_idx.T + 1)] = np.arange(n)
        self.pairs = [
            (number[tuple((grid_idx + 1 + step).T)], number[tuple((grid_idx + 1 - step).T)])
            for step in np.eye(3, dtype=int)
        ]
        self.both = [((a < n) & (b < n))[:, None] for a, b in self.pairs]
        self.delta = delta
        self.static = [static_strain_of_pattern(ref, i, j) for i, j, _ in _PATTERNS]
        self.curvature = [
            (self._across(delta[:, 1 + i], j) + self._across(delta[:, 1 + j], i)) / 8.0
            for i, j, _ in _PATTERNS
        ]

    def _across(self, values: NDArray, axis: int) -> NDArray:
        """The value on the far side less that on the near side, zero where there is no cell."""
        padded = np.concatenate([values, np.zeros((1, *values.shape[1:]), dtype=values.dtype)])
        a, b = self.pairs[axis]
        return padded[a] - padded[b]

    def source(self, psi: NDArray) -> NDArray:
        """What the neighbours add to the source of each cell, (N, 4, 9): coefficients of 1 and of the three local coordinates."""
        out = np.zeros_like(psi)
        for (i, j, weight), static, second in zip(_PATTERNS, self.static, self.curvature, strict=True):
            bend = (
                self.both[j] * self._across(psi[:, 1 + i], j)
                + self.both[i] * self._across(psi[:, 1 + j], i)
            ) / 8.0

            def on(matrix: NDArray, vector: NDArray) -> NDArray:
                return (matrix @ vector[..., None])[..., 0]

            lost = on(second, psi[:, 0]) + on(self.delta[:, 0], bend)
            strained = bend + lost @ static.T
            out[:, 0] += weight * on(second, strained)
            out[:, 1 + i] += 3 * weight * (on(second, psi[:, 1 + j]) + on(self.delta[:, 1 + j], strained))
            out[:, 1 + j] += 3 * weight * (on(second, psi[:, 1 + i]) + on(self.delta[:, 1 + i], strained))
            whole = lost + on(self.delta[:, 0], lost @ static.T)
            out[:, 1 + i] -= 3 * weight / 8.0 * self._across(self.both[j] * whole, j)
            out[:, 1 + j] -= 3 * weight / 8.0 * self._across(self.both[i] * whole, i)
        return out
