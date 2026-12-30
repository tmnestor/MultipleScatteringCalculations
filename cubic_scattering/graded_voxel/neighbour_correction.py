"""The correction that makes cells of constant field and contrast fourth order in a smooth body.

In a smooth body the far field of constant cells is wrong at second order, and the leading part of the error is a local integral over the
exact fields (the Error paper, app:proof). The scheme's own fields give that integral to fourth order from differences between
neighbouring cells, so it can be taken out before the solve, by adding to each cell a source from its six neighbours. With D the contrast
operator of the cell, psi its state and s = D psi, and primes for the neighbour across a face normal to axis j, that face adds

    (1/12) { 3/2 s - 1/2 s' - 1/2 (D psi' + D' psi) + D G_j (s - s') },

G_j = Gamma(e_j) the static strain operator along the axis. The matrix-vector product with the kernel is unchanged. Derivation, checks and
measurements: scripts/measure_corrected_constant_cells.py, where the same terms are written face by face.

The body must be smooth on the scale of the cells. At a sharp surface the order stays one, whatever the cut cells hold.
"""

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
